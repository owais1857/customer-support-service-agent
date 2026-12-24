"""Slice 5C/5D offline tests: binary judge, failover, TPR/TNR calibration, evidence parity."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from evals.judge import (
    ALL_RUBRICS,
    CALIBRATION_DATASET,
    MockJudgeGateway,
    compute_calibration_metrics,
    rogan_gladen_adjusted_rate,
    run_judge_calibration,
)
from evals.run import format_calibration_summary, main, run_eval_suite
from support_agent.config import Settings
from support_agent.llm.gateway import (
    GeminiGateway,
    JudgeResponse,
    JudgeVerdict,
    ThinkingLevel,
    TokenUsage,
)


class _StubGenAIModels:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _FailingJudgeDouble:
    async def evaluate_judge(
        self,
        *,
        system_prompt: str,
        evaluation_prompt: str,
        thinking_level: ThinkingLevel = "LOW",
    ) -> JudgeResponse:
        return JudgeResponse(
            model="stub-fail-judge",
            thinking_level=thinking_level,
            verdict=JudgeVerdict(verdict="FAIL", reasoning="Intentional strict-judge fail test."),
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            latency_ms=2,
        )


class _RecordingJudgeDouble:
    """Captures exact evaluation_prompt passed to Layer 2 judge to verify evidence parity."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def evaluate_judge(
        self,
        *,
        system_prompt: str,
        evaluation_prompt: str,
        thinking_level: ThinkingLevel = "LOW",
    ) -> JudgeResponse:
        self.prompts.append(evaluation_prompt)
        return JudgeResponse(
            model="recording-judge",
            thinking_level=thinking_level,
            verdict=JudgeVerdict(verdict="PASS", reasoning="Recorded."),
            usage=TokenUsage(input_tokens=20, output_tokens=8),
            latency_ms=1,
        )


def _make_fake_response(
    *,
    parsed: Any = None,
    text: str | None = None,
    prompt_tokens: int = 120,
    output_tokens: int = 24,
) -> Any:
    parts = [SimpleNamespace(text=text, thought=False, function_call=None)] if text else []
    cand = SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason="STOP")
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        cached_content_token_count=0,
        thoughts_token_count=12,
        candidates_token_count=output_tokens,
    )
    return SimpleNamespace(
        parsed=parsed,
        text=text,
        candidates=[cand] if parts else [],
        usage_metadata=usage,
    )


@pytest.mark.asyncio
async def test_gateway_evaluate_judge_hygiene_parsing_and_fallback() -> None:
    """Verify GeminiGateway.evaluate_judge omits temp/top_p, parses fenced JSON, & fails over."""
    rpd_429 = genai_errors.APIError(
        429,
        {"error": {"message": "Quota exceeded: GenerateRequestsPerDayPerProjectPerModel"}},
    )
    fenced_ok = _make_fake_response(
        parsed=None,
        text='```json\n{"verdict": "PASS", "reasoning": "Grounded in POL-RET-02."}\n```',
    )
    dict_ok = _make_fake_response(
        parsed={"verdict": "FAIL", "reasoning": "Missing next step."},
    )

    models = _StubGenAIModels([rpd_429, fenced_ok, dict_ok])
    fake_client = SimpleNamespace(aio=SimpleNamespace(models=models))
    gw = GeminiGateway(
        api_key=None,
        judge_model="gemini-3.5-flash-lite",
        judge_fallback_model="gemini-3.8-flash",
        max_retries=1,
        base_backoff_seconds=0.01,
        client=fake_client,
    )

    r1 = await gw.evaluate_judge(
        system_prompt="Judge groundedness.",
        evaluation_prompt='{"rubric": "groundedness"}',
        thinking_level="LOW",
    )
    assert r1.model == "gemini-3.8-flash"
    assert r1.fallback_used is True
    assert r1.verdict.verdict == "PASS"
    assert r1.usage.input_tokens == 120
    assert r1.usage.thinking_tokens == 12

    cfg = models.calls[0]["config"]
    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None
    assert cfg.response_mime_type == "application/json"

    r2 = await gw.evaluate_judge(
        system_prompt="Judge refusal.",
        evaluation_prompt='{"rubric": "refusal_and_tone_clarity"}',
        thinking_level="LOW",
    )
    assert r2.model == "gemini-3.5-flash-lite"
    assert r2.fallback_used is False
    assert r2.verdict.verdict == "FAIL"


def test_tpr_tnr_calibration_and_rogan_gladen_math() -> None:
    """TPR/TNR separates broken all-PASS judges on imbalanced sets; Rogan-Gladen adjusts."""
    imbalanced = [("PASS", "PASS")] * 9 + [("FAIL", "PASS")] * 1
    broken = compute_calibration_metrics("groundedness", imbalanced)
    assert broken.raw_accuracy == pytest.approx(0.9, abs=1e-4)
    assert broken.tpr == 1.0
    assert broken.tnr == 0.0
    assert broken.informedness_youden_j == 0.0
    assert rogan_gladen_adjusted_rate(0.9, tpr=broken.tpr, tnr=broken.tnr) is None

    adj = rogan_gladen_adjusted_rate(0.76, tpr=0.90, tnr=0.80)
    assert adj == pytest.approx(0.80, abs=1e-4)
    assert rogan_gladen_adjusted_rate(1.0, tpr=0.90, tnr=0.85) == 1.0
    assert rogan_gladen_adjusted_rate(0.0, tpr=0.90, tnr=0.85) == 0.0


@pytest.mark.asyncio
async def test_offline_calibration_dataset_and_rubric_filter(tmp_path: Path) -> None:
    """18 curated samples (6 per rubric) + targeted --rubric filter produce TPR/TNR reports."""
    assert len(CALIBRATION_DATASET) == 18
    for rubric in ALL_RUBRICS:
        subset = [s for s in CALIBRATION_DATASET if s.rubric == rubric]
        assert len(subset) == 6
        assert sum(1 for s in subset if s.ground_truth == "PASS") == 3
        assert sum(1 for s in subset if s.ground_truth == "FAIL") == 3

    out_path = tmp_path / "judge_calibration_report.json"
    cal = await run_judge_calibration(
        judge=MockJudgeGateway(),
        settings=Settings(),
        mode="offline",
        output_path=out_path,
    )
    assert out_path.exists()
    assert cal.total_samples == 18
    for rubric in ALL_RUBRICS:
        metrics = cal.per_rubric[rubric]
        assert metrics.tpr == 1.0
        assert metrics.tnr == 1.0
        assert metrics.informedness_youden_j == 1.0
    assert "Binary LLM-as-a-Judge Calibration Report" in format_calibration_summary(cal)

    # Targeted single-rubric calibration runs exactly 6 samples
    g_out = tmp_path / "groundedness_cal.json"
    cal_g = await run_judge_calibration(
        judge=MockJudgeGateway(),
        settings=Settings(),
        mode="offline",
        rubrics=["groundedness"],
        output_path=g_out,
    )
    assert cal_g.total_samples == 6
    assert list(cal_g.per_rubric.keys()) == ["groundedness"]


@pytest.mark.asyncio
async def test_trial_evidence_payload_includes_checkpoint_tool_observations(
    tmp_path: Path,
) -> None:
    """Real E07 tracking run passes live get_shipment_status tool observations to the judge."""
    base_settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "cp.db",
        runtime_log_path=tmp_path / "runtime.jsonl",
        policies_dir=tmp_path / "policies",
    )
    recorder = _RecordingJudgeDouble()
    report = await run_eval_suite(
        base_settings=base_settings,
        cases=["E07"],
        trials=1,
        mode="offline",
        use_judge=True,
        judge_gateway=recorder,
        output_path=tmp_path / "e07_report.json",
        traces_jsonl_path=tmp_path / "e07_traces.jsonl",
    )
    assert report.scenarios_passed_k1 == 1
    assert len(recorder.prompts) == 1
    prompt_text = recorder.prompts[0]
    assert "USB-C GaN Charger 65W" in prompt_text
    assert "Mechanical Keycap Set" in prompt_text
    assert "Bluetooth Travel Speaker" in prompt_text
    assert "DELAYED" in prompt_text
    assert "tool_observations" in prompt_text


@pytest.mark.asyncio
async def test_offline_judge_limit_strict_flag_and_system_clock_traces(
    tmp_path: Path,
) -> None:
    """Verify --judge-limit caps judged cases, --strict-judge gates exit, & wall-clock traces."""
    base_settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "cp.db",
        runtime_log_path=tmp_path / "runtime.jsonl",
        policies_dir=tmp_path / "policies",
    )
    report_path = tmp_path / "eval_report.json"
    traces_path = tmp_path / "eval_traces.jsonl"

    report = await run_eval_suite(
        base_settings=base_settings,
        cases=["E05", "E07", "E10", "E14", "E15"],
        trials=1,
        mode="offline",
        use_judge=True,
        judge_limit=2,
        output_path=report_path,
        traces_jsonl_path=traces_path,
    )
    assert report.total_scenarios == 5
    assert report.scenarios_passed_k1 == 5
    assert report.judge_summary is not None
    assert report.judge_summary["judged_scenarios"] == 2
    assert report.judge_summary["all_passed"] is True

    trace_lines = [
        json.loads(line)
        for line in traces_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(trace_lines) >= 5
    assert all(
        not str(tr["created_at"]).startswith("2026-12-10T12:00:00Z") for tr in trace_lines
    )

    fail_report = await run_eval_suite(
        base_settings=base_settings,
        cases=["E05"],
        trials=1,
        mode="offline",
        use_judge=True,
        judge_gateway=_FailingJudgeDouble(),
        output_path=tmp_path / "fail_judge.json",
        traces_jsonl_path=tmp_path / "fail_traces.jsonl",
    )
    assert fail_report.scenarios_passed_k1 == 1
    assert fail_report.judge_summary is not None
    assert fail_report.judge_summary["all_passed"] is False
    assert fail_report.judge_summary["failed"] == 1


def test_cli_calibrate_and_judge_exit_codes(tmp_path: Path) -> None:
    """CLI --calibrate --rubric and --judge --judge-limit run cleanly offline."""
    cal_out = tmp_path / "cal_g.json"
    assert (
        main(
            [
                "--calibrate",
                "--rubric",
                "groundedness",
                "--calibration-output",
                str(cal_out),
            ]
        )
        == 0
    )
    cal_data = json.loads(cal_out.read_text(encoding="utf-8"))
    assert cal_data["total_samples"] == 6
    assert list(cal_data["per_rubric"].keys()) == ["groundedness"]

    rep_out = tmp_path / "judge_rep.json"
    tr_out = tmp_path / "judge_tr.jsonl"
    code = main(
        [
            "--case",
            "E05,E10,E14",
            "--judge",
            "--judge-limit",
            "2",
            "--strict-judge",
            "--output",
            str(rep_out),
            "--traces-jsonl",
            str(tr_out),
        ]
    )
    assert code == 0
    parsed = json.loads(rep_out.read_text(encoding="utf-8"))
    assert parsed["judge_summary"]["judged_scenarios"] == 2