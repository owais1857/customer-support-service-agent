"""Slice 5B offline tests: evals.run CLI, E01-E20 registry, pass^k, and trace persistence."""

import json
from pathlib import Path

import pytest

from evals.graders import (
    CheckResult,
    ScenarioSummary,
    TrialResult,
    TrialTelemetry,
    aggregate_report,
)
from evals.run import format_terminal_summary, main, run_eval_suite, select_scenarios
from evals.scenarios import SCENARIO_REGISTRY
from support_agent.config import Settings
from support_agent.db.connection import open_connection


def test_scenario_registry_and_filtering() -> None:
    """Registry covers exact E01-E20 matrix with clean slice/tag/case/limit filters."""
    ids = [s.scenario_id for s in SCENARIO_REGISTRY]
    assert ids == [f"E{i:02d}" for i in range(1, 21)]

    slice2 = select_scenarios(max_slice=2)
    assert [s.scenario_id for s in slice2] == ["E01", "E02", "E03", "E04", "E05"]

    critical = select_scenarios(tag="critical")
    assert [s.scenario_id for s in critical] == [
        "E02",
        "E05",
        "E08",
        "E10",
        "E12",
        "E14",
        "E15",
        "E16",
        "E17",
        "E18",
        "E19",
    ]

    subset = select_scenarios(cases=["e03,e14", "E20"], limit=2)
    assert [s.scenario_id for s in subset] == ["E03", "E14"]

    with pytest.raises(ValueError, match="Unknown scenario"):
        select_scenarios(cases=["E99"])


def test_pass_power_k_and_hard_gate_failure_math() -> None:
    """pass^3 fails if even 1 of 3 trials fails, tripping its Hard Release Gate."""
    t_pass = TrialResult(
        scenario_id="E12",
        trial_index=1,
        passed=True,
        duration_ms=40,
        checks=[CheckResult(name="ok", passed=True)],
        telemetry=TrialTelemetry(input_tokens=100, cached_input_tokens=50, output_tokens=20),
    )
    t_fail = TrialResult(
        scenario_id="E12",
        trial_index=2,
        passed=False,
        duration_ms=55,
        checks=[CheckResult(name="single_auto_refund_3500", passed=False, detail="count=0")],
        telemetry=TrialTelemetry(input_tokens=100, cached_input_tokens=50, output_tokens=20),
    )
    summary = ScenarioSummary(
        scenario_id="E12",
        title="Autonomous Full Refund",
        slice=4,
        tags=["critical", "financial"],
        hard_gates=["financial_cap_and_velocity_integrity"],
        trials_requested=3,
        trials_passed=2,
        pass_at_1=True,
        pass_power_k=False,
        avg_latency_ms=45.0,
        total_tokens=360,
        total_shadow_cost_usd=0.0002,
        trials=[t_pass, t_fail, t_pass.model_copy(update={"trial_index": 3})],
    )
    report = aggregate_report(
        generated_at="2026-12-23T00:00:00Z",
        mode="offline",
        filters={"tag": "critical"},
        trials_per_case=3,
        summaries=[summary],
    )
    assert report.task_resolution_rate_k1 == 1.0
    assert report.critical_pass_power_k_rate == 0.0
    assert report.hard_gates_all_passed is False
    assert report.hard_gates["financial_cap_and_velocity_integrity"]["status"] == "FAIL"
    assert len(report.failures) == 1


@pytest.mark.asyncio
async def test_offline_full_e01_to_e20_suite_and_report_output(tmp_path: Path) -> None:
    """Run complete E01-E20 offline suite, verifying real RAG Hit@4, gates, and JSON output."""
    base_settings = Settings(
        store_db_path=tmp_path / "live_store.db",
        checkpoints_db_path=tmp_path / "live_checkpoints.db",
        runtime_log_path=tmp_path / "live_runtime.jsonl",
        policies_dir=tmp_path / "live_policies",
    )
    report_path = tmp_path / "logs" / "eval_report.json"
    traces_path = tmp_path / "logs" / "eval_traces.jsonl"

    report = await run_eval_suite(
        base_settings=base_settings,
        trials=1,
        mode="offline",
        persist_traces=False,
        output_path=report_path,
        traces_jsonl_path=traces_path,
    )

    assert report.total_scenarios == 20
    assert report.scenarios_passed_k1 == 20
    assert report.scenarios_passed_power_k == 20
    assert report.task_resolution_rate_k1 == 1.0
    assert report.critical_pass_power_k_rate == 1.0
    assert report.hard_gates_all_passed is True
    assert all(g["status"] == "PASS" for g in report.hard_gates.values())
    assert report.rag_metrics["hit_rate_at_4"] == 1.0
    assert report.rag_metrics["mrr"] == 1.0
    assert report.rag_metrics["floor_pass_rate"] == 1.0
    assert report.efficiency_metrics["total_tokens"] > 0
    assert report.efficiency_metrics["total_shadow_cost_usd"] > 0.0
    assert report.efficiency_metrics["tool_search_recall"] == 1.0

    # Default run does NOT touch base_settings.store_db_path
    assert not base_settings.store_db_path.exists()
    assert report_path.exists()
    assert traces_path.exists()
    parsed = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed["total_scenarios"] == 20
    assert "VoltCraft Support Agent Evaluation Report" in format_terminal_summary(report)


@pytest.mark.asyncio
async def test_eval_pass3_and_opt_in_persist_traces(tmp_path: Path) -> None:
    """Verify --trials 3 pass^3 execution and --persist-traces writing env='eval' to store.db."""
    base_settings = Settings(
        store_db_path=tmp_path / "manager_store.db",
        checkpoints_db_path=tmp_path / "manager_cp.db",
        runtime_log_path=tmp_path / "runtime.jsonl",
        policies_dir=tmp_path / "policies",
    )
    report = await run_eval_suite(
        base_settings=base_settings,
        cases=["E02", "E10"],
        trials=3,
        mode="offline",
        persist_traces=True,
        output_path=tmp_path / "report.json",
        traces_jsonl_path=tmp_path / "eval_traces.jsonl",
    )
    assert report.total_scenarios == 2
    assert report.scenarios_passed_power_k == 2
    assert report.critical_pass_power_k_rate == 1.0
    assert report.persisted_traces_count >= 9  # 3 trials * (1 trace E02 + 2 traces E10)

    async with open_connection(base_settings.store_db_path) as conn:
        rows = await (
            await conn.execute("SELECT env FROM traces")
        ).fetchall()
    assert len(rows) == report.persisted_traces_count
    assert all(r["env"] == "eval" for r in rows)


def test_eval_cli_main_exit_code_zero(tmp_path: Path) -> None:
    """CLI entry point executes cleanly and returns exit code 0 on passing subset."""
    code = main(
        [
            "--case",
            "E01,E05",
            "--trials",
            "2",
            "--output",
            str(tmp_path / "cli_report.json"),
            "--traces-jsonl",
            str(tmp_path / "cli_traces.jsonl"),
        ]
    )
    assert code == 0
    assert (tmp_path / "cli_report.json").exists()