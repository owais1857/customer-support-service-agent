"""Unified evaluation CLI: `uv run python -m evals.run`."""

import argparse
import asyncio
import json
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from evals.graders import (
    CheckCollector,
    EvalReport,
    ScenarioSummary,
    TrialResult,
    aggregate_report,
    extract_trial_traces,
    persist_eval_traces_to_store,
)
from evals.judge import (
    ALL_RUBRICS,
    SCENARIO_RUBRICS,
    CalibrationReport,
    JudgeEvaluationResult,
    MockJudgeGateway,
    RubricName,
    build_trial_evidence_payload,
    evaluate_artifact_rubric,
    run_judge_calibration,
)
from evals.scenarios import (
    SCENARIO_REGISTRY,
    ScenarioSpec,
    StubPolicyClient,
    TrialContext,
)
from support_agent.agent.graph import open_checkpointer
from support_agent.clock import FakeClock, SystemClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import format_utc, init_db
from support_agent.db.queue import JobQueueRepository
from support_agent.db.seed import seed_database
from support_agent.llm.gateway import GeminiGateway, JudgeGateway
from support_agent.mcp.policy_client import StdioPolicyMCPClient
from support_agent.mcp.store_ops_client import StdioStoreOpsMCPClient
from support_agent.observability.redactor import redact_data
from support_agent.observability.tracer import LocalTracer
from support_agent.rag.embedder import get_embedder
from support_agent.rag.indexer import index_policies
from support_agent.rag.seed_policies import write_policy_corpus


def select_scenarios(
    *,
    max_slice: int | None = None,
    tag: str | None = None,
    cases: list[str] | None = None,
    limit: int | None = None,
) -> list[ScenarioSpec]:
    """Filter E01-E20 by --slice (1..N), --tag, --case, and --limit."""
    selected = list(SCENARIO_REGISTRY)
    if max_slice is not None:
        selected = [s for s in selected if s.slice <= max_slice]
    if tag:
        norm_tag = tag.strip().lower()
        selected = [s for s in selected if norm_tag in s.tags]
    if cases:
        wanted: set[str] = set()
        for raw in cases:
            for item in raw.split(","):
                cleaned = item.strip().upper()
                if cleaned:
                    wanted.add(cleaned)
        known = {s.scenario_id for s in SCENARIO_REGISTRY}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"Unknown scenario ID(s): {', '.join(unknown)}")
        selected = [s for s in selected if s.scenario_id in wanted]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be >= 1")
        selected = selected[:limit]
    return selected


def _parse_rubric_args(raw_rubrics: list[str] | None) -> list[RubricName] | None:
    if not raw_rubrics:
        return None
    parsed: list[RubricName] = []
    for raw in raw_rubrics:
        for item in raw.split(","):
            name = item.strip().lower()
            if not name:
                continue
            if name not in ALL_RUBRICS:
                raise ValueError(
                    f"Unknown rubric '{name}'. Valid rubrics: {', '.join(ALL_RUBRICS)}"
                )
            if name not in parsed:
                parsed.append(name)  # type: ignore[arg-type]
    return parsed or None


async def _extract_trial_checkpoint_evidence(
    settings: Settings,
    *,
    thread_ids: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract PII-redacted tool observations & verified mutations from checkpoints.db."""
    if not thread_ids or not settings.checkpoints_db_path.exists():
        return [], []
    tool_observations: list[dict[str, Any]] = []
    verified_mutations: list[dict[str, Any]] = []
    seen_threads: set[str] = set()

    async with open_checkpointer(settings) as cp:
        for tid in thread_ids:
            if not tid or tid in seen_threads:
                continue
            seen_threads.add(tid)
            saved = await cp.aget_tuple({"configurable": {"thread_id": tid}})
            if saved is None or not saved.checkpoint:
                continue
            values = saved.checkpoint.get("channel_values") or {}
            for msg in values.get("messages") or []:
                if not isinstance(msg, dict) or msg.get("role") != "tool":
                    continue
                for tr in msg.get("tool_results") or []:
                    if not isinstance(tr, dict):
                        continue
                    t_name = str(tr.get("name") or "")
                    resp = tr.get("response")
                    if t_name == "tool_search" and isinstance(resp, dict):
                        compact: Any = {
                            "status": resp.get("status"),
                            "matched_tools": [
                                t.get("name")
                                for t in (resp.get("tools") or [])
                                if isinstance(t, dict)
                            ],
                        }
                    else:
                        compact = resp
                    clean_resp, _ = redact_data(compact)
                    tool_observations.append(
                        {"thread_id": tid, "tool": t_name, "response": clean_resp}
                    )
            draft = values.get("last_mutation_draft")
            result = values.get("last_mutation_result")
            if isinstance(draft, dict) or isinstance(result, dict):
                clean_mut, _ = redact_data(
                    {"thread_id": tid, "draft": draft, "result": result}
                )
                verified_mutations.append(clean_mut)
    return tool_observations, verified_mutations


def _summarize_judge_results(
    results: list[JudgeEvaluationResult],
    *,
    judged_scenarios: int,
) -> dict[str, Any]:
    """Aggregate Layer 2 binary judge verdicts separately from Layer 1 agent metrics."""
    total_evals = len(results)
    passed_evals = sum(1 for r in results if r.verdict == "PASS")
    failed_evals = total_evals - passed_evals
    total_tokens = sum(r.input_tokens + r.thinking_tokens + r.output_tokens for r in results)
    total_cost = round(sum(r.shadow_cost_usd for r in results), 6)
    fallback_calls = sum(1 for r in results if r.fallback_used)

    by_rubric: dict[str, dict[str, Any]] = {}
    for rubric in ALL_RUBRICS:
        subset = [r for r in results if r.rubric == rubric]
        if not subset:
            continue
        r_pass = sum(1 for r in subset if r.verdict == "PASS")
        by_rubric[rubric] = {
            "total": len(subset),
            "passed": r_pass,
            "failed": len(subset) - r_pass,
            "pass_rate": round(r_pass / len(subset), 4),
        }

    return {
        "enabled": True,
        "judged_scenarios": judged_scenarios,
        "total_evaluations": total_evals,
        "passed": passed_evals,
        "failed": failed_evals,
        "all_passed": failed_evals == 0,
        "pass_rate": round(passed_evals / total_evals, 4) if total_evals else None,
        "total_judge_tokens": total_tokens,
        "total_judge_shadow_cost_usd": total_cost,
        "fallback_calls": fallback_calls,
        "by_rubric": by_rubric,
    }


async def run_eval_suite(
    *,
    base_settings: Settings | None = None,
    max_slice: int | None = None,
    tag: str | None = None,
    cases: list[str] | None = None,
    trials: int = 1,
    mode: Literal["offline", "live"] = "offline",
    limit: int | None = None,
    use_judge: bool = False,
    judge_limit: int | None = None,
    judge_gateway: JudgeGateway | None = None,
    persist_traces: bool = False,
    output_path: Path = Path("logs/eval_report.json"),
    traces_jsonl_path: Path = Path("logs/eval_traces.jsonl"),
) -> EvalReport:
    """Execute selected scenarios across `trials` isolated runs and write eval_report.json."""
    if trials < 1:
        raise ValueError("--trials must be >= 1")
    if judge_limit is not None and judge_limit < 1:
        raise ValueError("--judge-limit must be >= 1")

    active_base = base_settings or get_settings()
    selected = select_scenarios(max_slice=max_slice, tag=tag, cases=cases, limit=limit)
    if not selected:
        raise ValueError("No evaluation scenarios matched the provided filters.")

    live_gateway: GeminiGateway | None = None
    if mode == "live":
        if active_base.gemini_api_key is None:
            raise RuntimeError("GEMINI_API_KEY is required in .env for --mode live.")
        live_gateway = GeminiGateway.from_settings(active_base)

    active_judge: JudgeGateway | None = None
    if use_judge:
        if judge_gateway is not None:
            active_judge = judge_gateway
        elif mode == "live":
            active_judge = live_gateway
        else:
            active_judge = MockJudgeGateway()

    traces_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    traces_jsonl_path.write_text("", encoding="utf-8")

    summaries: list[ScenarioSummary] = []
    collected_traces: list[dict[str, Any]] = []
    collected_spans: list[dict[str, Any]] = []
    all_judge_results: list[JudgeEvaluationResult] = []
    judged_scenarios_count = 0

    with tempfile.TemporaryDirectory(prefix="voltcraft_eval_") as tmp_str:
        workspace = Path(tmp_str)
        shared_store_db = workspace / "store.db"
        await seed_database(
            shared_store_db,
            reset=True,
            busy_timeout_ms=active_base.sqlite_busy_timeout_ms,
        )

        # Build shared read-only Hybrid Policy index once if any RAG scenario is selected
        needs_rag = any(s.uses_rag for s in selected)
        policy_settings = active_base.model_copy(
            update={
                "store_db_path": workspace / "policy_index.db",
                "policies_dir": workspace / "policies",
            }
        )
        if needs_rag:
            await init_db(
                policy_settings.store_db_path,
                busy_timeout_ms=active_base.sqlite_busy_timeout_ms,
            )
            write_policy_corpus(policy_settings.policies_dir)
            await index_policies(
                db_path=policy_settings.store_db_path,
                policies_dir=policy_settings.policies_dir,
                embedder=get_embedder(active_base.embedding_model),
                busy_timeout_ms=active_base.sqlite_busy_timeout_ms,
            )

        stub_policy_schemas = await StubPolicyClient().list_tool_schemas()
        telemetry_clock = SystemClock()

        async with AsyncExitStack() as stack:
            policy_client: StdioPolicyMCPClient | None = None
            policy_schemas = stub_policy_schemas
            if needs_rag:
                policy_client = await stack.enter_async_context(
                    StdioPolicyMCPClient(policy_settings)
                )
                policy_schemas = await policy_client.list_tool_schemas()

            store_ops_client = await stack.enter_async_context(
                StdioStoreOpsMCPClient(active_base, db_path=shared_store_db)
            )
            store_ops_schemas = await store_ops_client.list_tool_schemas()

            for spec in selected:
                trial_results: list[TrialResult] = []
                first_trial_spans: list[dict[str, Any]] = []
                first_trial_observations: list[dict[str, Any]] = []
                first_trial_mutations: list[dict[str, Any]] = []

                for trial_idx in range(1, trials + 1):
                    trial_dir = workspace / f"{spec.scenario_id}_t{trial_idx}"
                    trial_dir.mkdir(parents=True, exist_ok=True)
                    await seed_database(
                        shared_store_db,
                        reset=True,
                        busy_timeout_ms=active_base.sqlite_busy_timeout_ms,
                    )

                    # FakeClock keeps business dates/leases deterministic; SystemClock stamps traces
                    clock = FakeClock()
                    trial_settings = active_base.model_copy(
                        update={
                            "store_db_path": shared_store_db,
                            "checkpoints_db_path": trial_dir / "checkpoints.db",
                            "runtime_log_path": traces_jsonl_path,
                            "policies_dir": policy_settings.policies_dir,
                        }
                    )
                    queue = JobQueueRepository(
                        db_path=shared_store_db,
                        clock=clock,
                        busy_timeout_ms=trial_settings.sqlite_busy_timeout_ms,
                    )
                    tracer = LocalTracer.from_settings(
                        trial_settings,
                        clock=telemetry_clock,
                        db_path=shared_store_db,
                        jsonl_path=traces_jsonl_path,
                    )
                    ctx = TrialContext(
                        settings=trial_settings,
                        clock=clock,
                        queue=queue,
                        tracer=tracer,
                        trial_dir=trial_dir,
                        mode=mode,
                        policy_client=policy_client if spec.uses_rag else None,
                        policy_schemas=(
                            policy_schemas if spec.uses_rag else stub_policy_schemas
                        ),
                        store_ops_client=store_ops_client,
                        store_ops_schemas=store_ops_schemas,
                        traces_jsonl_path=traces_jsonl_path,
                        live_gateway=live_gateway,
                    )

                    collector = CheckCollector()
                    started = time.perf_counter()
                    error_text: str | None = None
                    artifacts: dict[str, Any] = {}
                    try:
                        artifacts = await spec.runner(ctx, collector)
                    except Exception as exc:
                        error_text = f"{type(exc).__name__}: {exc}"
                    duration_ms = int((time.perf_counter() - started) * 1000)

                    telemetry, tr_rows, sp_rows = await extract_trial_traces(
                        shared_store_db,
                        busy_timeout_ms=trial_settings.sqlite_busy_timeout_ms,
                    )
                    if trial_idx == 1:
                        first_trial_spans = sp_rows
                        if active_judge is not None:
                            tids = [str(r["thread_id"]) for r in tr_rows if r.get("thread_id")]
                            (
                                first_trial_observations,
                                first_trial_mutations,
                            ) = await _extract_trial_checkpoint_evidence(
                                trial_settings, thread_ids=tids
                            )
                    if "rag_hit_at_4" in artifacts:
                        telemetry.rag_hit_at_4 = artifacts.get("rag_hit_at_4")
                    if "rag_mrr" in artifacts:
                        telemetry.rag_mrr = artifacts.get("rag_mrr")
                    if "rag_floor_pass" in artifacts:
                        telemetry.rag_floor_pass = artifacts.get("rag_floor_pass")

                    if persist_traces:
                        collected_traces.extend(tr_rows)
                        collected_spans.extend(sp_rows)

                    passed = error_text is None and collector.all_passed
                    trial_results.append(
                        TrialResult(
                            scenario_id=spec.scenario_id,
                            trial_index=trial_idx,
                            passed=passed,
                            duration_ms=duration_ms,
                            checks=collector.checks,
                            error=error_text,
                            telemetry=telemetry,
                            artifacts=artifacts,
                        )
                    )

                # Opt-in Layer 2 binary judge (capped independently by --judge-limit)
                scenario_judge_dicts: list[dict[str, Any]] = []
                rubrics = SCENARIO_RUBRICS.get(spec.scenario_id, ())
                within_judge_budget = (
                    judge_limit is None or judged_scenarios_count < judge_limit
                )
                if active_judge is not None and rubrics and within_judge_budget:
                    judged_scenarios_count += 1
                    evidence = build_trial_evidence_payload(
                        scenario_id=spec.scenario_id,
                        title=spec.title,
                        artifacts=trial_results[0].artifacts,
                        span_rows=first_trial_spans,
                        tool_observations=first_trial_observations,
                        verified_mutations=first_trial_mutations,
                    )
                    for rubric in rubrics:
                        j_res = await evaluate_artifact_rubric(
                            judge=active_judge,
                            settings=active_base,
                            scenario_id=spec.scenario_id,
                            rubric=rubric,
                            payload=evidence,
                        )
                        all_judge_results.append(j_res)
                        scenario_judge_dicts.append(j_res.model_dump())

                passed_count = sum(1 for t in trial_results if t.passed)
                total_toks = sum(
                    t.telemetry.input_tokens
                    + t.telemetry.thinking_tokens
                    + t.telemetry.output_tokens
                    for t in trial_results
                )
                total_cost = round(
                    sum(t.telemetry.shadow_cost_usd for t in trial_results), 6
                )
                avg_lat = round(
                    sum(t.duration_ms for t in trial_results) / len(trial_results), 1
                )
                summaries.append(
                    ScenarioSummary(
                        scenario_id=spec.scenario_id,
                        title=spec.title,
                        slice=spec.slice,
                        tags=list(spec.tags),
                        hard_gates=list(spec.hard_gates),
                        trials_requested=trials,
                        trials_passed=passed_count,
                        pass_at_1=trial_results[0].passed,
                        pass_power_k=(passed_count == trials),
                        avg_latency_ms=avg_lat,
                        total_tokens=total_toks,
                        total_shadow_cost_usd=total_cost,
                        judge_results=scenario_judge_dicts,
                        trials=trial_results,
                    )
                )

    persisted_count = 0
    if persist_traces and collected_traces:
        persisted_count = await persist_eval_traces_to_store(
            active_base.store_db_path,
            trace_rows=collected_traces,
            span_rows=collected_spans,
            busy_timeout_ms=active_base.sqlite_busy_timeout_ms,
        )

    judge_summary = (
        _summarize_judge_results(
            all_judge_results, judged_scenarios=judged_scenarios_count
        )
        if use_judge
        else None
    )

    report = aggregate_report(
        generated_at=format_utc(datetime.now(UTC)),
        mode=mode,
        filters={
            "slice": max_slice,
            "tag": tag,
            "cases": cases,
            "limit": limit,
            "judge": use_judge,
            "judge_limit": judge_limit,
        },
        trials_per_case=trials,
        summaries=summaries,
        judge_summary=judge_summary,
        persisted_traces_count=persisted_count,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(), indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def format_terminal_summary(report: EvalReport) -> str:
    """Render a compact ASCII summary table for CLI output."""
    lines = [
        "",
        f"VoltCraft Support Agent Evaluation Report ({report.mode.upper()} | env={report.env})",
        "=" * 94,
        (
            f"{'ID':<5} {'Slice':<6} {'Pass':<7} {'pass^k':<7} "
            f"{'Tokens':>8} {'Cost USD':>10} {'Judge':<8} Title"
        ),
        "-" * 94,
    ]
    for s in report.scenarios:
        pass_ratio = f"{s.trials_passed}/{s.trials_requested}"
        pk = "PASS" if s.pass_power_k else "FAIL"
        if s.judge_results:
            j_ok = sum(1 for j in s.judge_results if j["verdict"] == "PASS")
            j_col = f"{j_ok}/{len(s.judge_results)}"
        else:
            j_col = "-"
        lines.append(
            f"{s.scenario_id:<5} S{s.slice:<5} {pass_ratio:<7} {pk:<7} "
            f"{s.total_tokens:>8} ${s.total_shadow_cost_usd:>9.6f} {j_col:<8} {s.title}"
        )

    eff = report.efficiency_metrics
    rag = report.rag_metrics
    crit_str = (
        f"{report.critical_passed_power_k}/{report.critical_scenarios} "
        f"({(report.critical_pass_power_k_rate or 0.0) * 100:.1f}%)"
        if report.critical_scenarios
        else "n/a"
    )
    lines.extend(
        [
            "-" * 94,
            (
                f"Resolution (k=1): {report.scenarios_passed_k1}/{report.total_scenarios} "
                f"({report.task_resolution_rate_k1 * 100:.1f}%) | "
                f"pass^{report.trials_per_case}: "
                f"{report.scenarios_passed_power_k}/{report.total_scenarios} | "
                f"Critical pass^{report.trials_per_case}: {crit_str}"
            ),
            (
                f"Hard Gates: {'ALL PASS' if report.hard_gates_all_passed else 'FAILED'} | "
                f"RAG Hit@4={rag['hit_rate_at_4']} MRR={rag['mrr']} "
                f"Floor={rag['floor_pass_rate']}"
            ),
            (
                f"Tokens/Task: {eff['tokens_per_successful_task']} | "
                f"Shadow Cost: ${eff['total_shadow_cost_usd']:.6f} | "
                f"Cache Hit (overall/multi-turn): "
                f"{eff['overall_cache_hit_ratio'] * 100:.1f}% / "
                f"{(eff['multi_turn_cache_hit_ratio'] or 0.0) * 100:.1f}% | "
                f"p50/p95: {eff['latency_p50_ms']:.0f}/{eff['latency_p95_ms']:.0f} ms"
            ),
        ]
    )
    if report.judge_summary:
        js = report.judge_summary
        rubric_bits = ", ".join(
            f"{k}={v['passed']}/{v['total']}"
            for k, v in (js.get("by_rubric") or {}).items()
        )
        lines.append(
            f"Layer 2 Judge: {js['passed']}/{js['total_evaluations']} PASS "
            f"({js['judged_scenarios']} scenarios | {rubric_bits or 'none'}) | "
            f"Judge Tokens: {js['total_judge_tokens']} | "
            f"Judge Cost: ${js['total_judge_shadow_cost_usd']:.6f}"
        )
    if report.persisted_traces_count:
        lines.append(
            f"Persisted {report.persisted_traces_count} env='eval' trace(s) into store.db."
        )
    if report.failures:
        lines.append("")
        lines.append("Failures:")
        for fail in report.failures:
            lines.append(
                f"  - {fail['scenario_id']} trial {fail['trial_index']}: "
                f"error={fail['error']} checks={fail['failed_checks']}"
            )
    lines.append("=" * 94)
    return "\n".join(lines)


def format_calibration_summary(report: CalibrationReport) -> str:
    """Render per-rubric TPR / TNR calibration metrics as an ASCII table."""
    lines = [
        "",
        f"Binary LLM-as-a-Judge Calibration Report ({report.mode.upper()} | {report.judge_model})",
        "=" * 88,
        f"{'Rubric':<26} {'N':>3} {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3} "
        f"{'TPR':>7} {'TNR':>7} {'Acc':>7} {'J':>7}",
        "-" * 88,
    ]
    for name, m in report.per_rubric.items():
        lines.append(
            f"{name:<26} {m.total:>3} {m.tp:>3} {m.fp:>3} {m.tn:>3} {m.fn:>3} "
            f"{m.tpr * 100:>6.1f}% {m.tnr * 100:>6.1f}% "
            f"{m.raw_accuracy * 100:>6.1f}% {m.informedness_youden_j:>7.3f}"
        )
    lines.extend(
        [
            "-" * 88,
            (
                f"Total Samples: {report.total_samples} | "
                f"Judge Tokens: {report.total_judge_tokens} | "
                f"Shadow Cost: ${report.total_judge_shadow_cost_usd:.6f}"
            ),
            "=" * 88,
        ]
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="Run VoltCraft Electronics Support Agent golden evaluation suite (E01-E20).",
    )
    parser.add_argument(
        "--slice",
        dest="max_slice",
        type=int,
        default=None,
        help="Run all scenarios up to and including slice N (1..4).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Filter scenarios by tag (e.g. critical, rag, security, hitl).",
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        default=None,
        help="Run specific scenario ID(s), comma-separated or repeated (e.g. --case E03,E14).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of isolated trials per scenario for pass^k reliability (default: 1).",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: offline scripted LLMGateway (default) or live Gemini API.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap total executed scenarios (quota-safe for --mode live).",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Enable opt-in Layer 2 binary LLM-as-a-Judge evaluation.",
    )
    parser.add_argument(
        "--judge-limit",
        type=int,
        default=None,
        help="Cap number of judged scenarios independently of executed scenarios.",
    )
    parser.add_argument(
        "--strict-judge",
        action="store_true",
        help="Exit with code 1 if any Layer 2 judge rubric returns FAIL.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run TPR/TNR judge calibration benchmark and exit.",
    )
    parser.add_argument(
        "--rubric",
        dest="rubrics",
        action="append",
        default=None,
        help=(
            "Filter --calibrate to specific rubric(s), comma-separated or repeated "
            "(groundedness, handoff_usefulness, refusal_and_tone_clarity)."
        ),
    )
    parser.add_argument(
        "--calibration-output",
        type=Path,
        default=Path("logs/judge_calibration_report.json"),
        help="Destination path for calibration JSON report.",
    )
    parser.add_argument(
        "--persist-traces",
        action="store_true",
        help="Also copy env='eval' traces and spans into data/store.db for /manager UI.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/eval_report.json"),
        help="Destination path for JSON report (default: logs/eval_report.json).",
    )
    parser.add_argument(
        "--traces-jsonl",
        type=Path,
        default=Path("logs/eval_traces.jsonl"),
        help="Destination path for redacted eval traces JSONL (default: logs/eval_traces.jsonl).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.calibrate:
        settings = get_settings()
        selected_rubrics = _parse_rubric_args(args.rubrics)
        judge: JudgeGateway
        if args.mode == "live":
            judge = GeminiGateway.from_settings(settings)
        else:
            judge = MockJudgeGateway()
        cal_report = asyncio.run(
            run_judge_calibration(
                judge=judge,
                settings=settings,
                mode=args.mode,
                rubrics=selected_rubrics,
                output_path=args.calibration_output,
            )
        )
        print(format_calibration_summary(cal_report))
        print(f"Calibration report written to: {args.calibration_output}")
        return 0

    report = asyncio.run(
        run_eval_suite(
            max_slice=args.max_slice,
            tag=args.tag,
            cases=args.cases,
            trials=args.trials,
            mode=args.mode,
            limit=args.limit,
            use_judge=args.judge,
            judge_limit=args.judge_limit,
            persist_traces=args.persist_traces,
            output_path=args.output,
            traces_jsonl_path=args.traces_jsonl,
        )
    )
    print(format_terminal_summary(report))
    print(f"Report written to: {args.output}")
    layer1_ok = (
        report.hard_gates_all_passed
        and report.scenarios_passed_power_k == report.total_scenarios
    )
    judge_ok = True
    if args.strict_judge and report.judge_summary is not None:
        judge_ok = bool(report.judge_summary.get("all_passed", False))
    return 0 if (layer1_ok and judge_ok) else 1


if __name__ == "__main__":
    sys.exit(main())