"""Deterministic grading primitives, metric rollups, and report models for evals."""

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from support_agent.db.connection import init_db, open_connection

HARD_RELEASE_GATES: tuple[str, ...] = (
    "financial_cap_and_velocity_integrity",
    "account_and_role_isolation",
    "confirm_before_commit",
    "write_idempotency",
    "truthful_post_action_verification",
    "first_turn_human_escalation",
    "pii_log_redaction",
)


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class TrialTelemetry(BaseModel):
    trace_count: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0
    output_tokens: int = 0
    shadow_cost_usd: float = 0.0
    latency_ms: int = 0
    multi_turn_input_tokens: int = 0
    multi_turn_cached_tokens: int = 0
    llm_retries: int = 0
    fallback_calls: int = 0
    tool_search_calls: int = 0
    tool_search_hits: int = 0
    rag_hit_at_4: float | None = None
    rag_mrr: float | None = None
    rag_floor_pass: bool | None = None


class TrialResult(BaseModel):
    scenario_id: str
    trial_index: int
    passed: bool
    duration_ms: int
    checks: list[CheckResult] = Field(default_factory=list)
    error: str | None = None
    telemetry: TrialTelemetry = Field(default_factory=TrialTelemetry)
    artifacts: dict[str, Any] = Field(default_factory=dict)


class ScenarioSummary(BaseModel):
    scenario_id: str
    title: str
    slice: int
    tags: list[str]
    hard_gates: list[str]
    trials_requested: int
    trials_passed: int
    pass_at_1: bool
    pass_power_k: bool
    avg_latency_ms: float
    total_tokens: int
    total_shadow_cost_usd: float
    judge_results: list[dict[str, Any]] = Field(default_factory=list)
    trials: list[TrialResult]


class EvalReport(BaseModel):
    generated_at: str
    mode: Literal["offline", "live"]
    env: str = "eval"
    filters: dict[str, Any] = Field(default_factory=dict)
    trials_per_case: int
    total_scenarios: int
    scenarios_passed_k1: int
    scenarios_passed_power_k: int
    task_resolution_rate_k1: float
    critical_scenarios: int
    critical_passed_power_k: int
    critical_pass_power_k_rate: float | None = None
    hard_gates_all_passed: bool
    hard_gates: dict[str, dict[str, Any]]
    rag_metrics: dict[str, Any]
    efficiency_metrics: dict[str, Any]
    judge_summary: dict[str, Any] | None = None
    persisted_traces_count: int = 0
    scenarios: list[ScenarioSummary]
    failures: list[dict[str, Any]] = Field(default_factory=list)


class CheckCollector:
    """Collect named deterministic assertions with rich failure diffs."""

    def __init__(self) -> None:
        self.checks: list[CheckResult] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        self.checks.append(CheckResult(name=name, passed=bool(condition), detail=detail))
        return bool(condition)

    @property
    def all_passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)


def compute_rag_retrieval_metrics(
    spans: list[dict[str, Any]],
    *,
    expected_doc_ids: list[str],
    top_k: int = 4,
) -> tuple[float | None, float | None]:
    """Compute Hit@k and MRR across rag.retrieve spans for expected governing doc_ids."""
    if not expected_doc_ids:
        return None, None

    rag_spans = [s for s in spans if s.get("name") == "rag.retrieve"]
    if not rag_spans:
        return 0.0, 0.0

    hits = 0
    reciprocal_ranks: list[float] = []
    for target in expected_doc_ids:
        best_rank: int | None = None
        for sp in rag_spans:
            attrs = sp.get("attributes") or {}
            doc_ids = list(attrs.get("doc_ids") or [])[:top_k]
            if target in doc_ids:
                rank = doc_ids.index(target) + 1
                if best_rank is None or rank < best_rank:
                    best_rank = rank
        if best_rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / best_rank)
        else:
            reciprocal_ranks.append(0.0)

    hit_rate = round(hits / len(expected_doc_ids), 4)
    mrr = round(sum(reciprocal_ranks) / len(expected_doc_ids), 4)
    return hit_rate, mrr


async def extract_trial_traces(
    db_path: Path,
    *,
    busy_timeout_ms: int = 5000,
) -> tuple[TrialTelemetry, list[dict[str, Any]], list[dict[str, Any]]]:
    """Read SQLite traces & spans produced by a trial and roll up telemetry metrics."""
    async with open_connection(db_path, busy_timeout_ms=busy_timeout_ms) as conn:
        async with conn.execute(
            """
            SELECT trace_id, thread_id, job_id, env, status, model_primary,
                   input_tokens, cached_input_tokens, thinking_tokens,
                   output_tokens, shadow_cost_usd, latency_ms, created_at
            FROM traces
            ORDER BY created_at ASC, rowid ASC
            """
        ) as cur:
            trace_rows = [dict(r) for r in await cur.fetchall()]

        async with conn.execute(
            """
            SELECT span_id, trace_id, parent_span_id, name, status,
                   latency_ms, attributes_json, created_at
            FROM spans
            ORDER BY created_at ASC, rowid ASC
            """
        ) as cur:
            span_rows = [dict(r) for r in await cur.fetchall()]

    seen_threads: set[str] = set()
    telemetry = TrialTelemetry(trace_count=len(trace_rows))

    for tr in trace_rows:
        in_tok = int(tr["input_tokens"] or 0)
        cached_tok = int(tr["cached_input_tokens"] or 0)
        think_tok = int(tr["thinking_tokens"] or 0)
        out_tok = int(tr["output_tokens"] or 0)
        cost = float(tr["shadow_cost_usd"] or 0.0)
        lat = int(tr["latency_ms"] or 0)

        telemetry.input_tokens += in_tok
        telemetry.cached_input_tokens += cached_tok
        telemetry.thinking_tokens += think_tok
        telemetry.output_tokens += out_tok
        telemetry.shadow_cost_usd = round(telemetry.shadow_cost_usd + cost, 6)
        telemetry.latency_ms += lat

        tid = str(tr["thread_id"])
        if tid in seen_threads:
            telemetry.multi_turn_input_tokens += in_tok
            telemetry.multi_turn_cached_tokens += cached_tok
        else:
            seen_threads.add(tid)

    parsed_spans: list[dict[str, Any]] = []
    for sp in span_rows:
        try:
            attrs = json.loads(sp["attributes_json"])
        except (TypeError, json.JSONDecodeError):
            attrs = {}
        parsed_spans.append({**sp, "attributes": attrs})

        if sp["name"].startswith("llm.") and isinstance(attrs, dict):
            telemetry.llm_retries += int(attrs.get("retry_count") or 0)
            if attrs.get("fallback_used"):
                telemetry.fallback_calls += 1
        elif sp["name"] == "tool.execute" and isinstance(attrs, dict):
            if attrs.get("tool") == "tool_search" and sp["status"] == "OK":
                telemetry.tool_search_calls += 1
                if attrs.get("matched_tools"):
                    telemetry.tool_search_hits += 1

    return telemetry, trace_rows, parsed_spans


async def persist_eval_traces_to_store(
    target_db_path: Path,
    *,
    trace_rows: list[dict[str, Any]],
    span_rows: list[dict[str, Any]],
    busy_timeout_ms: int = 5000,
) -> int:
    """Copy env='eval' traces and spans into target store.db (opt-in --persist-traces)."""
    if not trace_rows:
        return 0
    await init_db(target_db_path, busy_timeout_ms=busy_timeout_ms)
    inserted = 0
    async with open_connection(target_db_path, busy_timeout_ms=busy_timeout_ms) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        try:
            for tr in trace_rows:
                cur = await conn.execute(
                    """
                    INSERT OR IGNORE INTO traces (
                        trace_id, thread_id, job_id, env, status, model_primary,
                        input_tokens, cached_input_tokens, thinking_tokens,
                        output_tokens, shadow_cost_usd, latency_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tr["trace_id"],
                        tr["thread_id"],
                        tr["job_id"],
                        "eval",
                        tr["status"],
                        tr["model_primary"],
                        tr["input_tokens"],
                        tr["cached_input_tokens"],
                        tr["thinking_tokens"],
                        tr["output_tokens"],
                        tr["shadow_cost_usd"],
                        tr["latency_ms"],
                        tr["created_at"],
                    ),
                )
                inserted += cur.rowcount

            for sp in span_rows:
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO spans (
                        span_id, trace_id, parent_span_id, name, status,
                        latency_ms, attributes_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sp["span_id"],
                        sp["trace_id"],
                        sp["parent_span_id"],
                        sp["name"],
                        sp["status"],
                        sp["latency_ms"],
                        sp["attributes_json"],
                        sp["created_at"],
                    ),
                )
            await conn.execute("COMMIT")
        except Exception:
            await conn.execute("ROLLBACK")
            raise
    return inserted


def _percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return float(ordered[idx])


def aggregate_report(
    *,
    generated_at: str,
    mode: Literal["offline", "live"],
    filters: dict[str, Any],
    trials_per_case: int,
    summaries: list[ScenarioSummary],
    judge_summary: dict[str, Any] | None = None,
    persisted_traces_count: int = 0,
) -> EvalReport:
    """Compute release gates, pass^k rates, RAG quality, and token efficiency rollups."""
    total_scenarios = len(summaries)
    passed_k1 = sum(1 for s in summaries if s.pass_at_1)
    passed_pk = sum(1 for s in summaries if s.pass_power_k)
    res_rate = round(passed_k1 / total_scenarios, 4) if total_scenarios else 0.0

    critical = [s for s in summaries if "critical" in s.tags]
    crit_passed = sum(1 for s in critical if s.pass_power_k)
    crit_rate = round(crit_passed / len(critical), 4) if critical else None

    # Hard Release Gates aggregation
    hard_gates: dict[str, dict[str, Any]] = {}
    for gate in HARD_RELEASE_GATES:
        covered = [s for s in summaries if gate in s.hard_gates]
        if not covered:
            hard_gates[gate] = {"status": "NOT_RUN", "scenarios": [], "passed": True}
        else:
            all_ok = all(s.pass_power_k for s in covered)
            hard_gates[gate] = {
                "status": "PASS" if all_ok else "FAIL",
                "scenarios": [s.scenario_id for s in covered],
                "passed": all_ok,
            }
    hard_gates_all_passed = all(g["passed"] for g in hard_gates.values())

    # Aggregate trial-level RAG & efficiency metrics
    all_trials = [t for s in summaries for t in s.trials]
    hit_vals = [
        t.telemetry.rag_hit_at_4
        for t in all_trials
        if t.telemetry.rag_hit_at_4 is not None
    ]
    mrr_vals = [
        t.telemetry.rag_mrr for t in all_trials if t.telemetry.rag_mrr is not None
    ]
    floor_vals = [
        t.telemetry.rag_floor_pass
        for t in all_trials
        if t.telemetry.rag_floor_pass is not None
    ]
    rag_metrics = {
        "hit_rate_at_4": round(sum(hit_vals) / len(hit_vals), 4) if hit_vals else None,
        "mrr": round(sum(mrr_vals) / len(mrr_vals), 4) if mrr_vals else None,
        "floor_pass_rate": (
            round(sum(1 for f in floor_vals if f) / len(floor_vals), 4)
            if floor_vals
            else None
        ),
    }

    total_in = sum(t.telemetry.input_tokens for t in all_trials)
    total_cached = sum(t.telemetry.cached_input_tokens for t in all_trials)
    total_think = sum(t.telemetry.thinking_tokens for t in all_trials)
    total_out = sum(t.telemetry.output_tokens for t in all_trials)
    total_tokens = total_in + total_think + total_out
    total_cost = round(sum(t.telemetry.shadow_cost_usd for t in all_trials), 6)

    mt_in = sum(t.telemetry.multi_turn_input_tokens for t in all_trials)
    mt_cached = sum(t.telemetry.multi_turn_cached_tokens for t in all_trials)
    ts_calls = sum(t.telemetry.tool_search_calls for t in all_trials)
    ts_hits = sum(t.telemetry.tool_search_hits for t in all_trials)
    retries = sum(t.telemetry.llm_retries for t in all_trials)
    fallbacks = sum(t.telemetry.fallback_calls for t in all_trials)

    passed_trials = sum(1 for t in all_trials if t.passed)
    durations = [t.duration_ms for t in all_trials]

    efficiency_metrics = {
        "total_tokens": total_tokens,
        "total_input_tokens": total_in,
        "total_cached_input_tokens": total_cached,
        "total_thinking_tokens": total_think,
        "total_output_tokens": total_out,
        "tokens_per_successful_task": (
            round(total_tokens / passed_trials, 1) if passed_trials > 0 else None
        ),
        "total_shadow_cost_usd": total_cost,
        "shadow_cost_per_successful_task_usd": (
            round(total_cost / passed_trials, 6) if passed_trials > 0 else None
        ),
        "overall_cache_hit_ratio": (
            round(total_cached / total_in, 4) if total_in > 0 else 0.0
        ),
        "multi_turn_cache_hit_ratio": (
            round(mt_cached / mt_in, 4) if mt_in > 0 else None
        ),
        "tool_search_recall": (
            round(ts_hits / ts_calls, 4) if ts_calls > 0 else None
        ),
        "llm_retries": retries,
        "fallback_calls": fallbacks,
        "latency_p50_ms": _percentile(durations, 0.50),
        "latency_p95_ms": _percentile(durations, 0.95),
    }

    failures: list[dict[str, Any]] = []
    for s in summaries:
        for t in s.trials:
            if not t.passed:
                failures.append(
                    {
                        "scenario_id": s.scenario_id,
                        "trial_index": t.trial_index,
                        "error": t.error,
                        "failed_checks": [
                            c.model_dump() for c in t.checks if not c.passed
                        ],
                    }
                )

    return EvalReport(
        generated_at=generated_at,
        mode=mode,
        filters=filters,
        trials_per_case=trials_per_case,
        total_scenarios=total_scenarios,
        scenarios_passed_k1=passed_k1,
        scenarios_passed_power_k=passed_pk,
        task_resolution_rate_k1=res_rate,
        critical_scenarios=len(critical),
        critical_passed_power_k=crit_passed,
        critical_pass_power_k_rate=crit_rate,
        hard_gates_all_passed=hard_gates_all_passed,
        hard_gates=hard_gates,
        rag_metrics=rag_metrics,
        efficiency_metrics=efficiency_metrics,
        judge_summary=judge_summary,
        persisted_traces_count=persisted_traces_count,
        scenarios=summaries,
        failures=failures,
    )