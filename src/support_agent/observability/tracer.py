import json
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from support_agent.clock import Clock
from support_agent.config import DEFAULT_MODEL_PRICING_PER_1M, Settings
from support_agent.db.connection import format_utc, open_connection
from support_agent.observability.redactor import redact_data

# Backward-compatible alias backed by config.py SSOT
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = DEFAULT_MODEL_PRICING_PER_1M


def _raw_shadow_cost(
    *,
    model: str | None,
    input_tokens: int,
    cached_input_tokens: int,
    thinking_tokens: int,
    output_tokens: int,
    pricing_per_1m: dict[str, dict[str, float]] | None = None,
) -> float:
    rates_table = pricing_per_1m if pricing_per_1m is not None else MODEL_PRICING_PER_1M
    if not model or model not in rates_table:
        return 0.0
    rates = rates_table[model]
    uncached_input = max(0, input_tokens - cached_input_tokens)
    return (
        (uncached_input * rates.get("input", 0.0))
        + (cached_input_tokens * rates.get("cached_input", 0.0))
        + (thinking_tokens * rates.get("thinking", 0.0))
        + (output_tokens * rates.get("output", 0.0))
    ) / 1_000_000


def estimate_shadow_cost(
    *,
    model: str | None,
    input_tokens: int,
    cached_input_tokens: int,
    thinking_tokens: int,
    output_tokens: int,
    pricing_per_1m: dict[str, dict[str, float]] | None = None,
) -> float:
    """Estimate production USD cost for a single model call even on free-tier APIs."""
    return round(
        _raw_shadow_cost(
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            thinking_tokens=thinking_tokens,
            output_tokens=output_tokens,
            pricing_per_1m=pricing_per_1m,
        ),
        6,
    )


class SpanRecord(BaseModel):
    span_id: str = Field(default_factory=lambda: f"sp_{uuid4().hex[:12]}")
    parent_span_id: str | None = None
    name: str
    status: str = "OK"
    latency_ms: int = 0
    attributes: dict[str, Any] = Field(default_factory=dict)


class TraceRecord(BaseModel):
    trace_id: str = Field(default_factory=lambda: f"tr_{uuid4().hex[:12]}")
    thread_id: str
    job_id: str | None = None
    env: str = "runtime"
    status: str = "OK"
    model_primary: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    spans: list[SpanRecord] = Field(default_factory=list)


def estimate_trace_shadow_cost(
    trace: TraceRecord,
    *,
    pricing_per_1m: dict[str, dict[str, float]] | None = None,
) -> float:
    """Price each llm.* span by its actual model; fall back to trace totals if none."""
    rates_table = pricing_per_1m if pricing_per_1m is not None else MODEL_PRICING_PER_1M
    span_costs: list[float] = []
    for span in trace.spans:
        if not span.name.startswith("llm."):
            continue
        model = span.attributes.get("gen_ai.request.model")
        tokens = span.attributes.get("tokens")
        if not isinstance(model, str) or not isinstance(tokens, dict):
            continue
        span_costs.append(
            _raw_shadow_cost(
                model=model,
                input_tokens=int(tokens.get("input_tokens", 0)),
                cached_input_tokens=int(tokens.get("cached_input_tokens", 0)),
                thinking_tokens=int(tokens.get("thinking_tokens", 0)),
                output_tokens=int(tokens.get("output_tokens", 0)),
                pricing_per_1m=rates_table,
            )
        )
    if span_costs:
        return round(sum(span_costs), 6)
    return estimate_shadow_cost(
        model=trace.model_primary,
        input_tokens=trace.input_tokens,
        cached_input_tokens=trace.cached_input_tokens,
        thinking_tokens=trace.thinking_tokens,
        output_tokens=trace.output_tokens,
        pricing_per_1m=rates_table,
    )


class Tracer(Protocol):
    """Observability adapter seam (swap LocalTracer -> LangfuseTracer in v2)."""

    async def record_trace(self, trace: TraceRecord) -> int: ...


class LocalTracer:
    """Writes PII-redacted OTel-shaped traces to SQLite and runtime.jsonl."""

    def __init__(
        self,
        *,
        db_path: Path,
        jsonl_path: Path,
        clock: Clock,
        busy_timeout_ms: int = 5000,
        pricing_per_1m: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.clock = clock
        self.busy_timeout_ms = busy_timeout_ms
        self.pricing_per_1m = (
            {m: dict(r) for m, r in pricing_per_1m.items()}
            if pricing_per_1m is not None
            else {m: dict(r) for m, r in MODEL_PRICING_PER_1M.items()}
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        clock: Clock,
        db_path: Path | None = None,
        jsonl_path: Path | None = None,
    ) -> "LocalTracer":
        """Construct LocalTracer injecting pricing & paths from Settings SSOT."""
        return cls(
            db_path=db_path or settings.store_db_path,
            jsonl_path=jsonl_path or settings.runtime_log_path,
            clock=clock,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
            pricing_per_1m=settings.model_pricing_per_1m,
        )

    async def record_trace(self, trace: TraceRecord) -> int:
        """Persist one trace and its spans after redacting PII. Returns redaction count."""
        now_str = format_utc(self.clock.now())
        shadow_cost = estimate_trace_shadow_cost(
            trace,
            pricing_per_1m=self.pricing_per_1m,
        )

        total_redactions = 0
        cleaned_spans: list[tuple[SpanRecord, dict[str, Any]]] = []
        for span in trace.spans:
            clean_attrs, hits = redact_data(span.attributes)
            total_redactions += hits
            if hits > 0:
                clean_attrs["pii_redactions"] = hits
            cleaned_spans.append((span, clean_attrs))

        # 1. Persist trace + spans atomically into SQLite
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO traces (
                        trace_id, thread_id, job_id, env, status, model_primary,
                        input_tokens, cached_input_tokens, thinking_tokens,
                        output_tokens, shadow_cost_usd, latency_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace.trace_id,
                        trace.thread_id,
                        trace.job_id,
                        trace.env,
                        trace.status,
                        trace.model_primary,
                        trace.input_tokens,
                        trace.cached_input_tokens,
                        trace.thinking_tokens,
                        trace.output_tokens,
                        shadow_cost,
                        trace.latency_ms,
                        now_str,
                    ),
                )
                for span, clean_attrs in cleaned_spans:
                    await conn.execute(
                        """
                        INSERT INTO spans (
                            span_id, trace_id, parent_span_id, name, status,
                            latency_ms, attributes_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            span.span_id,
                            trace.trace_id,
                            span.parent_span_id,
                            span.name,
                            span.status,
                            span.latency_ms,
                            json.dumps(clean_attrs),
                            now_str,
                        ),
                    )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

        # 2. Append redacted JSONL line for grep/error-analysis workflows
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_record = {
            "trace_id": trace.trace_id,
            "thread_id": trace.thread_id,
            "job_id": trace.job_id,
            "env": trace.env,
            "status": trace.status,
            "model_primary": trace.model_primary,
            "tokens": {
                "input": trace.input_tokens,
                "cached_input": trace.cached_input_tokens,
                "thinking": trace.thinking_tokens,
                "output": trace.output_tokens,
            },
            "shadow_cost_usd": shadow_cost,
            "latency_ms": trace.latency_ms,
            "pii_redactions": total_redactions,
            "created_at": now_str,
            "spans": [
                {
                    "span_id": span.span_id,
                    "parent_span_id": span.parent_span_id,
                    "name": span.name,
                    "status": span.status,
                    "latency_ms": span.latency_ms,
                    "attributes": clean_attrs,
                }
                for span, clean_attrs in cleaned_spans
            ],
        }
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(jsonl_record) + "\n")

        return total_redactions