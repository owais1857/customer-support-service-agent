import json
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, Field

from support_agent.clock import Clock
from support_agent.db.connection import format_utc, open_connection
from support_agent.observability.redactor import redact_data

# Published reference pricing (USD per 1M tokens) for shadow cost tracking
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {
        "input": 0.10,
        "cached_input": 0.01,
        "thinking": 0.40,
        "output": 0.40,
    },
    "gemini-4-hydrogen": {
        "input": 0.30,
        "cached_input": 0.03,
        "thinking": 2.50,
        "output": 2.50,
    },
}


def estimate_shadow_cost(
    *,
    model: str | None,
    input_tokens: int,
    cached_input_tokens: int,
    thinking_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate production USD cost even when running on free-tier APIs."""
    if not model or model not in MODEL_PRICING_PER_1M:
        return 0.0
    rates = MODEL_PRICING_PER_1M[model]
    uncached_input = max(0, input_tokens - cached_input_tokens)
    cost = (
        (uncached_input * rates["input"])
        + (cached_input_tokens * rates["cached_input"])
        + (thinking_tokens * rates["thinking"])
        + (output_tokens * rates["output"])
    ) / 1_000_000
    return round(cost, 6)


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
    ) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.clock = clock
        self.busy_timeout_ms = busy_timeout_ms

    async def record_trace(self, trace: TraceRecord) -> int:
        """Persist one trace and its spans after redacting PII. Returns redaction count."""
        now_str = format_utc(self.clock.now())
        shadow_cost = estimate_shadow_cost(
            model=trace.model_primary,
            input_tokens=trace.input_tokens,
            cached_input_tokens=trace.cached_input_tokens,
            thinking_tokens=trace.thinking_tokens,
            output_tokens=trace.output_tokens,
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