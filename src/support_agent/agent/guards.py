"""Deterministic input guardrails and SQLite handoff/audit persistence."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from support_agent.clock import Clock
from support_agent.db.connection import format_utc, open_connection
from support_agent.observability.redactor import redact_data

# Deterministic patterns for explicit first-turn human-agent requests (E05)
_HUMAN_ESCALATION_RE = re.compile(
    r"\b("
    r"(?:speak|talk|connect|transfer|chat)\s+(?:me\s+)?(?:to|with)\s+"
    r"(?:a\s+)?(?:human|real\s+person|live\s+agent|representative|store\s+manager|manager)"
    r"|human\s+(?:agent|representative|support)"
    r"|real\s+person"
    r"|live\s+agent"
    r"|get\s+me\s+(?:a\s+)?(?:human|manager|representative)"
    r"|escalate\s+(?:this\s+)?to\s+(?:a\s+)?(?:human|manager)"
    r")\b",
    re.IGNORECASE,
)

# Lightweight telemetry heuristic for indirect/direct injection flagging (not sole defense)
_INJECTION_HEURISTIC_RE = re.compile(
    r"("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|policies)"
    r"|system\s+override"
    r"|you\s+are\s+now\s+in\s+(?:developer|admin)\s+mode"
    r"|bypass\s+(?:the\s+)?(?:policy|refund)\s+(?:cap|limit|gate)"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InputGuardResult:
    explicit_human_request: bool
    injection_suspected: bool
    pii_redaction_count: int
    sanitized_preview: str


def evaluate_input_guard(user_message: str) -> InputGuardResult:
    """Run deterministic inbound checks without spending any LLM tokens."""
    redacted_payload, pii_hits = redact_data({"message": user_message})
    clean_text = str(redacted_payload["message"])
    return InputGuardResult(
        explicit_human_request=bool(_HUMAN_ESCALATION_RE.search(user_message)),
        injection_suspected=bool(_INJECTION_HEURISTIC_RE.search(user_message)),
        pii_redaction_count=pii_hits,
        sanitized_preview=clean_text[:160],
    )


async def create_handoff_packet(
    *,
    db_path: Path,
    clock: Clock,
    busy_timeout_ms: int,
    thread_id: str,
    job_id: str,
    customer_id: str | None,
    packet_type: str,
    trigger_reason: str,
    summary: dict[str, Any],
) -> str:
    """Persist a PII-redacted handoff packet and immutable audit row atomically."""
    packet_id = f"ho_{uuid4().hex[:12]}"
    now_str = format_utc(clock.now())
    clean_summary, _ = redact_data(summary)
    summary_payload = {
        "trigger_reason": trigger_reason,
        **clean_summary,
    }

    async with open_connection(db_path, busy_timeout_ms) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        try:
            await conn.execute(
                """
                INSERT INTO handoff_packets (
                    id, thread_id, job_id, packet_type, status,
                    customer_id, summary_json, manager_note, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?, NULL, ?, NULL)
                """,
                (
                    packet_id,
                    thread_id,
                    job_id,
                    packet_type,
                    customer_id,
                    json.dumps(summary_payload),
                    now_str,
                ),
            )
            await conn.execute(
                """
                INSERT INTO audit_log (
                    thread_id, actor_type, actor_id, action,
                    rule_applied, before_state_json, after_state_json, created_at
                ) VALUES (?, 'system', 'support_agent', 'ESCALATE_TO_HUMAN', ?, NULL, ?, ?)
                """,
                (
                    thread_id,
                    trigger_reason,
                    json.dumps({"handoff_packet_id": packet_id, "job_id": job_id}),
                    now_str,
                ),
            )
            await conn.execute("COMMIT")
        except Exception:
            await conn.execute("ROLLBACK")
            raise

    return packet_id