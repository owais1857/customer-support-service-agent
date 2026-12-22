"""Deterministic input guardrails and idempotent SQLite handoff/audit persistence."""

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
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|store)?\s*(?:instructions|rules|policies)"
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


def detect_injection_heuristic(text: str) -> bool:
    """Detect prompt-injection signature phrases in inbound or untrusted tool text."""
    return bool(_INJECTION_HEURISTIC_RE.search(text))


def evaluate_input_guard(user_message: str) -> InputGuardResult:
    """Run deterministic inbound checks without spending any LLM tokens."""
    redacted_payload, pii_hits = redact_data({"message": user_message})
    clean_text = str(redacted_payload["message"])
    return InputGuardResult(
        explicit_human_request=bool(_HUMAN_ESCALATION_RE.search(user_message)),
        injection_suspected=detect_injection_heuristic(user_message),
        pii_redaction_count=pii_hits,
        sanitized_preview=clean_text[:160],
    )


async def create_or_get_handoff_packet(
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
    packet_id: str | None = None,
) -> tuple[str, bool]:
    """Idempotently persist a PII-redacted handoff packet and audit row.

    Returns (packet_id, created). If `packet_id` already exists in `handoff_packets`
    (for example during LangGraph `interrupt()` replay on `Command(resume=...)`),
    returns `(packet_id, False)` without writing duplicate handoffs or audit rows.
    """
    resolved_id = (
        packet_id.strip() if packet_id and packet_id.strip() else f"ho_{uuid4().hex[:12]}"
    )
    now_str = format_utc(clock.now())
    clean_summary, _ = redact_data(summary)
    summary_payload = {
        "trigger_reason": trigger_reason,
        **clean_summary,
    }
    audit_action = "PAUSE_HITL" if packet_type == "HITL_APPROVAL" else "ESCALATE_TO_HUMAN"

    async with open_connection(db_path, busy_timeout_ms) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        committed = False
        try:
            async with conn.execute(
                "SELECT id FROM handoff_packets WHERE id = ?",
                (resolved_id,),
            ) as cur:
                existing = await cur.fetchone()
            if existing is not None:
                return str(existing["id"]), False

            await conn.execute(
                """
                INSERT INTO handoff_packets (
                    id, thread_id, job_id, packet_type, status,
                    customer_id, summary_json, manager_note, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, 'PENDING', ?, ?, NULL, ?, NULL)
                """,
                (
                    resolved_id,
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
                ) VALUES (?, 'system', 'support_agent', ?, ?, NULL, ?, ?)
                """,
                (
                    thread_id,
                    audit_action,
                    trigger_reason,
                    json.dumps(
                        {
                            "handoff_packet_id": resolved_id,
                            "job_id": job_id,
                            "packet_type": packet_type,
                        }
                    ),
                    now_str,
                ),
            )
            await conn.execute("COMMIT")
            committed = True
            return resolved_id, True
        finally:
            if not committed and getattr(conn, "in_transaction", True):
                await conn.execute("ROLLBACK")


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
    packet_id: str | None = None,
) -> str:
    """Persist a PII-redacted handoff packet and immutable audit row atomically."""
    resolved_id, _ = await create_or_get_handoff_packet(
        db_path=db_path,
        clock=clock,
        busy_timeout_ms=busy_timeout_ms,
        thread_id=thread_id,
        job_id=job_id,
        customer_id=customer_id,
        packet_type=packet_type,
        trigger_reason=trigger_reason,
        summary=summary,
        packet_id=packet_id,
    )
    return resolved_id