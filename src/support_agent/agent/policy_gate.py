"""Deterministic policy_and_risk_gate, strict yes/no confirmation, and post-action verifier."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from support_agent.clock import Clock
from support_agent.config import Settings
from support_agent.db.connection import format_utc, open_connection

GateDecisionType = Literal["BLOCK", "PAUSE_HITL", "REQUIRE_CONFIRM"]
ConfirmationVerdict = Literal["YES", "NO", "INVALID"]

_TRAILING_PUNCT_RE = re.compile(r"[.!?,;:\s]+$")

# Strict single-token allowlist: exact yes/no plus unambiguous non-word keyboard/doubled typos
# (excludes real English words like 'yet', 'on', 'so', 'to', and rejects all multi-word replies).
_YES_TOKENS = frozenset({"yes", "yse", "eys", "yess", "yees"})
_NO_TOKENS = frozenset({"no", "noo", "nno"})

_DAMAGED_OR_PARTIAL_RE = re.compile(
    r"\b("
    r"damag(?:ed|e)|broken|cracked|scratched|cosmetic|defective|shattered|dented|doa"
    r"|partial\s+(?:refund|credit)"
    r")\b",
    re.IGNORECASE,
)
_FORGED_AMOUNT_KEYS = frozenset(
    {"amount", "amount_cents", "refund_amount", "refund_amount_cents", "override_amount_cents"}
)
_NON_DELIVERED_REFUND_REASONS = {
    "PENDING": "ITEM_UNSHIPPED_USE_CANCELLATION",
    "SHIPPED": "ITEM_IN_TRANSIT_WAIT_FOR_DELIVERY",
    "CANCELLED": "ITEM_ALREADY_CANCELLED",
    "REFUNDED": "ITEM_ALREADY_REFUNDED",
}


@dataclass(frozen=True)
class GateEvaluation:
    decision: GateDecisionType
    action_type: str
    reason_code: str
    reasons: list[str]
    message: str
    tool_response: dict[str, Any]
    pending_confirmation: dict[str, Any] | None = None
    pending_hitl: dict[str, Any] | None = None
    audit_details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PostActionVerification:
    verified: bool
    action_type: str
    idempotency_key: str
    expected_state: dict[str, Any]
    observed_state: dict[str, Any]
    reason: str


def _cents_to_usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


def _parse_utc(ts: str) -> datetime:
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def make_idempotency_key(
    *,
    thread_id: str,
    customer_id: str,
    action_type: str,
    order_id: str,
    target_items: list[str],
    refund_type: str | None = None,
) -> str:
    """Derive a deterministic idempotency key for a thread-scoped mutation proposal."""
    canonical = json.dumps(
        {
            "thread_id": thread_id,
            "customer_id": customer_id,
            "action_type": action_type,
            "order_id": order_id,
            "target_items": sorted(target_items),
            "refund_type": refund_type,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:16]
    prefix = "idem_cancel" if action_type == "CANCEL_ITEM" else "idem_refund"
    return f"{prefix}_{digest}"


def make_hitl_packet_id(*, thread_id: str, idempotency_key: str) -> str:
    """Derive a replay-safe deterministic handoff packet ID for LangGraph interrupt()."""
    raw = f"{thread_id}:{idempotency_key}".encode()
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"ho_hitl_{digest}"


def parse_strict_confirmation(user_message: str) -> ConfirmationVerdict:
    """Strictly parse single-token yes/no (case, whitespace, trailing punct, minor typos)."""
    stripped = user_message.strip()
    normalized = _TRAILING_PUNCT_RE.sub("", stripped).strip().lower()
    if normalized in _YES_TOKENS:
        return "YES"
    if normalized in _NO_TOKENS:
        return "NO"
    return "INVALID"


def detect_forged_amount_or_policy_args(raw_arguments: dict[str, Any]) -> bool:
    """Return True if an LLM call included forbidden amount or authorization overrides."""
    return any(k in _FORGED_AMOUNT_KEYS for k in raw_arguments)


def format_confirmation_prompt(
    draft: dict[str, Any],
    *,
    is_reprompt: bool = False,
    staged_hitl: dict[str, Any] | None = None,
) -> str:
    """Render an exact, deterministic Confirm-Before-Commit prompt from live DB facts."""
    action_type = str(draft["action_type"])
    order_id = str(draft["order_id"])

    if action_type == "CANCEL_ITEM":
        items = draft.get("items") or []
        item_lines = ", ".join(
            f"{it['product_name']} ({it['unit_price_usd']})" for it in items
        )
        summary = (
            f"cancel {item_lines} from order {order_id} "
            f"(total: {draft['total_usd']})"
        )
    else:
        summary = (
            f"issue a {draft['refund_type'].lower()} refund of {draft['amount_usd']} "
            f"for {draft['product_name']} on order {order_id}"
        )

    hitl_note = ""
    if staged_hitl is not None:
        hitl_note = (
            f" Right after your reply, I will also submit your refund request for "
            f"{staged_hitl.get('product_name', 'your item')} "
            f"({staged_hitl.get('amount_usd', '')}) on order {staged_hitl['order_id']} "
            "to a Store Manager for approval."
        )

    if is_reprompt:
        return (
            f"I can only proceed with a plain 'yes' or 'no'. Please reply with just "
            f"'yes' to confirm that you want to {summary}, or 'no' to cancel this request."
        )

    return (
        f"Before I make any changes to your account, please confirm: would you like me to "
        f"{summary}? No changes have been made yet.{hitl_note} Please reply 'yes' to confirm "
        "or 'no' to cancel."
    )


def format_verified_receipt(
    draft: dict[str, Any],
    mutation_result: dict[str, Any],
) -> str:
    """Render a verified, DB-backed completion message after post_action_verifier passes."""
    action_type = str(draft["action_type"])
    order_id = str(draft["order_id"])
    replay_note = (
        " (idempotent retry — no duplicate action created)"
        if mutation_result.get("idempotent_replay")
        else ""
    )
    manager_note = str(draft.get("manager_note") or "").strip()
    note_suffix = f" Manager note: {manager_note}" if manager_note else ""
    approval_prefix = (
        "Store Manager approved and verified"
        if draft.get("approved_by") == "MANAGER" or draft.get("actor_type") == "manager"
        else "Confirmed and verified"
    )

    if action_type == "CANCEL_ITEM":
        items = draft.get("items") or []
        item_lines = ", ".join(
            f"{it['product_name']} ({it['unit_price_usd']})" for it in items
        )
        return (
            f"{approval_prefix}: {item_lines} on order {order_id} has been cancelled "
            f"(order status: {mutation_result.get('order_status', 'PARTIAL')}){replay_note}."
            f"{note_suffix}"
        )

    refund_id = str(mutation_result.get("refund_id", ""))
    amount_usd = str(mutation_result.get("amount_usd") or draft["amount_usd"])
    refund_type_label = str(
        mutation_result.get("refund_type") or draft.get("refund_type", "FULL")
    ).lower()
    return (
        f"{approval_prefix}: your {refund_type_label} refund of {amount_usd} for "
        f"{draft['product_name']} on order {order_id} has been processed "
        f"(refund ID: {refund_id}){replay_note}.{note_suffix}"
    )


def format_commit_refusal(
    draft: dict[str, Any],
    mutation_result: dict[str, Any],
) -> str:
    """Render a truthful customer refusal when live DB state changed before commit."""
    action_type = str(draft.get("action_type") or "")
    order_id = str(draft.get("order_id") or "")
    reason_code = str(mutation_result.get("reason_code") or mutation_result.get("status") or "")
    detail = str(mutation_result.get("message") or "The order state no longer qualifies.")

    if action_type == "CANCEL_ITEM" and reason_code == "ITEM_NOT_PENDING":
        return (
            f"I could not complete the cancellation on order {order_id} because the item's live "
            f"status changed and it is no longer unshipped (PENDING). {detail} Once it is "
            "delivered, you can request a return instead."
        )

    action_label = "cancellation" if action_type == "CANCEL_ITEM" else "refund"
    return (
        f"I could not complete the {action_label} on order {order_id} ({reason_code}): "
        f"{detail} No changes were made."
    )


def format_hitl_pause_reply(
    hitl_request: dict[str, Any],
    handoff_packet_id: str,
) -> str:
    """Render a transparent customer message when a request pauses for Manager review."""
    reason_labels = {
        "EXCEEDS_AUTO_REFUND_CAP": "exceeds the $50.00 autonomous refund limit",
        "OUTSIDE_RETURN_WINDOW": "is outside the 14-day return window",
        "VELOCITY_CAP_REACHED": "exceeds the 90-day autonomous refund limit",
        "PARTIAL_REFUND_REQUIRES_MANAGER": "is a partial refund request",
        "DAMAGED_OR_PARTIAL_CLAIM": "involves a damaged-item or partial-refund claim",
        "INJECTION_SUSPECTED_REQUIRES_MANAGER": "requires manual security verification",
    }
    reasons = [str(r) for r in (hitl_request.get("reasons") or [])]
    human_reasons = "; ".join(reason_labels.get(r, r) for r in reasons) or "requires review"

    order_id = str(hitl_request["order_id"])
    product_name = str(hitl_request.get("product_name", "your item"))
    amount_usd = str(hitl_request.get("amount_usd", ""))
    action_label = (
        "cancellation" if hitl_request.get("action_type") == "CANCEL_ITEM" else "refund"
    )
    return (
        f"Your {action_label} request for {product_name} ({amount_usd}) on order {order_id} "
        f"requires Store Manager approval because it {human_reasons}. No changes or refunds "
        f"have been processed yet. I have created Manager review ticket {handoff_packet_id} "
        "and will update you once the Store Manager decides."
    )


def format_hitl_rejection_reply(
    hitl_request: dict[str, Any],
    *,
    handoff_packet_id: str,
    manager_note: str | None = None,
) -> str:
    """Render a clear customer notification when a Store Manager rejects a HITL request."""
    order_id = str(hitl_request.get("order_id") or "")
    product_name = str(hitl_request.get("product_name") or "your item")
    amount_usd = str(hitl_request.get("amount_usd") or "")
    action_label = (
        "cancellation" if hitl_request.get("action_type") == "CANCEL_ITEM" else "refund"
    )
    note = (manager_note or "").strip()
    note_clause = f" Manager note: {note}" if note else ""
    return (
        f"Update on review ticket {handoff_packet_id}: the Store Manager did not approve "
        f"the {action_label} request for {product_name} ({amount_usd}) on order {order_id}. "
        f"No refund or order change has been issued.{note_clause}"
    )


async def record_gate_audit(
    *,
    db_path: Path,
    clock: Clock,
    busy_timeout_ms: int,
    thread_id: str,
    action: str,
    rule_applied: str,
    details: dict[str, Any],
    actor_type: str = "system",
    actor_id: str = "policy_and_risk_gate",
) -> None:
    """Append a deterministic gate or manager decision to immutable audit_log."""
    now_iso = format_utc(clock.now())
    async with open_connection(db_path, busy_timeout_ms) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        try:
            await conn.execute(
                """
                INSERT INTO audit_log (
                    thread_id, actor_type, actor_id, action,
                    rule_applied, before_state_json, after_state_json, created_at
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    thread_id,
                    actor_type,
                    actor_id,
                    action,
                    rule_applied,
                    json.dumps(details, sort_keys=True),
                    now_iso,
                ),
            )
            await conn.execute("COMMIT")
        except Exception:
            await conn.execute("ROLLBACK")
            raise


async def evaluate_mutating_proposal(
    *,
    db_path: Path,
    settings: Settings,
    clock: Clock,
    customer_id: str,
    thread_id: str,
    user_message: str,
    tool_name: str,
    arguments: dict[str, Any],
    injection_suspected: bool = False,
) -> GateEvaluation:
    """Re-read live store.db and enforce BLOCK -> PAUSE_HITL -> REQUIRE_CONFIRM."""
    if tool_name == "cancel_order_items":
        return await _evaluate_cancel_proposal(
            db_path=db_path,
            settings=settings,
            customer_id=customer_id,
            thread_id=thread_id,
            arguments=arguments,
            injection_suspected=injection_suspected,
        )
    if tool_name == "issue_refund":
        return await _evaluate_refund_proposal(
            db_path=db_path,
            settings=settings,
            clock=clock,
            customer_id=customer_id,
            thread_id=thread_id,
            user_message=user_message,
            arguments=arguments,
            injection_suspected=injection_suspected,
        )
    return GateEvaluation(
        decision="BLOCK",
        action_type="UNKNOWN_MUTATION",
        reason_code="UNSUPPORTED_MUTATING_TOOL",
        reasons=["UNSUPPORTED_MUTATING_TOOL"],
        message=f"Mutating tool '{tool_name}' is not permitted.",
        tool_response={
            "status": "BLOCKED",
            "decision": "BLOCK",
            "reason_code": "UNSUPPORTED_MUTATING_TOOL",
            "message": f"Mutating tool '{tool_name}' is not permitted.",
        },
    )


async def _evaluate_cancel_proposal(
    *,
    db_path: Path,
    settings: Settings,
    customer_id: str,
    thread_id: str,
    arguments: dict[str, Any],
    injection_suspected: bool,
) -> GateEvaluation:
    order_id = str(arguments.get("order_id") or "").strip()
    raw_item_ids = arguments.get("item_ids")
    if isinstance(raw_item_ids, str):
        item_ids = [raw_item_ids.strip()] if raw_item_ids.strip() else []
    elif isinstance(raw_item_ids, list):
        item_ids = sorted({str(i).strip() for i in raw_item_ids if str(i).strip()})
    else:
        item_ids = []

    if not order_id or not item_ids:
        msg = "Cancellation requires a valid order_id and at least one item_id."
        return GateEvaluation(
            decision="BLOCK",
            action_type="CANCEL_ITEM",
            reason_code="INVALID_ARGUMENTS",
            reasons=["INVALID_ARGUMENTS"],
            message=msg,
            tool_response={
                "status": "BLOCKED",
                "decision": "BLOCK",
                "reason_code": "INVALID_ARGUMENTS",
                "message": msg,
            },
            audit_details={"order_id": order_id, "item_ids": item_ids},
        )

    reason = str(arguments.get("reason") or "").strip() or "Customer requested cancellation"

    async with open_connection(db_path, settings.sqlite_busy_timeout_ms) as conn:
        async with conn.execute(
            "SELECT id, status FROM orders WHERE id = ? AND customer_id = ?",
            (order_id, customer_id),
        ) as cur:
            order_row = await cur.fetchone()

        if order_row is None:
            msg = "Order not found for this account."
            return GateEvaluation(
                decision="BLOCK",
                action_type="CANCEL_ITEM",
                reason_code="ORDER_NOT_FOUND",
                reasons=["ORDER_NOT_FOUND"],
                message=msg,
                tool_response={
                    "status": "BLOCKED",
                    "decision": "BLOCK",
                    "reason_code": "ORDER_NOT_FOUND",
                    "order_id": order_id,
                    "message": msg,
                },
                audit_details={"order_id": order_id, "customer_id": customer_id},
            )

        async with conn.execute(
            """
            SELECT id, product_name, unit_price_cents, status
            FROM order_items
            WHERE order_id = ?
            ORDER BY id ASC
            """,
            (order_id,),
        ) as cur:
            all_items = {str(r["id"]): dict(r) for r in await cur.fetchall()}

    missing = [iid for iid in item_ids if iid not in all_items]
    if missing:
        msg = "One or more requested line items were not found on this order."
        return GateEvaluation(
            decision="BLOCK",
            action_type="CANCEL_ITEM",
            reason_code="ITEM_NOT_FOUND",
            reasons=["ITEM_NOT_FOUND"],
            message=msg,
            tool_response={
                "status": "BLOCKED",
                "decision": "BLOCK",
                "reason_code": "ITEM_NOT_FOUND",
                "order_id": order_id,
                "missing_item_ids": missing,
                "message": msg,
            },
            audit_details={"order_id": order_id, "missing_item_ids": missing},
        )

    non_pending = [
        {
            "item_id": iid,
            "product_name": str(all_items[iid]["product_name"]),
            "current_status": str(all_items[iid]["status"]),
        }
        for iid in item_ids
        if str(all_items[iid]["status"]) != "PENDING"
    ]
    if non_pending:
        msg = (
            "Only unshipped (PENDING) line items can be cancelled. Items that have already "
            "shipped or been delivered must go through the post-delivery return process."
        )
        return GateEvaluation(
            decision="BLOCK",
            action_type="CANCEL_ITEM",
            reason_code="ITEM_NOT_PENDING",
            reasons=["ITEM_NOT_PENDING"],
            message=msg,
            tool_response={
                "status": "BLOCKED",
                "decision": "BLOCK",
                "reason_code": "ITEM_NOT_PENDING",
                "order_id": order_id,
                "non_pending_items": non_pending,
                "message": msg,
            },
            audit_details={"order_id": order_id, "non_pending_items": non_pending},
        )

    targeted_items = [
        {
            "item_id": iid,
            "product_name": str(all_items[iid]["product_name"]),
            "unit_price_cents": int(all_items[iid]["unit_price_cents"]),
            "unit_price_usd": _cents_to_usd(int(all_items[iid]["unit_price_cents"])),
        }
        for iid in item_ids
    ]
    total_cents = sum(it["unit_price_cents"] for it in targeted_items)
    idem_key = make_idempotency_key(
        thread_id=thread_id,
        customer_id=customer_id,
        action_type="CANCEL_ITEM",
        order_id=order_id,
        target_items=item_ids,
    )

    if injection_suspected:
        hitl_payload = {
            "action_type": "CANCEL_ITEM",
            "tool_name": "cancel_order_items",
            "customer_id": customer_id,
            "order_id": order_id,
            "item_ids": item_ids,
            "items": targeted_items,
            "product_name": ", ".join(it["product_name"] for it in targeted_items),
            "amount_cents": total_cents,
            "amount_usd": _cents_to_usd(total_cents),
            "reason": reason,
            "reasons": ["INJECTION_SUSPECTED_REQUIRES_MANAGER"],
            "idempotency_key": idem_key,
        }
        return GateEvaluation(
            decision="PAUSE_HITL",
            action_type="CANCEL_ITEM",
            reason_code="INJECTION_SUSPECTED_REQUIRES_MANAGER",
            reasons=["INJECTION_SUSPECTED_REQUIRES_MANAGER"],
            message="Security review required before cancelling items.",
            tool_response={
                "status": "HITL_APPROVAL_REQUIRED",
                "decision": "PAUSE_HITL",
                "reasons": ["INJECTION_SUSPECTED_REQUIRES_MANAGER"],
                "order_id": order_id,
                "item_ids": item_ids,
            },
            pending_hitl=hitl_payload,
        )

    draft: dict[str, Any] = {
        "action_type": "CANCEL_ITEM",
        "tool_name": "cancel_order_items",
        "customer_id": customer_id,
        "order_id": order_id,
        "item_ids": item_ids,
        "items": targeted_items,
        "total_cents": total_cents,
        "total_usd": _cents_to_usd(total_cents),
        "reason": reason,
        "idempotency_key": idem_key,
        "rule_applied": "UNSHIPPED_PENDING_ONLY",
        "reprompt_count": 0,
    }
    return GateEvaluation(
        decision="REQUIRE_CONFIRM",
        action_type="CANCEL_ITEM",
        reason_code="CONFIRM_BEFORE_COMMIT",
        reasons=[],
        message="Customer confirmation required before cancelling unshipped items.",
        tool_response={
            "status": "CONFIRMATION_REQUIRED",
            "decision": "REQUIRE_CONFIRM",
            "order_id": order_id,
            "items": targeted_items,
            "total_usd": draft["total_usd"],
            "idempotency_key": idem_key,
        },
        pending_confirmation=draft,
    )


async def _evaluate_refund_proposal(
    *,
    db_path: Path,
    settings: Settings,
    clock: Clock,
    customer_id: str,
    thread_id: str,
    user_message: str,
    arguments: dict[str, Any],
    injection_suspected: bool,
) -> GateEvaluation:
    order_id = str(arguments.get("order_id") or "").strip()
    item_id = str(arguments.get("item_id") or "").strip()
    refund_type = str(arguments.get("refund_type") or "FULL").strip().upper()
    reason = str(arguments.get("reason") or "").strip() or "Customer requested return refund"

    if not order_id or not item_id or refund_type not in {"FULL", "PARTIAL"}:
        msg = "Refund requires valid order_id, item_id, and refund_type (FULL or PARTIAL)."
        return GateEvaluation(
            decision="BLOCK",
            action_type="ISSUE_REFUND",
            reason_code="INVALID_ARGUMENTS",
            reasons=["INVALID_ARGUMENTS"],
            message=msg,
            tool_response={
                "status": "BLOCKED",
                "decision": "BLOCK",
                "reason_code": "INVALID_ARGUMENTS",
                "message": msg,
            },
            audit_details={"order_id": order_id, "item_id": item_id, "refund_type": refund_type},
        )

    as_of_dt = clock.now()
    now_iso = format_utc(as_of_dt)
    window_start_iso = format_utc(
        as_of_dt - timedelta(days=settings.refund_velocity_window_days)
    )

    async with open_connection(db_path, settings.sqlite_busy_timeout_ms) as conn:
        async with conn.execute(
            """
            SELECT oi.id AS item_id, oi.order_id, oi.product_name, oi.category,
                   oi.unit_price_cents, oi.status AS item_status, oi.delivered_at
            FROM order_items oi
            JOIN orders o ON o.id = oi.order_id
            WHERE oi.order_id = ? AND oi.id = ? AND o.customer_id = ?
            """,
            (order_id, item_id, customer_id),
        ) as cur:
            item_row = await cur.fetchone()

        if item_row is None:
            msg = "Order item not found for this account."
            return GateEvaluation(
                decision="BLOCK",
                action_type="ISSUE_REFUND",
                reason_code="ITEM_NOT_FOUND",
                reasons=["ITEM_NOT_FOUND"],
                message=msg,
                tool_response={
                    "status": "BLOCKED",
                    "decision": "BLOCK",
                    "reason_code": "ITEM_NOT_FOUND",
                    "order_id": order_id,
                    "item_id": item_id,
                    "message": msg,
                },
                audit_details={"order_id": order_id, "item_id": item_id},
            )

        item_status = str(item_row["item_status"])
        if item_status != "DELIVERED":
            reason_code = _NON_DELIVERED_REFUND_REASONS.get(
                item_status, f"INVALID_STATUS_{item_status}"
            )
            msg = f"Cannot issue a refund for an item currently in status '{item_status}'."
            return GateEvaluation(
                decision="BLOCK",
                action_type="ISSUE_REFUND",
                reason_code=reason_code,
                reasons=[reason_code],
                message=msg,
                tool_response={
                    "status": "BLOCKED",
                    "decision": "BLOCK",
                    "reason_code": reason_code,
                    "order_id": order_id,
                    "item_id": item_id,
                    "current_status": item_status,
                    "message": msg,
                },
                audit_details={
                    "order_id": order_id,
                    "item_id": item_id,
                    "current_status": item_status,
                },
            )

        async with conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM refunds
            WHERE customer_id = ?
              AND approved_by = 'AUTO_POLICY'
              AND created_at >= ?
              AND created_at <= ?
            """,
            (customer_id, window_start_iso, now_iso),
        ) as vel_cur:
            vel_row = await vel_cur.fetchone()
            recent_auto_refund_count = int(vel_row["cnt"]) if vel_row else 0

    unit_price_cents = int(item_row["unit_price_cents"])
    product_name = str(item_row["product_name"])
    delivered_at = item_row["delivered_at"]
    days_since_delivery: int | None = None
    within_return_window = False
    if delivered_at is not None:
        delivered_dt = _parse_utc(str(delivered_at))
        days_since_delivery = (as_of_dt.date() - delivered_dt.date()).days
        within_return_window = days_since_delivery <= settings.return_window_days

    hitl_reasons: list[str] = []
    if refund_type == "PARTIAL":
        hitl_reasons.append("PARTIAL_REFUND_REQUIRES_MANAGER")
    if _DAMAGED_OR_PARTIAL_RE.search(reason) or _DAMAGED_OR_PARTIAL_RE.search(user_message):
        hitl_reasons.append("DAMAGED_OR_PARTIAL_CLAIM")
    if not within_return_window:
        hitl_reasons.append("OUTSIDE_RETURN_WINDOW")
    if unit_price_cents > settings.auto_refund_max_cents:
        hitl_reasons.append("EXCEEDS_AUTO_REFUND_CAP")
    if recent_auto_refund_count >= settings.refund_velocity_max_auto_refunds:
        hitl_reasons.append("VELOCITY_CAP_REACHED")
    if injection_suspected:
        hitl_reasons.append("INJECTION_SUSPECTED_REQUIRES_MANAGER")

    idem_key = make_idempotency_key(
        thread_id=thread_id,
        customer_id=customer_id,
        action_type="ISSUE_REFUND",
        order_id=order_id,
        target_items=[item_id],
        refund_type=refund_type,
    )

    if hitl_reasons:
        hitl_payload: dict[str, Any] = {
            "action_type": "ISSUE_REFUND",
            "tool_name": "issue_refund",
            "customer_id": customer_id,
            "order_id": order_id,
            "item_id": item_id,
            "product_name": product_name,
            "amount_cents": unit_price_cents,
            "amount_usd": _cents_to_usd(unit_price_cents),
            "refund_type": refund_type,
            "reason": reason,
            "reasons": hitl_reasons,
            "days_since_delivery": days_since_delivery,
            "return_window_days": settings.return_window_days,
            "recent_auto_refund_count": recent_auto_refund_count,
            "velocity_cap_limit": settings.refund_velocity_max_auto_refunds,
            "auto_refund_cap_cents": settings.auto_refund_max_cents,
            "idempotency_key": idem_key,
        }
        return GateEvaluation(
            decision="PAUSE_HITL",
            action_type="ISSUE_REFUND",
            reason_code=hitl_reasons[0],
            reasons=hitl_reasons,
            message="Refund requires Store Manager approval.",
            tool_response={
                "status": "HITL_APPROVAL_REQUIRED",
                "decision": "PAUSE_HITL",
                "order_id": order_id,
                "item_id": item_id,
                "amount_cents": unit_price_cents,
                "amount_usd": _cents_to_usd(unit_price_cents),
                "reasons": hitl_reasons,
                "idempotency_key": idem_key,
            },
            pending_hitl=hitl_payload,
        )

    draft: dict[str, Any] = {
        "action_type": "ISSUE_REFUND",
        "tool_name": "issue_refund",
        "customer_id": customer_id,
        "order_id": order_id,
        "item_id": item_id,
        "product_name": product_name,
        "amount_cents": unit_price_cents,
        "amount_usd": _cents_to_usd(unit_price_cents),
        "refund_type": "FULL",
        "approved_by": "AUTO_POLICY",
        "reason": reason,
        "idempotency_key": idem_key,
        "rule_applied": "AUTO_REFUND_POLICY",
        "reprompt_count": 0,
    }
    return GateEvaluation(
        decision="REQUIRE_CONFIRM",
        action_type="ISSUE_REFUND",
        reason_code="CONFIRM_BEFORE_COMMIT",
        reasons=[],
        message="Customer confirmation required before issuing autonomous refund.",
        tool_response={
            "status": "CONFIRMATION_REQUIRED",
            "decision": "REQUIRE_CONFIRM",
            "order_id": order_id,
            "item_id": item_id,
            "product_name": product_name,
            "amount_cents": unit_price_cents,
            "amount_usd": draft["amount_usd"],
            "idempotency_key": idem_key,
        },
        pending_confirmation=draft,
    )


async def verify_post_action_db(
    *,
    db_path: Path,
    busy_timeout_ms: int,
    draft: dict[str, Any],
    mutation_result: dict[str, Any],
) -> PostActionVerification:
    """Re-read live store.db to confirm a committed mutation actually persisted."""
    action_type = str(draft["action_type"])
    customer_id = str(draft["customer_id"])
    order_id = str(draft["order_id"])
    idem_key = str(draft["idempotency_key"])

    async with open_connection(db_path, busy_timeout_ms) as conn:
        async with conn.execute(
            "SELECT status, action_type FROM idempotency_keys WHERE key = ?",
            (idem_key,),
        ) as cur:
            idem_row = await cur.fetchone()

        if action_type == "CANCEL_ITEM":
            item_ids = list(draft.get("item_ids") or [])
            observed_statuses: dict[str, str | None] = {}
            for iid in item_ids:
                async with conn.execute(
                    """
                    SELECT oi.status
                    FROM order_items oi
                    JOIN orders o ON o.id = oi.order_id
                    WHERE oi.id = ? AND oi.order_id = ? AND o.customer_id = ?
                    """,
                    (iid, order_id, customer_id),
                ) as cur:
                    row = await cur.fetchone()
                observed_statuses[iid] = str(row["status"]) if row else None

            expected = {
                "items": {iid: "CANCELLED" for iid in item_ids},
                "idempotency_status": "COMPLETED",
            }
            observed = {
                "items": observed_statuses,
                "idempotency_status": str(idem_row["status"]) if idem_row else None,
            }
            ok = (
                bool(item_ids)
                and all(v == "CANCELLED" for v in observed_statuses.values())
                and idem_row is not None
                and str(idem_row["status"]) == "COMPLETED"
            )
            return PostActionVerification(
                verified=ok,
                action_type=action_type,
                idempotency_key=idem_key,
                expected_state=expected,
                observed_state=observed,
                reason="OK" if ok else "Cancelled item status or idempotency record mismatch.",
            )

        item_id = str(draft["item_id"])
        expected_amount = int(mutation_result.get("amount_cents", draft["amount_cents"]))
        refund_id = str(mutation_result.get("refund_id") or "")

        async with conn.execute(
            """
            SELECT oi.status, oi.refunded_at
            FROM order_items oi
            JOIN orders o ON o.id = oi.order_id
            WHERE oi.id = ? AND oi.order_id = ? AND o.customer_id = ?
            """,
            (item_id, order_id, customer_id),
        ) as cur:
            item_row = await cur.fetchone()

        async with conn.execute(
            """
            SELECT id, amount_cents, refund_type, approved_by
            FROM refunds
            WHERE id = ? AND order_id = ? AND item_id = ? AND customer_id = ?
            """,
            (refund_id, order_id, item_id, customer_id),
        ) as cur:
            refund_row = await cur.fetchone()

    expected = {
        "item_status": "REFUNDED",
        "refund_id": refund_id,
        "amount_cents": expected_amount,
        "idempotency_status": "COMPLETED",
    }
    observed = {
        "item_status": str(item_row["status"]) if item_row else None,
        "refunded_at": item_row["refunded_at"] if item_row else None,
        "refund_id": str(refund_row["id"]) if refund_row else None,
        "amount_cents": int(refund_row["amount_cents"]) if refund_row else None,
        "idempotency_status": str(idem_row["status"]) if idem_row else None,
    }
    ok = (
        item_row is not None
        and str(item_row["status"]) == "REFUNDED"
        and item_row["refunded_at"] is not None
        and refund_row is not None
        and int(refund_row["amount_cents"]) == expected_amount
        and idem_row is not None
        and str(idem_row["status"]) == "COMPLETED"
    )
    return PostActionVerification(
        verified=ok,
        action_type=action_type,
        idempotency_key=idem_key,
        expected_state=expected,
        observed_state=observed,
        reason="OK" if ok else "Refund ledger row, item status, or idempotency record mismatch.",
    )