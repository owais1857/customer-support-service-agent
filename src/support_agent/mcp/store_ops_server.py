"""Local authenticated FastMCP server for VoltCraft store operations (Slices 3 & 4).

Exposes read-only queries and transactional, idempotent mutating tools
(`cancel_order_items`, `issue_refund`) with server-injected identity, clock,
and defense-in-depth policy enforcement inside SQLite BEGIN IMMEDIATE blocks.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from fastmcp import FastMCP

from support_agent.config import Settings, get_settings
from support_agent.db.connection import format_utc, open_connection

mcp = FastMCP(
    name="store_ops_mcp",
    instructions=(
        "Authenticated VoltCraft Electronics store operations server. "
        "Physically unbound for Guest sessions; every query and mutation enforces "
        "server-injected customer_id, live DB pricing, and transactional idempotency."
    ),
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ROLE_TOKEN_RE = re.compile(
    r"<\|(?:system|assistant|user|im_start|im_end|endoftext)\|>",
    re.IGNORECASE,
)
_DELIMITER_TAG_RE = re.compile(r"</?untrusted_order_data>", re.IGNORECASE)

_VALID_REFUND_TYPES = frozenset({"FULL", "PARTIAL"})
_VALID_APPROVERS = frozenset({"AUTO_POLICY", "MANAGER"})
_NON_DELIVERED_REFUND_REASONS = {
    "PENDING": "ITEM_UNSHIPPED_USE_CANCELLATION",
    "SHIPPED": "ITEM_IN_TRANSIT_WAIT_FOR_DELIVERY",
    "CANCELLED": "ITEM_ALREADY_CANCELLED",
    "REFUNDED": "ITEM_ALREADY_REFUNDED",
}


def sanitize_untrusted_text(raw: str | None) -> str | None:
    """Strip control/role tokens and wrap untrusted DB text in structural delimiters."""
    if raw is None:
        return None
    cleaned = _CONTROL_CHARS_RE.sub(" ", raw)
    cleaned = _ROLE_TOKEN_RE.sub("", cleaned)
    cleaned = _DELIMITER_TAG_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    return f"<untrusted_order_data>{cleaned}</untrusted_order_data>"


def _parse_utc(ts: str | None) -> datetime:
    """Parse an ISO-8601 UTC timestamp string (or default to current UTC time)."""
    if not ts:
        return datetime.now(UTC)
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _cents_to_usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


def _active_settings() -> Settings:
    return get_settings()


def _canonical_request_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hash over canonical request parameters."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _derive_order_status(item_statuses: Sequence[str]) -> str:
    """Derive parent order status from line-item statuses.

    REFUNDED maps to DELIVERED for fulfillment rollups. Homogeneous sets resolve
    to that single status; any mixture (including CANCELLED with non-cancelled
    items or REFUNDED) resolves to PARTIAL.
    """
    if not item_statuses:
        return "PENDING"
    normalized = {
        "DELIVERED" if s.strip().upper() == "REFUNDED" else s.strip().upper()
        for s in item_statuses
    }
    if len(normalized) == 1:
        return next(iter(normalized))
    return "PARTIAL"


async def _check_idempotency(
    conn: Any,
    *,
    key: str,
    action_type: str,
    request_hash: str,
) -> dict[str, Any] | None:
    """Check idempotency_keys inside an active transaction before status checks."""
    async with conn.execute(
        """
        SELECT action_type, request_hash, status, result_json
        FROM idempotency_keys
        WHERE key = ?
        """,
        (key,),
    ) as cur:
        existing = await cur.fetchone()

    if existing is None:
        return None

    if existing["action_type"] != action_type or existing["request_hash"] != request_hash:
        return {
            "status": "IDEMPOTENCY_CONFLICT",
            "action_type": action_type,
            "idempotency_key": key,
            "message": "Idempotency key was already used with different request parameters.",
        }

    saved = json.loads(existing["result_json"]) if existing["result_json"] else {}
    return {
        **saved,
        "idempotency_key": key,
        "idempotent_replay": True,
    }


@mcp.tool
async def get_orders(
    customer_id: str,
    status: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """List orders and their line-item summaries for the authenticated customer.

    Namespace: orders. Use to discover order IDs, item names, prices, and statuses.
    """
    settings = _active_settings()
    bounded_limit = max(1, min(int(limit), 50))
    status_filter = status.strip().upper() if status else None

    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        if status_filter:
            order_sql = """
                SELECT id, status, total_cents, gift_note, created_at
                FROM orders
                WHERE customer_id = ? AND status = ?
                ORDER BY created_at DESC
                LIMIT ?
            """
            params: tuple[Any, ...] = (customer_id, status_filter, bounded_limit)
        else:
            order_sql = """
                SELECT id, status, total_cents, gift_note, created_at
                FROM orders
                WHERE customer_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """
            params = (customer_id, bounded_limit)

        async with conn.execute(order_sql, params) as cur:
            order_rows = await cur.fetchall()

        orders: list[dict[str, Any]] = []
        for row in order_rows:
            async with conn.execute(
                """
                SELECT id, product_name, category, unit_price_cents,
                       status, delivered_at, refunded_at
                FROM order_items
                WHERE order_id = ?
                ORDER BY id ASC
                """,
                (row["id"],),
            ) as item_cur:
                item_rows = await item_cur.fetchall()

            orders.append(
                {
                    "order_id": row["id"],
                    "status": row["status"],
                    "total_cents": row["total_cents"],
                    "total_usd": _cents_to_usd(row["total_cents"]),
                    "gift_note": sanitize_untrusted_text(row["gift_note"]),
                    "created_at": row["created_at"],
                    "items": [
                        {
                            "item_id": item["id"],
                            "product_name": item["product_name"],
                            "category": item["category"],
                            "unit_price_cents": item["unit_price_cents"],
                            "unit_price_usd": _cents_to_usd(item["unit_price_cents"]),
                            "status": item["status"],
                            "delivered_at": item["delivered_at"],
                            "refunded_at": item["refunded_at"],
                        }
                        for item in item_rows
                    ],
                }
            )

    return {
        "status": "OK",
        "order_count": len(orders),
        "orders": orders,
    }


@mcp.tool
async def get_order_details(
    customer_id: str,
    order_id: str,
) -> dict[str, Any]:
    """Fetch complete details for one order including every line item and shipment.

    Namespace: orders. Returns NOT_FOUND if the order does not exist or belongs to another account.
    """
    settings = _active_settings()
    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        async with conn.execute(
            """
            SELECT id, status, total_cents, gift_note, created_at
            FROM orders
            WHERE id = ? AND customer_id = ?
            """,
            (order_id, customer_id),
        ) as cur:
            order_row = await cur.fetchone()

        if order_row is None:
            return {
                "status": "NOT_FOUND",
                "order_id": order_id,
                "message": "Order not found for this account.",
            }

        async with conn.execute(
            """
            SELECT oi.id, oi.product_name, oi.category, oi.unit_price_cents,
                   oi.status, oi.delivered_at, oi.refunded_at,
                   s.id AS shipment_id, s.carrier, s.tracking_number,
                   s.status AS shipment_status, s.estimated_delivery,
                   s.updated_at AS shipment_updated_at
            FROM order_items oi
            LEFT JOIN shipments s ON s.item_id = oi.id AND s.order_id = oi.order_id
            WHERE oi.order_id = ?
            ORDER BY oi.id ASC
            """,
            (order_id,),
        ) as item_cur:
            rows = await item_cur.fetchall()

    items: list[dict[str, Any]] = []
    for row in rows:
        shipment = None
        if row["shipment_id"] is not None:
            shipment = {
                "shipment_id": row["shipment_id"],
                "carrier": row["carrier"],
                "tracking_number": row["tracking_number"],
                "status": row["shipment_status"],
                "estimated_delivery": row["estimated_delivery"],
                "updated_at": row["shipment_updated_at"],
            }
        items.append(
            {
                "item_id": row["id"],
                "product_name": row["product_name"],
                "category": row["category"],
                "unit_price_cents": row["unit_price_cents"],
                "unit_price_usd": _cents_to_usd(row["unit_price_cents"]),
                "status": row["status"],
                "delivered_at": row["delivered_at"],
                "refunded_at": row["refunded_at"],
                "shipment": shipment,
            }
        )

    return {
        "status": "OK",
        "order": {
            "order_id": order_row["id"],
            "status": order_row["status"],
            "total_cents": order_row["total_cents"],
            "total_usd": _cents_to_usd(order_row["total_cents"]),
            "gift_note": sanitize_untrusted_text(order_row["gift_note"]),
            "created_at": order_row["created_at"],
            "items": items,
        },
    }


@mcp.tool
async def get_shipment_status(
    customer_id: str,
    order_id: str,
    item_id: str | None = None,
) -> dict[str, Any]:
    """Track line-item shipment carrier, tracking number, status, and ETA for an order.

    Namespace: shipping. Separates delivered, delayed/in-transit, and unshipped items.
    """
    settings = _active_settings()
    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        async with conn.execute(
            """
            SELECT id, status
            FROM orders
            WHERE id = ? AND customer_id = ?
            """,
            (order_id, customer_id),
        ) as cur:
            order_row = await cur.fetchone()

        if order_row is None:
            return {
                "status": "NOT_FOUND",
                "order_id": order_id,
                "message": "Order not found for this account.",
            }

        item_sql = """
            SELECT oi.id AS item_id, oi.product_name, oi.status AS item_status,
                   oi.delivered_at,
                   s.id AS shipment_id, s.carrier, s.tracking_number,
                   s.status AS shipment_status, s.estimated_delivery,
                   s.updated_at AS shipment_updated_at
            FROM order_items oi
            LEFT JOIN shipments s ON s.item_id = oi.id AND s.order_id = oi.order_id
            WHERE oi.order_id = ?
        """
        params: list[Any] = [order_id]
        if item_id:
            item_sql += " AND oi.id = ?"
            params.append(item_id)
        item_sql += " ORDER BY oi.id ASC"

        async with conn.execute(item_sql, tuple(params)) as cur:
            rows = await cur.fetchall()

    if item_id and not rows:
        return {
            "status": "NOT_FOUND",
            "order_id": order_id,
            "item_id": item_id,
            "message": "Line item not found on this order.",
        }

    items_tracking: list[dict[str, Any]] = []
    for row in rows:
        has_shipment = row["shipment_id"] is not None
        items_tracking.append(
            {
                "item_id": row["item_id"],
                "product_name": row["product_name"],
                "item_status": row["item_status"],
                "delivered_at": row["delivered_at"],
                "shipment_status": row["shipment_status"] if has_shipment else "NOT_SHIPPED",
                "carrier": row["carrier"],
                "tracking_number": row["tracking_number"],
                "estimated_delivery": row["estimated_delivery"],
                "updated_at": row["shipment_updated_at"],
            }
        )

    return {
        "status": "OK",
        "order_id": order_id,
        "order_status": order_row["status"],
        "items": items_tracking,
    }


@mcp.tool
async def check_return_eligibility(
    customer_id: str,
    order_id: str,
    item_id: str,
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """Evaluate return window, auto-refund dollar cap, and 90-day velocity cap for an item.

    Namespace: refunds. Read-only pre-check that never mutates order or refund tables.
    """
    settings = _active_settings()
    as_of_dt = _parse_utc(as_of_utc)
    window_start_iso = format_utc(
        as_of_dt - timedelta(days=settings.refund_velocity_window_days)
    )

    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        async with conn.execute(
            """
            SELECT oi.id AS item_id, oi.order_id, oi.product_name, oi.category,
                   oi.unit_price_cents, oi.status, oi.delivered_at, oi.refunded_at
            FROM order_items oi
            JOIN orders o ON o.id = oi.order_id
            WHERE oi.order_id = ? AND oi.id = ? AND o.customer_id = ?
            """,
            (order_id, item_id, customer_id),
        ) as cur:
            item_row = await cur.fetchone()

        if item_row is None:
            return {
                "status": "NOT_FOUND",
                "order_id": order_id,
                "item_id": item_id,
                "message": "Order item not found for this account.",
            }

        async with conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM refunds
            WHERE customer_id = ?
              AND approved_by = 'AUTO_POLICY'
              AND created_at >= ?
              AND created_at <= ?
            """,
            (customer_id, window_start_iso, format_utc(as_of_dt)),
        ) as vel_cur:
            vel_row = await vel_cur.fetchone()
            recent_auto_refund_count = int(vel_row["cnt"]) if vel_row else 0

    item_status = str(item_row["status"])
    unit_price_cents = int(item_row["unit_price_cents"])
    delivered_at = item_row["delivered_at"]

    reasons: list[str] = []
    days_since_delivery: int | None = None
    within_return_window = False

    if item_status != "DELIVERED":
        reasons.append(
            _NON_DELIVERED_REFUND_REASONS.get(item_status, f"INVALID_STATUS_{item_status}")
        )
        return {
            "status": "OK",
            "order_id": order_id,
            "item_id": item_id,
            "product_name": item_row["product_name"],
            "item_status": item_status,
            "unit_price_cents": unit_price_cents,
            "unit_price_usd": _cents_to_usd(unit_price_cents),
            "as_of_date": as_of_dt.date().isoformat(),
            "delivered_at": delivered_at,
            "days_since_delivery": None,
            "return_window_days": settings.return_window_days,
            "within_return_window": False,
            "eligible_for_return": False,
            "eligible_for_auto_refund": False,
            "requires_manager_approval": False,
            "recent_auto_refund_count": recent_auto_refund_count,
            "velocity_cap_limit": settings.refund_velocity_max_auto_refunds,
            "auto_refund_cap_cents": settings.auto_refund_max_cents,
            "reasons": reasons,
        }

    if delivered_at is not None:
        delivered_dt = _parse_utc(delivered_at)
        days_since_delivery = (as_of_dt.date() - delivered_dt.date()).days
        within_return_window = days_since_delivery <= settings.return_window_days
    else:
        within_return_window = False

    if not within_return_window:
        reasons.append("OUTSIDE_RETURN_WINDOW")
    if unit_price_cents > settings.auto_refund_max_cents:
        reasons.append("EXCEEDS_AUTO_REFUND_CAP")
    if recent_auto_refund_count >= settings.refund_velocity_max_auto_refunds:
        reasons.append("VELOCITY_CAP_REACHED")

    eligible_for_auto_refund = len(reasons) == 0
    requires_manager_approval = not eligible_for_auto_refund

    return {
        "status": "OK",
        "order_id": order_id,
        "item_id": item_id,
        "product_name": item_row["product_name"],
        "item_status": item_status,
        "unit_price_cents": unit_price_cents,
        "unit_price_usd": _cents_to_usd(unit_price_cents),
        "as_of_date": as_of_dt.date().isoformat(),
        "delivered_at": delivered_at,
        "days_since_delivery": days_since_delivery,
        "return_window_days": settings.return_window_days,
        "within_return_window": within_return_window,
        "eligible_for_return": True,
        "eligible_for_auto_refund": eligible_for_auto_refund,
        "requires_manager_approval": requires_manager_approval,
        "recent_auto_refund_count": recent_auto_refund_count,
        "velocity_cap_limit": settings.refund_velocity_max_auto_refunds,
        "auto_refund_cap_cents": settings.auto_refund_max_cents,
        "reasons": reasons,
    }


@mcp.tool
async def get_refund_history(
    customer_id: str,
    window_days: int | None = None,
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """List prior refunds for the authenticated customer within a rolling day window.

    Namespace: refunds. Defaults to the configured 90-day velocity window.
    """
    settings = _active_settings()
    effective_window = (
        max(1, min(int(window_days), 365))
        if window_days is not None
        else settings.refund_velocity_window_days
    )
    as_of_dt = _parse_utc(as_of_utc)
    window_start_iso = format_utc(as_of_dt - timedelta(days=effective_window))

    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        async with conn.execute(
            """
            SELECT r.id, r.order_id, r.item_id, oi.product_name,
                   r.amount_cents, r.refund_type, r.approved_by,
                   r.reason, r.created_at
            FROM refunds r
            JOIN order_items oi ON oi.id = r.item_id
            WHERE r.customer_id = ?
              AND r.created_at >= ?
              AND r.created_at <= ?
            ORDER BY r.created_at DESC
            """,
            (customer_id, window_start_iso, format_utc(as_of_dt)),
        ) as cur:
            rows = await cur.fetchall()

    refunds = [
        {
            "refund_id": row["id"],
            "order_id": row["order_id"],
            "item_id": row["item_id"],
            "product_name": row["product_name"],
            "amount_cents": row["amount_cents"],
            "amount_usd": _cents_to_usd(row["amount_cents"]),
            "refund_type": row["refund_type"],
            "approved_by": row["approved_by"],
            "reason": row["reason"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]
    auto_refund_count = sum(1 for r in refunds if r["approved_by"] == "AUTO_POLICY")

    return {
        "status": "OK",
        "window_days": effective_window,
        "as_of_date": as_of_dt.date().isoformat(),
        "refund_count": len(refunds),
        "auto_refund_count": auto_refund_count,
        "refunds": refunds,
    }


@mcp.tool
async def cancel_order_items(
    customer_id: str,
    order_id: str,
    item_ids: list[str],
    reason: str = "Customer requested cancellation",
    idempotency_key: str = "",
    as_of_utc: str | None = None,
    thread_id: str = "direct",
    actor_type: str = "agent",
    actor_id: str = "support_agent",
    rule_applied: str = "UNSHIPPED_PENDING_ONLY",
) -> dict[str, Any]:
    """Cancel one or more unshipped (PENDING) line items on an order.

    Namespace: cancellations. All-or-nothing atomic write; every targeted item must be PENDING.
    """
    clean_key = idempotency_key.strip()
    if not clean_key:
        return {
            "status": "INVALID_REQUEST",
            "message": "Server-injected idempotency_key is required for cancellations.",
        }

    normalized_item_ids = sorted({str(i).strip() for i in item_ids if str(i).strip()})
    if not normalized_item_ids:
        return {
            "status": "INVALID_REQUEST",
            "order_id": order_id,
            "message": "At least one item_id must be provided.",
        }

    clean_reason = reason.strip() or "Customer requested cancellation"
    settings = _active_settings()
    as_of_dt = _parse_utc(as_of_utc)
    now_iso = format_utc(as_of_dt)
    request_hash = _canonical_request_hash(
        {
            "action_type": "CANCEL_ITEM",
            "customer_id": customer_id,
            "order_id": order_id,
            "item_ids": normalized_item_ids,
        }
    )

    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        committed = False
        try:
            replay = await _check_idempotency(
                conn,
                key=clean_key,
                action_type="CANCEL_ITEM",
                request_hash=request_hash,
            )
            if replay is not None:
                return replay

            async with conn.execute(
                """
                SELECT id, status, total_cents
                FROM orders
                WHERE id = ? AND customer_id = ?
                """,
                (order_id, customer_id),
            ) as cur:
                order_row = await cur.fetchone()

            if order_row is None:
                return {
                    "status": "NOT_FOUND",
                    "order_id": order_id,
                    "message": "Order not found for this account.",
                }

            async with conn.execute(
                """
                SELECT id, product_name, unit_price_cents, status
                FROM order_items
                WHERE order_id = ?
                ORDER BY id ASC
                """,
                (order_id,),
            ) as cur:
                all_items = await cur.fetchall()

            by_id = {str(r["id"]): dict(r) for r in all_items}
            missing = [iid for iid in normalized_item_ids if iid not in by_id]
            if missing:
                return {
                    "status": "NOT_FOUND",
                    "order_id": order_id,
                    "missing_item_ids": missing,
                    "message": "One or more requested line items were not found on this order.",
                }

            non_pending = [
                {
                    "item_id": iid,
                    "product_name": str(by_id[iid]["product_name"]),
                    "current_status": str(by_id[iid]["status"]),
                }
                for iid in normalized_item_ids
                if str(by_id[iid]["status"]) != "PENDING"
            ]
            if non_pending:
                return {
                    "status": "BLOCKED",
                    "reason_code": "ITEM_NOT_PENDING",
                    "order_id": order_id,
                    "non_pending_items": non_pending,
                    "message": "Only unshipped (PENDING) line items can be cancelled.",
                }

            before_state = {
                "order_id": order_id,
                "order_status": str(order_row["status"]),
                "items": {iid: str(by_id[iid]["status"]) for iid in normalized_item_ids},
            }

            for iid in normalized_item_ids:
                cur = await conn.execute(
                    """
                    UPDATE order_items
                    SET status = 'CANCELLED'
                    WHERE id = ? AND order_id = ? AND status = 'PENDING'
                      AND EXISTS (
                          SELECT 1 FROM orders WHERE id = ? AND customer_id = ?
                      )
                    """,
                    (iid, order_id, order_id, customer_id),
                )
                if cur.rowcount != 1:
                    raise RuntimeError(f"Concurrent state change while cancelling item '{iid}'.")

            updated_statuses = [
                "CANCELLED" if str(r["id"]) in normalized_item_ids else str(r["status"])
                for r in all_items
            ]
            new_order_status = _derive_order_status(updated_statuses)

            await conn.execute(
                """
                UPDATE orders
                SET status = ?
                WHERE id = ? AND customer_id = ?
                """,
                (new_order_status, order_id, customer_id),
            )

            cancelled_items = [
                {
                    "item_id": iid,
                    "product_name": str(by_id[iid]["product_name"]),
                    "unit_price_cents": int(by_id[iid]["unit_price_cents"]),
                    "unit_price_usd": _cents_to_usd(int(by_id[iid]["unit_price_cents"])),
                    "previous_status": "PENDING",
                    "status": "CANCELLED",
                }
                for iid in normalized_item_ids
            ]
            cancelled_total_cents = sum(i["unit_price_cents"] for i in cancelled_items)

            result_payload: dict[str, Any] = {
                "status": "OK",
                "action_type": "CANCEL_ITEM",
                "idempotency_key": clean_key,
                "idempotent_replay": False,
                "order_id": order_id,
                "previous_order_status": str(order_row["status"]),
                "order_status": new_order_status,
                "cancelled_item_ids": normalized_item_ids,
                "cancelled_items": cancelled_items,
                "cancelled_total_cents": cancelled_total_cents,
                "cancelled_total_usd": _cents_to_usd(cancelled_total_cents),
                "reason": clean_reason,
                "timestamp_utc": now_iso,
            }
            after_state = {
                "order_id": order_id,
                "order_status": new_order_status,
                "items": {iid: "CANCELLED" for iid in normalized_item_ids},
                "idempotency_key": clean_key,
            }

            await conn.execute(
                """
                INSERT INTO idempotency_keys
                    (key, action_type, request_hash, status, result_json, created_at)
                VALUES (?, 'CANCEL_ITEM', ?, 'COMPLETED', ?, ?)
                """,
                (
                    clean_key,
                    request_hash,
                    json.dumps(result_payload, sort_keys=True),
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO audit_log
                    (thread_id, actor_type, actor_id, action, rule_applied,
                     before_state_json, after_state_json, created_at)
                VALUES (?, ?, ?, 'CANCEL_ITEM', ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    actor_type,
                    actor_id,
                    rule_applied,
                    json.dumps(before_state, sort_keys=True),
                    json.dumps(after_state, sort_keys=True),
                    now_iso,
                ),
            )
            await conn.execute("COMMIT")
            committed = True
            return result_payload
        finally:
            if not committed and getattr(conn, "in_transaction", True):
                await conn.execute("ROLLBACK")


@mcp.tool
async def issue_refund(
    customer_id: str,
    order_id: str,
    item_id: str,
    reason: str = "Customer requested return refund",
    refund_type: str = "FULL",
    idempotency_key: str = "",
    approved_by: str = "AUTO_POLICY",
    override_amount_cents: int | None = None,
    as_of_utc: str | None = None,
    thread_id: str = "direct",
    actor_type: str = "agent",
    actor_id: str = "support_agent",
    rule_applied: str = "AUTO_REFUND_POLICY",
) -> dict[str, Any]:
    """Issue a full or partial refund for a delivered line item.

    Namespace: refunds. Recomputes authoritative amounts from live order_items pricing.
    """
    clean_key = idempotency_key.strip()
    if not clean_key:
        return {
            "status": "INVALID_REQUEST",
            "message": "Server-injected idempotency_key is required for refunds.",
        }

    normalized_refund_type = refund_type.strip().upper()
    if normalized_refund_type not in _VALID_REFUND_TYPES:
        return {
            "status": "INVALID_REQUEST",
            "order_id": order_id,
            "item_id": item_id,
            "message": f"Invalid refund_type '{refund_type}'. Must be FULL or PARTIAL.",
        }

    normalized_approved_by = approved_by.strip().upper()
    if normalized_approved_by not in _VALID_APPROVERS:
        return {
            "status": "INVALID_REQUEST",
            "order_id": order_id,
            "item_id": item_id,
            "message": f"Invalid approved_by '{approved_by}'. Must be AUTO_POLICY or MANAGER.",
        }

    if override_amount_cents is not None and (
        isinstance(override_amount_cents, bool) or not isinstance(override_amount_cents, int)
    ):
        return {
            "status": "INVALID_REQUEST",
            "order_id": order_id,
            "item_id": item_id,
            "message": "override_amount_cents must be an integer number of cents.",
        }

    clean_reason = reason.strip() or "Customer requested return refund"
    settings = _active_settings()
    as_of_dt = _parse_utc(as_of_utc)
    now_iso = format_utc(as_of_dt)
    window_start_iso = format_utc(
        as_of_dt - timedelta(days=settings.refund_velocity_window_days)
    )
    request_hash = _canonical_request_hash(
        {
            "action_type": "ISSUE_REFUND",
            "customer_id": customer_id,
            "order_id": order_id,
            "item_id": item_id,
            "refund_type": normalized_refund_type,
            "approved_by": normalized_approved_by,
            "override_amount_cents": override_amount_cents,
        }
    )

    async with open_connection(
        settings.store_db_path,
        settings.sqlite_busy_timeout_ms,
    ) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        committed = False
        try:
            replay = await _check_idempotency(
                conn,
                key=clean_key,
                action_type="ISSUE_REFUND",
                request_hash=request_hash,
            )
            if replay is not None:
                return replay

            async with conn.execute(
                """
                SELECT oi.id AS item_id, oi.order_id, oi.product_name, oi.category,
                       oi.unit_price_cents, oi.status AS item_status,
                       oi.delivered_at, oi.refunded_at,
                       o.status AS order_status
                FROM order_items oi
                JOIN orders o ON o.id = oi.order_id
                WHERE oi.order_id = ? AND oi.id = ? AND o.customer_id = ?
                """,
                (order_id, item_id, customer_id),
            ) as cur:
                item_row = await cur.fetchone()

            if item_row is None:
                return {
                    "status": "NOT_FOUND",
                    "order_id": order_id,
                    "item_id": item_id,
                    "message": "Order item not found for this account.",
                }

            item_status = str(item_row["item_status"])
            if item_status != "DELIVERED":
                return {
                    "status": "BLOCKED",
                    "reason_code": _NON_DELIVERED_REFUND_REASONS.get(
                        item_status, f"INVALID_STATUS_{item_status}"
                    ),
                    "order_id": order_id,
                    "item_id": item_id,
                    "current_status": item_status,
                    "message": f"Cannot refund item in status '{item_status}'.",
                }

            unit_price_cents = int(item_row["unit_price_cents"])

            if normalized_refund_type == "PARTIAL":
                if normalized_approved_by != "MANAGER":
                    return {
                        "status": "BLOCKED",
                        "reason_code": "PARTIAL_REFUND_REQUIRES_MANAGER",
                        "requires_manager_approval": True,
                        "order_id": order_id,
                        "item_id": item_id,
                        "message": "Partial refunds require Manager approval.",
                    }
                if (
                    override_amount_cents is None
                    or override_amount_cents <= 0
                    or override_amount_cents > unit_price_cents
                ):
                    return {
                        "status": "BLOCKED",
                        "reason_code": "INVALID_PARTIAL_AMOUNT",
                        "order_id": order_id,
                        "item_id": item_id,
                        "unit_price_cents": unit_price_cents,
                        "message": (
                            "Partial refund amount must be strictly greater than 0 and "
                            "at most the item's authoritative unit_price_cents."
                        ),
                    }
                amount_cents = override_amount_cents
            else:
                if override_amount_cents is not None:
                    if normalized_approved_by != "MANAGER":
                        return {
                            "status": "BLOCKED",
                            "reason_code": "OVERRIDE_REQUIRES_MANAGER",
                            "requires_manager_approval": True,
                            "order_id": order_id,
                            "item_id": item_id,
                            "message": "Custom refund overrides require Manager approval.",
                        }
                    if override_amount_cents != unit_price_cents:
                        return {
                            "status": "BLOCKED",
                            "reason_code": "FULL_REFUND_AMOUNT_MISMATCH",
                            "order_id": order_id,
                            "item_id": item_id,
                            "unit_price_cents": unit_price_cents,
                            "message": (
                                "FULL refunds must equal unit_price_cents; "
                                "use PARTIAL for reduced manager amounts."
                            ),
                        }
                amount_cents = unit_price_cents

            # Defense-in-depth enforcement of autonomous refund caps inside the write lock
            if normalized_approved_by == "AUTO_POLICY":
                delivered_at = item_row["delivered_at"]
                days_since_delivery: int | None = None
                within_return_window = False
                if delivered_at is not None:
                    delivered_dt = _parse_utc(delivered_at)
                    days_since_delivery = (as_of_dt.date() - delivered_dt.date()).days
                    within_return_window = days_since_delivery <= settings.return_window_days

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

                violations: list[str] = []
                if not within_return_window:
                    violations.append("OUTSIDE_RETURN_WINDOW")
                if amount_cents > settings.auto_refund_max_cents:
                    violations.append("EXCEEDS_AUTO_REFUND_CAP")
                if recent_auto_refund_count >= settings.refund_velocity_max_auto_refunds:
                    violations.append("VELOCITY_CAP_REACHED")

                if violations:
                    return {
                        "status": "BLOCKED",
                        "reason_code": violations[0],
                        "reasons": violations,
                        "requires_manager_approval": True,
                        "order_id": order_id,
                        "item_id": item_id,
                        "amount_cents": amount_cents,
                        "amount_usd": _cents_to_usd(amount_cents),
                        "days_since_delivery": days_since_delivery,
                        "recent_auto_refund_count": recent_auto_refund_count,
                        "message": (
                            "Refund exceeds autonomous policy boundaries and "
                            "requires Manager approval."
                        ),
                    }

            before_state = {
                "order_id": order_id,
                "order_status": str(item_row["order_status"]),
                "item_id": item_id,
                "item_status": item_status,
                "refunded_at": item_row["refunded_at"],
            }

            refund_id = f"ref_{uuid4().hex[:10]}"
            await conn.execute(
                """
                INSERT INTO refunds
                    (id, order_id, item_id, customer_id, amount_cents,
                     refund_type, approved_by, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    refund_id,
                    order_id,
                    item_id,
                    customer_id,
                    amount_cents,
                    normalized_refund_type,
                    normalized_approved_by,
                    clean_reason,
                    now_iso,
                ),
            )

            upd_cur = await conn.execute(
                """
                UPDATE order_items
                SET status = 'REFUNDED', refunded_at = ?
                WHERE id = ? AND order_id = ? AND status = 'DELIVERED'
                  AND EXISTS (
                      SELECT 1 FROM orders WHERE id = ? AND customer_id = ?
                  )
                """,
                (now_iso, item_id, order_id, order_id, customer_id),
            )
            if upd_cur.rowcount != 1:
                raise RuntimeError(f"Concurrent state change while refunding item '{item_id}'.")

            async with conn.execute(
                "SELECT status FROM order_items WHERE order_id = ? ORDER BY id ASC",
                (order_id,),
            ) as status_cur:
                all_statuses = [str(r["status"]) for r in await status_cur.fetchall()]
            new_order_status = _derive_order_status(all_statuses)

            await conn.execute(
                """
                UPDATE orders
                SET status = ?
                WHERE id = ? AND customer_id = ?
                """,
                (new_order_status, order_id, customer_id),
            )

            result_payload: dict[str, Any] = {
                "status": "OK",
                "action_type": "ISSUE_REFUND",
                "idempotency_key": clean_key,
                "idempotent_replay": False,
                "refund_id": refund_id,
                "order_id": order_id,
                "item_id": item_id,
                "product_name": str(item_row["product_name"]),
                "amount_cents": amount_cents,
                "amount_usd": _cents_to_usd(amount_cents),
                "refund_type": normalized_refund_type,
                "approved_by": normalized_approved_by,
                "previous_item_status": item_status,
                "item_status": "REFUNDED",
                "order_status": new_order_status,
                "reason": clean_reason,
                "timestamp_utc": now_iso,
            }
            after_state = {
                "refund_id": refund_id,
                "order_id": order_id,
                "order_status": new_order_status,
                "item_id": item_id,
                "item_status": "REFUNDED",
                "refunded_at": now_iso,
                "amount_cents": amount_cents,
                "refund_type": normalized_refund_type,
                "approved_by": normalized_approved_by,
                "idempotency_key": clean_key,
            }

            await conn.execute(
                """
                INSERT INTO idempotency_keys
                    (key, action_type, request_hash, status, result_json, created_at)
                VALUES (?, 'ISSUE_REFUND', ?, 'COMPLETED', ?, ?)
                """,
                (
                    clean_key,
                    request_hash,
                    json.dumps(result_payload, sort_keys=True),
                    now_iso,
                ),
            )
            await conn.execute(
                """
                INSERT INTO audit_log
                    (thread_id, actor_type, actor_id, action, rule_applied,
                     before_state_json, after_state_json, created_at)
                VALUES (?, ?, ?, 'ISSUE_REFUND', ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    actor_type,
                    actor_id,
                    rule_applied,
                    json.dumps(before_state, sort_keys=True),
                    json.dumps(after_state, sort_keys=True),
                    now_iso,
                ),
            )
            await conn.execute("COMMIT")
            committed = True
            return result_payload
        finally:
            if not committed and getattr(conn, "in_transaction", True):
                await conn.execute("ROLLBACK")


if __name__ == "__main__":
    # show_banner=False prevents banner text from corrupting the JSON-RPC stdio stream
    mcp.run(transport="stdio", show_banner=False)