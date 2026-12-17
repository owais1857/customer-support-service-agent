"""Local authenticated read-only FastMCP server for VoltCraft store operations (Slice 3).

Mutating tools (cancel_order_items, issue_refund) are intentionally deferred to Slice 4
so they sit behind policy_and_risk_gate, transactional idempotency, and HITL interrupts.
"""

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from fastmcp import FastMCP

from support_agent.config import Settings, get_settings
from support_agent.db.connection import format_utc, open_connection

mcp = FastMCP(
    name="store_ops_mcp",
    instructions=(
        "Authenticated read-only VoltCraft Electronics store operations server. "
        "Physically unbound for Guest sessions; every query enforces server-injected customer_id."
    ),
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ROLE_TOKEN_RE = re.compile(
    r"<\|(?:system|assistant|user|im_start|im_end|endoftext)\|>",
    re.IGNORECASE,
)
_DELIMITER_TAG_RE = re.compile(r"</?untrusted_order_data>", re.IGNORECASE)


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
        status_reason_map = {
            "PENDING": "ITEM_UNSHIPPED_USE_CANCELLATION",
            "SHIPPED": "ITEM_IN_TRANSIT_WAIT_FOR_DELIVERY",
            "CANCELLED": "ITEM_ALREADY_CANCELLED",
            "REFUNDED": "ITEM_ALREADY_REFUNDED",
        }
        reasons.append(status_reason_map.get(item_status, f"INVALID_STATUS_{item_status}"))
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


if __name__ == "__main__":
    # show_banner=False prevents banner text from corrupting the JSON-RPC stdio stream
    mcp.run(transport="stdio", show_banner=False)