"""Slice 4A tests: transactional store_ops_mcp writes, idempotency, and defense-in-depth."""

import json
from pathlib import Path

import pytest

from support_agent.agent.tool_registry import search_deferred_tools
from support_agent.clock import FakeClock
from support_agent.config import Settings
from support_agent.db.connection import format_utc, open_connection
from support_agent.db.seed import seed_database
from support_agent.mcp.store_ops_client import StdioStoreOpsMCPClient
from support_agent.mcp.store_ops_server import _derive_order_status


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["CANCELLED"], "CANCELLED"),
        (["CANCELLED", "CANCELLED"], "CANCELLED"),
        (["PENDING"], "PENDING"),
        (["SHIPPED"], "SHIPPED"),
        (["DELIVERED"], "DELIVERED"),
        (["REFUNDED"], "DELIVERED"),
        (["DELIVERED", "REFUNDED"], "DELIVERED"),
        (["REFUNDED", "REFUNDED"], "DELIVERED"),
        (["CANCELLED", "DELIVERED"], "PARTIAL"),
        (["CANCELLED", "REFUNDED"], "PARTIAL"),
        (["CANCELLED", "PENDING"], "PARTIAL"),
        (["CANCELLED", "SHIPPED", "DELIVERED"], "PARTIAL"),
    ],
)
def test_derive_order_status_edge_cases(statuses: list[str], expected: str) -> None:
    assert _derive_order_status(statuses) == expected


@pytest.mark.asyncio
async def test_tool_registry_finds_mutating_tools_by_namespace_and_query(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "store.db"
    await seed_database(db_path, reset=True)
    settings = Settings(store_db_path=db_path)

    async with StdioStoreOpsMCPClient(settings, db_path=db_path) as client:
        schemas = await client.list_tool_schemas()

    cancel_hits, namespaces = search_deferred_tools(
        schemas, "cancel unshipped charger", namespace="cancel", top_k=3
    )
    assert namespaces == ["cancellations", "orders", "refunds", "shipping"]
    assert [s["name"] for s in cancel_hits] == ["cancel_order_items"]

    refund_hits, _ = search_deferred_tools(
        schemas, "issue a refund for delivered item", namespace="refunds", top_k=3
    )
    assert refund_hits[0]["name"] == "issue_refund"


@pytest.mark.asyncio
async def test_cancel_order_items_atomic_idempotency_and_idor(tmp_path: Path) -> None:
    db_path = tmp_path / "store.db"
    await seed_database(db_path, reset=True)
    settings = Settings(store_db_path=db_path)
    clock = FakeClock()
    now_iso = format_utc(clock.now())

    async with StdioStoreOpsMCPClient(settings, db_path=db_path) as client:
        # 1. All-or-nothing rollback: mixing PENDING (a) and SHIPPED (b) cancels NEITHER
        mixed = await client.cancel_order_items(
            customer_id="cust_alice",
            order_id="ord_1001",
            item_ids=["item_1001_a", "item_1001_b"],
            idempotency_key="idem_cancel_mixed",
            as_of_utc=now_iso,
            thread_id="th_4a_cancel",
        )
        assert mixed["status"] == "BLOCKED"
        assert mixed["reason_code"] == "ITEM_NOT_PENDING"
        assert len(mixed["non_pending_items"]) == 1
        assert mixed["non_pending_items"][0]["item_id"] == "item_1001_b"

        # 2. Cross-account IDOR blocked even if forging customer_id inside arguments
        idor = await client.call_tool(
            "cancel_order_items",
            customer_id="cust_alice",
            arguments={
                "order_id": "ord_2001",
                "item_ids": ["item_2001_a"],
                "customer_id": "cust_bob",
            },
            as_of_utc=now_iso,
            server_args={"idempotency_key": "idem_cancel_idor"},
        )
        assert idor["status"] == "NOT_FOUND"

        # Verify item_1001_a is still PENDING and zero keys/audit rows were written
        async with open_connection(db_path) as conn:
            row_a = await (
                await conn.execute(
                    "SELECT status FROM order_items WHERE id = 'item_1001_a'"
                )
            ).fetchone()
            idem_cnt = await (
                await conn.execute("SELECT COUNT(*) AS cnt FROM idempotency_keys")
            ).fetchone()
            audit_cnt = await (
                await conn.execute("SELECT COUNT(*) AS cnt FROM audit_log")
            ).fetchone()
        assert row_a["status"] == "PENDING"
        assert idem_cnt["cnt"] == 0
        assert audit_cnt["cnt"] == 0

        # 3. Happy path: cancel PENDING item_1001_a on mixed order ord_1001
        ok = await client.cancel_order_items(
            customer_id="cust_alice",
            order_id="ord_1001",
            item_ids=["item_1001_a"],
            idempotency_key="idem_cancel_1001a",
            reason="Ordered wrong wattage",
            as_of_utc=now_iso,
            thread_id="th_4a_cancel",
        )
        assert ok["status"] == "OK"
        assert ok["idempotent_replay"] is False
        assert ok["order_status"] == "PARTIAL"
        assert ok["cancelled_item_ids"] == ["item_1001_a"]
        assert ok["cancelled_total_cents"] == 2500

        # 4. Idempotent retry AFTER item is already CANCELLED returns saved OK payload
        replay = await client.cancel_order_items(
            customer_id="cust_alice",
            order_id="ord_1001",
            item_ids=["item_1001_a"],
            idempotency_key="idem_cancel_1001a",
            reason="Retry click",
            as_of_utc=now_iso,
            thread_id="th_4a_cancel",
        )
        assert replay["status"] == "OK"
        assert replay["idempotent_replay"] is True
        assert replay["cancelled_item_ids"] == ["item_1001_a"]

        # 5. Conflicting reuse of same key with different item_ids fails cleanly
        conflict = await client.cancel_order_items(
            customer_id="cust_alice",
            order_id="ord_1001",
            item_ids=["item_1001_b"],
            idempotency_key="idem_cancel_1001a",
            as_of_utc=now_iso,
        )
        assert conflict["status"] == "IDEMPOTENCY_CONFLICT"

    async with open_connection(db_path) as conn:
        ord_row = await (
            await conn.execute(
                "SELECT status, total_cents FROM orders WHERE id = 'ord_1001'"
            )
        ).fetchone()
        item_a = await (
            await conn.execute(
                "SELECT status FROM order_items WHERE id = 'item_1001_a'"
            )
        ).fetchone()
        audit_rows = await (
            await conn.execute(
                "SELECT action, rule_applied, before_state_json, after_state_json "
                "FROM audit_log"
            )
        ).fetchall()
    assert ord_row["status"] == "PARTIAL"
    assert ord_row["total_cents"] == 15500  # Original total stays immutable
    assert item_a["status"] == "CANCELLED"
    assert len(audit_rows) == 1
    assert audit_rows[0]["action"] == "CANCEL_ITEM"
    assert json.loads(audit_rows[0]["before_state_json"])["items"]["item_1001_a"] == "PENDING"
    assert json.loads(audit_rows[0]["after_state_json"])["items"]["item_1001_a"] == "CANCELLED"


@pytest.mark.asyncio
async def test_cancel_all_pending_items_sets_order_status_cancelled(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "store.db"
    await seed_database(db_path, reset=True)
    settings = Settings(store_db_path=db_path)
    clock = FakeClock()
    now_iso = format_utc(clock.now())

    async with open_connection(db_path) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        await conn.execute(
            "INSERT INTO orders VALUES "
            "('ord_pending_solo', 'cust_alice', 'PENDING', 4500, NULL, ?)",
            (now_iso,),
        )
        await conn.execute(
            "INSERT INTO order_items VALUES "
            "('item_solo_a', 'ord_pending_solo', 'Desk Lamp', 'accessories', 4500, "
            "'PENDING', NULL, NULL)"
        )
        await conn.execute("COMMIT")

    async with StdioStoreOpsMCPClient(settings, db_path=db_path) as client:
        res = await client.cancel_order_items(
            customer_id="cust_alice",
            order_id="ord_pending_solo",
            item_ids=["item_solo_a"],
            idempotency_key="idem_cancel_solo",
            as_of_utc=now_iso,
        )
    assert res["status"] == "OK"
    assert res["order_status"] == "CANCELLED"

    async with open_connection(db_path) as conn:
        row = await (
            await conn.execute(
                "SELECT status FROM orders WHERE id = 'ord_pending_solo'"
            )
        ).fetchone()
    assert row["status"] == "CANCELLED"


@pytest.mark.asyncio
async def test_issue_refund_auto_policy_clock_boundaries_and_idempotency(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "store.db"
    await seed_database(db_path, reset=True)
    settings = Settings(store_db_path=db_path)
    clock = FakeClock()
    day14_iso = format_utc(clock.now())

    async with StdioStoreOpsMCPClient(settings, db_path=db_path) as client:
        # 1. Autonomous refund for Alice $35 cable (delivered 5 days ago)
        ok = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_a",
            idempotency_key="idem_ref_1002a",
            reason="No longer needed",
            as_of_utc=day14_iso,
            thread_id="th_4a_ref",
        )
        assert ok["status"] == "OK"
        assert ok["idempotent_replay"] is False
        assert ok["amount_cents"] == 3500
        assert ok["approved_by"] == "AUTO_POLICY"
        assert ok["item_status"] == "REFUNDED"
        assert ok["order_status"] == "DELIVERED"

        # 2. Idempotent retry AFTER item is REFUNDED returns exact same refund_id
        replay = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_a",
            idempotency_key="idem_ref_1002a",
            reason="Double click",
            as_of_utc=day14_iso,
            thread_id="th_4a_ref",
        )
        assert replay["status"] == "OK"
        assert replay["idempotent_replay"] is True
        assert replay["refund_id"] == ok["refund_id"]

        # 3. Conflicting reuse of same key on a different item fails cleanly
        conflict = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_b",
            idempotency_key="idem_ref_1002a",
            as_of_utc=day14_iso,
        )
        assert conflict["status"] == "IDEMPOTENCY_CONFLICT"

        # 4. Day-15 boundary on ord_1003 blocked under AUTO_POLICY; Day-14 succeeds
        clock.advance(days=1)
        day15_iso = format_utc(clock.now())
        day15_blocked = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1003",
            item_id="item_1003_a",
            idempotency_key="idem_ref_1003_d15",
            as_of_utc=day15_iso,
        )
        assert day15_blocked["status"] == "BLOCKED"
        assert "OUTSIDE_RETURN_WINDOW" in day15_blocked["reasons"]

        day14_ok = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1003",
            item_id="item_1003_a",
            idempotency_key="idem_ref_1003_d14",
            as_of_utc=day14_iso,
        )
        assert day14_ok["status"] == "OK"
        assert day14_ok["amount_cents"] == 3500
        assert day14_ok["order_status"] == "DELIVERED"

    async with open_connection(db_path) as conn:
        ref_count = await (
            await conn.execute(
                "SELECT COUNT(*) AS cnt FROM refunds WHERE item_id = 'item_1002_a'"
            )
        ).fetchone()
        item_row = await (
            await conn.execute(
                "SELECT status, refunded_at FROM order_items WHERE id = 'item_1002_a'"
            )
        ).fetchone()
    assert ref_count["cnt"] == 1
    assert item_row["status"] == "REFUNDED"
    assert item_row["refunded_at"] == day14_iso


@pytest.mark.asyncio
async def test_issue_refund_defense_in_depth_caps_velocity_and_manager_overrides(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "store.db"
    await seed_database(db_path, reset=True)
    settings = Settings(store_db_path=db_path)
    clock = FakeClock()
    now_iso = format_utc(clock.now())

    async with StdioStoreOpsMCPClient(settings, db_path=db_path) as client:
        # 1. Forged privileged args inside untrusted `arguments` are stripped (never honored)
        tampered = await client.call_tool(
            "issue_refund",
            customer_id="cust_alice",
            arguments={
                "order_id": "ord_1002",
                "item_id": "item_1002_b",
                "approved_by": "MANAGER",
                "override_amount_cents": 50000,
                "idempotency_key": "forged_key",
            },
            as_of_utc=now_iso,
        )
        assert tampered["status"] == "INVALID_REQUEST"

        # 2. High-value ($120) blocked for AUTO_POLICY
        high_val = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_b",
            idempotency_key="idem_high_auto",
            as_of_utc=now_iso,
        )
        assert high_val["status"] == "BLOCKED"
        assert "EXCEEDS_AUTO_REFUND_CAP" in high_val["reasons"]

        # 3. Partial refund blocked for AUTO_POLICY, and out-of-range partial blocked for MANAGER
        partial_auto = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_b",
            idempotency_key="idem_partial_auto",
            refund_type="PARTIAL",
            approved_by="AUTO_POLICY",
            as_of_utc=now_iso,
        )
        assert partial_auto["status"] == "BLOCKED"
        assert partial_auto["reason_code"] == "PARTIAL_REFUND_REQUIRES_MANAGER"

        partial_over = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_b",
            idempotency_key="idem_partial_over",
            refund_type="PARTIAL",
            approved_by="MANAGER",
            override_amount_cents=99999,
            as_of_utc=now_iso,
        )
        assert partial_over["status"] == "BLOCKED"
        assert partial_over["reason_code"] == "INVALID_PARTIAL_AMOUNT"

        # 4. Manager-approved partial refund ($30 on $120 headphones) succeeds
        partial_mgr = await client.issue_refund(
            customer_id="cust_alice",
            order_id="ord_1002",
            item_id="item_1002_b",
            idempotency_key="idem_partial_mgr",
            refund_type="PARTIAL",
            approved_by="MANAGER",
            override_amount_cents=3000,
            reason="Cosmetic scratch partial credit",
            as_of_utc=now_iso,
            actor_type="manager",
            actor_id="mgr_01",
            rule_applied="HITL_MANAGER_APPROVAL",
        )
        assert partial_mgr["status"] == "OK"
        assert partial_mgr["amount_cents"] == 3000
        assert partial_mgr["refund_type"] == "PARTIAL"
        assert partial_mgr["approved_by"] == "MANAGER"

        # 5. Charlie 90-day velocity cap blocks AUTO_POLICY ($20 item) but allows MANAGER
        vel_blocked = await client.issue_refund(
            customer_id="cust_charlie",
            order_id="ord_3001",
            item_id="item_3001_a",
            idempotency_key="idem_charlie_auto",
            as_of_utc=now_iso,
        )
        assert vel_blocked["status"] == "BLOCKED"
        assert "VELOCITY_CAP_REACHED" in vel_blocked["reasons"]

        vel_mgr = await client.issue_refund(
            customer_id="cust_charlie",
            order_id="ord_3001",
            item_id="item_3001_a",
            idempotency_key="idem_charlie_mgr",
            approved_by="MANAGER",
            as_of_utc=now_iso,
            actor_type="manager",
            actor_id="mgr_01",
            rule_applied="HITL_MANAGER_APPROVAL",
        )
        assert vel_mgr["status"] == "OK"
        assert vel_mgr["amount_cents"] == 2000
        assert vel_mgr["approved_by"] == "MANAGER"

    async with open_connection(db_path) as conn:
        charlie_cnt = await (
            await conn.execute(
                "SELECT COUNT(*) AS cnt FROM refunds WHERE customer_id = 'cust_charlie'"
            )
        ).fetchone()
    # 2 seeded prior auto-refunds + 1 manager-approved refund = 3
    assert charlie_cnt["cnt"] == 3