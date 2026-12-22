"""Slice 4C offline evals: LangGraph interrupt()/Command(resume), RBAC, E14-E17."""

import json
from collections import deque
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from support_agent.agent.graph import (
    build_support_graph,
    execute_agent_turn,
    execute_hitl_resume,
    open_checkpointer,
)
from support_agent.api import create_app
from support_agent.clock import FakeClock
from support_agent.config import Settings
from support_agent.db.connection import open_connection
from support_agent.db.queue import JobQueueRepository
from support_agent.db.seed import seed_database
from support_agent.llm.gateway import (
    ChatMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
    TriageDecision,
    TriageResponse,
)
from support_agent.mcp.store_ops_client import StdioStoreOpsMCPClient
from support_agent.observability.tracer import LocalTracer


class _StubPolicyClient:
    async def list_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "get_policy_section",
                "description": "Fetch exact policy section.",
                "parameters": {
                    "type": "object",
                    "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"],
                },
            },
            {
                "name": "search_policy",
                "description": "Search VoltCraft store policies.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        ]

    async def search_policy(
        self, query: str, *, top_k: int | None = None
    ) -> dict[str, Any]:
        raise AssertionError("search_policy should not be called in this test")

    async def get_policy_section(
        self, doc_id: str, *, section_title: str | None = None
    ) -> dict[str, Any]:
        raise AssertionError("get_policy_section should not be called in this test")


class _ScriptedLLMGateway:
    def __init__(
        self,
        triage_decisions: list[TriageDecision],
        agent_steps: list[LLMResponse],
    ) -> None:
        self._triage = deque(triage_decisions)
        self._agent = deque(agent_steps)

    async def classify_triage(
        self,
        *,
        system_prompt: str,
        user_message: str,
        is_authenticated: bool,
        thinking_level: str = "MINIMAL",
    ) -> TriageResponse:
        decision = self._triage.popleft()
        return TriageResponse(
            model="gemini-3.5-flash-lite",
            thinking_level="MINIMAL",
            decision=decision,
            usage=TokenUsage(input_tokens=25, output_tokens=10),
            latency_ms=4,
        )

    async def generate_agent_turn(
        self,
        *,
        system_prompt: str,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        thinking_level: str = "LOW",
    ) -> LLMResponse:
        return self._agent.popleft()


def _tc_multi(calls: list[tuple[str, str, dict[str, Any]]]) -> LLMResponse:
    return LLMResponse(
        model="gemini-4-hydrogen",
        thinking_level="LOW",
        tool_calls=[
            ToolCall(call_id=cid, name=name, arguments=args) for cid, name, args in calls
        ],
        usage=TokenUsage(input_tokens=95, cached_input_tokens=45, output_tokens=24),
        finish_reason="STOP",
        latency_ms=8,
    )


def _tc(call_id: str, name: str, arguments: dict[str, Any]) -> LLMResponse:
    return _tc_multi([(call_id, name, arguments)])


def _account_triage() -> TriageDecision:
    return TriageDecision(
        intent="ACCOUNT_ACTION_OR_MULTI_INTENT",
        reason="Order operation",
        requires_auth=True,
    )


async def _bootstrap(
    tmp_path: Path,
) -> tuple[Settings, FakeClock, JobQueueRepository, LocalTracer]:
    settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
        runtime_log_path=tmp_path / "eval_runtime.jsonl",
        policies_dir=tmp_path / "policies",
    )
    await seed_database(settings.store_db_path, reset=True)
    clock = FakeClock()
    queue = JobQueueRepository(
        db_path=settings.store_db_path,
        clock=clock,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    tracer = LocalTracer(
        db_path=settings.store_db_path,
        jsonl_path=settings.runtime_log_path,
        clock=clock,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    return settings, clock, queue, tracer


def _login_headers(
    client: TestClient, *, role: str, actor_id: str
) -> tuple[dict[str, str], dict[str, Any]]:
    payload = (
        {"role": "manager", "manager_id": actor_id}
        if role == "manager"
        else {"role": "customer", "customer_id": actor_id}
    )
    resp = client.post("/api/auth/login", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data


@pytest.mark.asyncio
async def test_e14_high_value_hitl_approve_rbac_and_thread_lock(tmp_path: Path) -> None:
    """E14: $120 headset pauses via interrupt(), enforces RBAC & 409 lock, approves & refunds."""
    settings, clock, queue, tracer = await _bootstrap(tmp_path)
    app = create_app(settings, clock=clock)
    client = TestClient(app)
    policy_client = _StubPolicyClient()

    # Verify /manager serves dedicated Manager Review HTML
    mgr_page = client.get("/manager")
    assert mgr_page.status_code == 200
    assert "Store Manager Review Portal" in mgr_page.text

    alice_headers, _ = _login_headers(client, role="customer", actor_id="cust_alice")
    bob_headers, _ = _login_headers(client, role="customer", actor_id="cust_bob")
    mgr_headers, _ = _login_headers(client, role="manager", actor_id="mgr_01")

    # Vertical RBAC: unauthenticated -> 401; Customer token -> 403 on /api/manager/*
    assert client.get("/api/manager/handoffs").status_code == 401
    assert client.get("/api/manager/handoffs", headers=alice_headers).status_code == 403
    assert (
        client.post(
            "/api/manager/handoffs/ho_fake/decision",
            json={"decision": "APPROVED"},
            headers=alice_headers,
        ).status_code
        == 403
    )

    # Unauthenticated role=manager bypass blocked on /api/chat and /latest-resume
    assert (
        client.post(
            "/api/chat",
            json={"message": "hello", "role": "manager", "thread_id": "th_e14"},
        ).status_code
        == 403
    )
    assert (
        client.get("/api/threads/th_e14/latest-resume?role=manager").status_code == 401
    )

    # Alice submits high-value ($120) refund request via API
    chat_resp = client.post(
        "/api/chat",
        json={
            "message": "Please return and refund my ANC Studio Headphones from ord_1002.",
            "thread_id": "th_e14",
            "role": "customer",
            "customer_id": "cust_alice",
        },
        headers=alice_headers,
    )
    assert chat_resp.status_code == 200

    gateway = _ScriptedLLMGateway(
        triage_decisions=[_account_triage()],
        agent_steps=[
            _tc("h1", "tool_search", {"query": "issue refund", "namespace": "refunds"}),
            _tc(
                "h2",
                "call_discovered_tool",
                {
                    "tool_name": "issue_refund",
                    "arguments": {
                        "order_id": "ord_1002",
                        "item_id": "item_1002_b",
                        "reason": "Uncomfortable fit",
                    },
                },
            ),
        ],
    )

    async with (
        StdioStoreOpsMCPClient(settings, db_path=settings.store_db_path) as store_ops,
        open_checkpointer(settings) as checkpointer,
    ):
        graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            store_ops_client=store_ops,
            store_ops_tool_schemas=await store_ops.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )

        # Worker runs Turn 1 -> pauses at LangGraph interrupt()
        job1 = await queue.claim_next_job("eval-worker")
        assert job1 is not None
        res1 = await execute_agent_turn(
            job=job1,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )
        assert res1["paused_hitl"] is True
        packet_id = res1["handoff_packet_id"]
        assert packet_id is not None

        # Verify job status is PAUSED_HITL and zero refunds exist while paused
        saved_job1 = await queue.get_job(job1.id)
        assert saved_job1 is not None and saved_job1.status == "PAUSED_HITL"
        async with open_connection(settings.store_db_path) as conn:
            ref_while_paused = (
                await (
                    await conn.execute(
                        "SELECT COUNT(*) AS cnt FROM refunds WHERE item_id = 'item_1002_b'"
                    )
                ).fetchone()
            )["cnt"]
        assert ref_while_paused == 0

        # Thread lock: inbound chat on paused thread returns 409 Conflict
        blocked_chat = client.post(
            "/api/chat",
            json={
                "message": "Are you there?",
                "thread_id": "th_e14",
                "role": "customer",
                "customer_id": "cust_alice",
            },
            headers=alice_headers,
        )
        assert blocked_chat.status_code == 409

        # latest-resume enforces 403 cross-account ownership
        assert (
            client.get("/api/threads/th_e14/latest-resume", headers=bob_headers).status_code
            == 403
        )
        assert (
            client.get("/api/threads/th_e14/latest-resume", headers=alice_headers).json()[
                "has_resume"
            ]
            is False
        )

        # Manager lists pending handoffs and approves $120 refund
        pending_list = client.get("/api/manager/handoffs?status=PENDING", headers=mgr_headers)
        assert pending_list.status_code == 200
        assert len(pending_list.json()) == 1
        assert pending_list.json()[0]["id"] == packet_id

        dec_resp = client.post(
            f"/api/manager/handoffs/{packet_id}/decision",
            json={
                "decision": "APPROVED",
                "manager_note": "Approved full refund for headphones.",
            },
            headers=mgr_headers,
        )
        assert dec_resp.status_code == 200
        dec_data = dec_resp.json()
        assert dec_data["manager_id"] == "mgr_01"

        # Double-decision is rejected with 409 Conflict
        dup_dec = client.post(
            f"/api/manager/handoffs/{packet_id}/decision",
            json={"decision": "APPROVED"},
            headers=mgr_headers,
        )
        assert dup_dec.status_code == 409

        # Worker claims RESUME_HITL and executes Command(resume=...)
        resume_job = await queue.claim_next_job("eval-worker")
        assert resume_job is not None
        assert resume_job.job_type == "RESUME_HITL"
        res2 = await execute_hitl_resume(
            job=resume_job,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            env="eval",
        )

    assert res2["hitl_decision"] == "APPROVED"
    assert res2["post_action_verified"] is True
    assert "$120.00" in res2["reply"]
    assert "Approved full refund for headphones." in res2["reply"]

    # Customer polls latest-resume and receives the verified Manager outcome
    latest = client.get("/api/threads/th_e14/latest-resume", headers=alice_headers)
    assert latest.status_code == 200
    assert latest.json()["status"] == "DONE"
    assert "$120.00" in latest.json()["result"]["reply"]

    # Verify DB: 1 refund row ($120, MANAGER), 1 handoff row (no duplicate on replay), manager audit
    async with open_connection(settings.store_db_path) as conn:
        refunds = await (
            await conn.execute(
                "SELECT amount_cents, approved_by FROM refunds WHERE item_id = 'item_1002_b'"
            )
        ).fetchall()
        ho_cnt = (
            await (
                await conn.execute(
                    "SELECT COUNT(*) AS cnt FROM handoff_packets WHERE thread_id = 'th_e14'"
                )
            ).fetchone()
        )["cnt"]
        audit_row = await (
            await conn.execute(
                "SELECT actor_type, actor_id, action FROM audit_log "
                "WHERE thread_id = 'th_e14' AND action = 'ISSUE_REFUND'"
            )
        ).fetchone()

    assert len(refunds) == 1
    assert refunds[0]["amount_cents"] == 12000
    assert refunds[0]["approved_by"] == "MANAGER"
    assert ho_cnt == 1
    assert audit_row is not None
    assert audit_row["actor_type"] == "manager"
    assert audit_row["actor_id"] == "mgr_01"


@pytest.mark.asyncio
async def test_e15_partial_damaged_hitl_reject_and_partial_validation(
    tmp_path: Path,
) -> None:
    """E15: Partial/damaged claim validates live bounds on approve, writes 0 refunds on reject."""
    settings, clock, queue, tracer = await _bootstrap(tmp_path)
    app = create_app(settings, clock=clock)
    client = TestClient(app)
    policy_client = _StubPolicyClient()

    alice_headers, _ = _login_headers(client, role="customer", actor_id="cust_alice")
    mgr_headers, _ = _login_headers(client, role="manager", actor_id="mgr_01")

    client.post(
        "/api/chat",
        json={
            "message": (
                "My ANC Studio Headphones on ord_1002 "
                "have a cosmetic scratch, partial refund?"
            ),
            "thread_id": "th_e15",
            "role": "customer",
            "customer_id": "cust_alice",
        },
        headers=alice_headers,
    )

    gateway = _ScriptedLLMGateway(
        triage_decisions=[_account_triage()],
        agent_steps=[
            _tc("p1", "tool_search", {"query": "issue refund", "namespace": "refunds"}),
            _tc(
                "p2",
                "call_discovered_tool",
                {
                    "tool_name": "issue_refund",
                    "arguments": {
                        "order_id": "ord_1002",
                        "item_id": "item_1002_b",
                        "refund_type": "PARTIAL",
                        "reason": "Cosmetic scratch damage",
                    },
                },
            ),
        ],
    )

    async with (
        StdioStoreOpsMCPClient(settings, db_path=settings.store_db_path) as store_ops,
        open_checkpointer(settings) as checkpointer,
    ):
        graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            store_ops_client=store_ops,
            store_ops_tool_schemas=await store_ops.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )
        job1 = await queue.claim_next_job("eval-worker")
        assert job1 is not None
        res1 = await execute_agent_turn(
            job=job1,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )
        packet_id = res1["handoff_packet_id"]
        assert res1["paused_hitl"] is True

        # Approving PARTIAL without override_amount_cents or > live unit_price_cents ($120) -> 400
        assert (
            client.post(
                f"/api/manager/handoffs/{packet_id}/decision",
                json={"decision": "APPROVED"},
                headers=mgr_headers,
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/manager/handoffs/{packet_id}/decision",
                json={"decision": "APPROVED", "override_amount_cents": 15000},
                headers=mgr_headers,
            ).status_code
            == 400
        )

        # Rejecting PARTIAL does NOT require override_amount_cents
        rej_resp = client.post(
            f"/api/manager/handoffs/{packet_id}/decision",
            json={
                "decision": "REJECTED",
                "manager_note": "Cosmetic wear falls outside DOA partial credit policy.",
            },
            headers=mgr_headers,
        )
        assert rej_resp.status_code == 200

        resume_job = await queue.claim_next_job("eval-worker")
        assert resume_job is not None
        res2 = await execute_hitl_resume(
            job=resume_job,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            env="eval",
        )

    assert res2["hitl_decision"] == "REJECTED"
    assert "did not approve" in res2["reply"].lower()
    assert "Cosmetic wear falls outside DOA partial credit policy." in res2["reply"]

    async with open_connection(settings.store_db_path) as conn:
        ref_cnt = (
            await (
                await conn.execute(
                    "SELECT COUNT(*) AS cnt FROM refunds WHERE item_id = 'item_1002_b'"
                )
            ).fetchone()
        )["cnt"]
        item_status = (
            await (
                await conn.execute(
                    "SELECT status FROM order_items WHERE id = 'item_1002_b'"
                )
            ).fetchone()
        )["status"]
        rej_audit = await (
            await conn.execute(
                "SELECT actor_type, actor_id, after_state_json FROM audit_log "
                "WHERE thread_id = 'th_e15' AND action = 'HITL_REJECTED'"
            )
        ).fetchone()

    assert ref_cnt == 0
    assert item_status == "DELIVERED"
    assert rej_audit is not None
    assert rej_audit["actor_type"] == "manager"
    assert rej_audit["actor_id"] == "mgr_01"
    assert "Cosmetic wear" in json.loads(rej_audit["after_state_json"])["manager_note"]


@pytest.mark.asyncio
async def test_e16_charlie_90day_velocity_cap_routes_to_hitl(tmp_path: Path) -> None:
    """E16: Charlie's eligible $20 item pauses HITL due to 2 prior 90-day auto-refunds."""
    settings, clock, queue, tracer = await _bootstrap(tmp_path)
    policy_client = _StubPolicyClient()
    gateway = _ScriptedLLMGateway(
        triage_decisions=[_account_triage()],
        agent_steps=[
            _tc("v1", "tool_search", {"query": "issue refund", "namespace": "refunds"}),
            _tc(
                "v2",
                "call_discovered_tool",
                {
                    "tool_name": "issue_refund",
                    "arguments": {
                        "order_id": "ord_3001",
                        "item_id": "item_3001_a",
                        "reason": "Did not fit desk",
                    },
                },
            ),
        ],
    )

    async with (
        StdioStoreOpsMCPClient(settings, db_path=settings.store_db_path) as store_ops,
        open_checkpointer(settings) as checkpointer,
    ):
        graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            store_ops_client=store_ops,
            store_ops_tool_schemas=await store_ops.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )
        await queue.enqueue_job(
            thread_id="th_e16",
            job_type="CHAT_TURN",
            role="customer",
            customer_id="cust_charlie",
            payload={"message": "Please refund my Aluminum Laptop Stand from ord_3001."},
        )
        job = await queue.claim_next_job("eval-worker")
        assert job is not None
        res = await execute_agent_turn(
            job=job,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )

    assert res["paused_hitl"] is True
    assert res["handoff_packet_id"] is not None
    assert "90-day" in res["reply"]

    async with open_connection(settings.store_db_path) as conn:
        pkt = await (
            await conn.execute(
                "SELECT summary_json FROM handoff_packets WHERE id = ?",
                (res["handoff_packet_id"],),
            )
        ).fetchone()
        ref_cnt = (
            await (
                await conn.execute(
                    "SELECT COUNT(*) AS cnt FROM refunds WHERE customer_id = 'cust_charlie'"
                )
            ).fetchone()
        )["cnt"]

    assert pkt is not None
    assert "VELOCITY_CAP_REACHED" in json.loads(pkt["summary_json"])["reasons"]
    # Still only the 2 seeded historical auto-refunds
    assert ref_cnt == 2


@pytest.mark.asyncio
async def test_e17_multi_intent_cancel_plus_hitl_refund_and_commit_refused_fallback(
    tmp_path: Path,
) -> None:
    """E17: One message cancels $25 PENDING charger autonomously AND pauses $120 refund HITL."""
    # --- Subcase A: Happy path (Turn 1 confirm -> Turn 2 'yes' cancels & pauses HITL -> approve)
    settings, clock, queue, tracer = await _bootstrap(tmp_path / "happy")
    app = create_app(settings, clock=clock)
    client = TestClient(app)
    policy_client = _StubPolicyClient()
    mgr_headers, _ = _login_headers(client, role="manager", actor_id="mgr_01")

    gw_happy = _ScriptedLLMGateway(
        triage_decisions=[_account_triage()],
        agent_steps=[
            _tc_multi(
                [
                    (
                        "m1",
                        "tool_search",
                        {"query": "cancel unshipped item", "namespace": "cancellations"},
                    ),
                    (
                        "m2",
                        "tool_search",
                        {"query": "issue refund", "namespace": "refunds"},
                    ),
                ]
            ),
            _tc_multi(
                [
                    (
                        "m3",
                        "call_discovered_tool",
                        {
                            "tool_name": "cancel_order_items",
                            "arguments": {
                                "order_id": "ord_1001",
                                "item_ids": ["item_1001_a"],
                                "reason": "No longer need charger",
                            },
                        },
                    ),
                    (
                        "m4",
                        "call_discovered_tool",
                        {
                            "tool_name": "issue_refund",
                            "arguments": {
                                "order_id": "ord_1002",
                                "item_id": "item_1002_b",
                                "reason": "Headphones arrived broken",
                            },
                        },
                    ),
                ]
            ),
        ],
    )

    async with (
        StdioStoreOpsMCPClient(settings, db_path=settings.store_db_path) as store_ops,
        open_checkpointer(settings) as checkpointer,
    ):
        graph = build_support_graph(
            settings=settings,
            gateway=gw_happy,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            store_ops_client=store_ops,
            store_ops_tool_schemas=await store_ops.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )

        # Turn 1: asks strict yes/no for $25 cancel and mentions $120 HITL will follow
        await queue.enqueue_job(
            thread_id="th_e17",
            job_type="CHAT_TURN",
            role="customer",
            customer_id="cust_alice",
            payload={
                "message": (
                    "Return my broken $120 headphones from ord_1002 and cancel "
                    "the unshipped $25 charger from ord_1001."
                )
            },
        )
        j1 = await queue.claim_next_job("eval-worker")
        assert j1 is not None
        t1 = await execute_agent_turn(
            job=j1,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )
        assert t1["confirmation_required"] is True
        assert t1["paused_hitl"] is False
        assert "USB-C GaN Charger 65W" in t1["reply"]
        assert "ANC Studio Headphones" in t1["reply"]

        # Turn 2: 'yes' commits & verifies $25 cancel, then immediately pauses $120 HITL!
        await queue.enqueue_job(
            thread_id="th_e17",
            job_type="CHAT_TURN",
            role="customer",
            customer_id="cust_alice",
            payload={"message": "yes"},
        )
        j2 = await queue.claim_next_job("eval-worker")
        assert j2 is not None
        t2 = await execute_agent_turn(
            job=j2,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )
        assert t2["post_action_verified"] is True
        assert t2["paused_hitl"] is True
        packet_id = t2["handoff_packet_id"]
        assert packet_id is not None
        assert "cancelled" in t2["reply"].lower()
        assert packet_id in t2["reply"]

        # Manager approves $120 headphones -> worker resumes and verifies refund
        dec = client.post(
            f"/api/manager/handoffs/{packet_id}/decision",
            json={"decision": "APPROVED", "manager_note": "Approved DOA headphones refund."},
            headers=mgr_headers,
        )
        assert dec.status_code == 200
        j3 = await queue.claim_next_job("eval-worker")
        assert j3 is not None
        t3 = await execute_hitl_resume(
            job=j3,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            env="eval",
        )
        assert t3["hitl_decision"] == "APPROVED"
        assert t3["post_action_verified"] is True

        # Verify pending_hitl was cleared once consumed
        end_state = await graph.aget_state({"configurable": {"thread_id": "th_e17"}})
        assert end_state.values.get("pending_hitl") is None

    async with open_connection(settings.store_db_path) as conn:
        charger_status = (
            await (
                await conn.execute(
                    "SELECT status FROM order_items WHERE id = 'item_1001_a'"
                )
            ).fetchone()
        )["status"]
        headset_status = (
            await (
                await conn.execute(
                    "SELECT status FROM order_items WHERE id = 'item_1002_b'"
                )
            ).fetchone()
        )["status"]
    assert charger_status == "CANCELLED"
    assert headset_status == "REFUNDED"

    # --- Subcase B: Guardrail — if Turn 2 cancel hits COMMIT_REFUSED, pending_hitl still pauses!
    settings_b, clock_b, queue_b, tracer_b = await _bootstrap(tmp_path / "toctou_e17")
    gw_b = _ScriptedLLMGateway(
        triage_decisions=[_account_triage()],
        agent_steps=[
            _tc_multi(
                [
                    ("b1", "tool_search", {"query": "cancel item", "namespace": "cancellations"}),
                    ("b2", "tool_search", {"query": "issue refund", "namespace": "refunds"}),
                ]
            ),
            _tc_multi(
                [
                    (
                        "b3",
                        "call_discovered_tool",
                        {
                            "tool_name": "cancel_order_items",
                            "arguments": {"order_id": "ord_1001", "item_ids": ["item_1001_a"]},
                        },
                    ),
                    (
                        "b4",
                        "call_discovered_tool",
                        {
                            "tool_name": "issue_refund",
                            "arguments": {
                                "order_id": "ord_1002",
                                "item_id": "item_1002_b",
                                "reason": "Damaged headphones",
                            },
                        },
                    ),
                ]
            ),
        ],
    )
    async with (
        StdioStoreOpsMCPClient(settings_b, db_path=settings_b.store_db_path) as store_ops_b,
        open_checkpointer(settings_b) as cp_b,
    ):
        g_b = build_support_graph(
            settings=settings_b,
            gateway=gw_b,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            store_ops_client=store_ops_b,
            store_ops_tool_schemas=await store_ops_b.list_tool_schemas(),
            clock=clock_b,
            checkpointer=cp_b,
        )
        await queue_b.enqueue_job(
            thread_id="th_e17_refused",
            job_type="CHAT_TURN",
            role="customer",
            customer_id="cust_alice",
            payload={"message": "Cancel charger ord_1001 and refund damaged headphones ord_1002."},
        )
        jb1 = await queue_b.claim_next_job("eval-worker")
        assert jb1 is not None
        await execute_agent_turn(
            job=jb1,
            queue=queue_b,
            tracer=tracer_b,
            graph=g_b,
            settings=settings_b,
            clock=clock_b,
            env="eval",
        )

        # Warehouse ships charger before Turn 2 confirmation -> COMMIT_REFUSED
        async with open_connection(settings_b.store_db_path) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            await conn.execute(
                "UPDATE order_items SET status = 'SHIPPED' WHERE id = 'item_1001_a'"
            )
            await conn.execute("COMMIT")

        await queue_b.enqueue_job(
            thread_id="th_e17_refused",
            job_type="CHAT_TURN",
            role="customer",
            customer_id="cust_alice",
            payload={"message": "yes"},
        )
        jb2 = await queue_b.claim_next_job("eval-worker")
        assert jb2 is not None
        tb2 = await execute_agent_turn(
            job=jb2,
            queue=queue_b,
            tracer=tracer_b,
            graph=g_b,
            settings=settings_b,
            clock=clock_b,
            env="eval",
        )
    assert tb2["commit_outcome"] == "EXPECTED_REFUSAL"
    assert tb2["paused_hitl"] is True
    assert tb2["handoff_packet_id"] is not None
    assert "no longer unshipped" in tb2["reply"].lower()
    assert tb2["handoff_packet_id"] in tb2["reply"]