"""Slice 3C evals: E06 (Guest-to-Logged-In continuity) and thread ownership isolation."""

import json
from collections import deque
from pathlib import Path
from typing import Any

import httpx
import pytest

from support_agent.agent.graph import (
    build_support_graph,
    execute_agent_turn,
    get_thread_pending_intent,
    open_checkpointer,
)
from support_agent.api import create_app
from support_agent.clock import FakeClock
from support_agent.config import Settings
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
        raise AssertionError("search_policy should not be called in E06")

    async def get_policy_section(
        self, doc_id: str, *, section_title: str | None = None
    ) -> dict[str, Any]:
        raise AssertionError("get_policy_section should not be called in E06")


class _ScriptedGateway:
    def __init__(
        self,
        triage_decisions: list[TriageDecision],
        agent_steps: list[LLMResponse],
    ) -> None:
        self._triage = deque(triage_decisions)
        self._agent = deque(agent_steps)
        self.triage_calls: list[dict[str, Any]] = []
        self.agent_requests: list[dict[str, Any]] = []

    async def classify_triage(
        self,
        *,
        system_prompt: str,
        user_message: str,
        is_authenticated: bool,
        thinking_level: str = "MINIMAL",
    ) -> TriageResponse:
        self.triage_calls.append(
            {"user_message": user_message, "is_authenticated": is_authenticated}
        )
        return TriageResponse(
            model="gemini-3.5-flash-lite",
            thinking_level="MINIMAL",
            decision=self._triage.popleft(),
            usage=TokenUsage(input_tokens=28, output_tokens=10),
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
        self.agent_requests.append(
            {
                "messages": [m.model_dump() for m in messages],
                "last_tool_results": (
                    [tr.model_dump() for tr in messages[-1].tool_results]
                    if messages and messages[-1].role == "tool"
                    else []
                ),
            }
        )
        return self._agent.popleft()


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        model="gemini-4-hydrogen",
        thinking_level="LOW",
        tool_calls=[ToolCall(call_id=call_id, name=name, arguments=arguments)],
        usage=TokenUsage(input_tokens=110, cached_input_tokens=70, output_tokens=18),
        finish_reason="STOP",
        latency_ms=8,
    )


def _text_reply(text: str) -> LLMResponse:
    return LLMResponse(
        model="gemini-4-hydrogen",
        thinking_level="LOW",
        text=text,
        usage=TokenUsage(input_tokens=130, cached_input_tokens=95, output_tokens=32),
        finish_reason="STOP",
        latency_ms=8,
    )


async def _make_env(tmp_path: Path) -> tuple[Settings, FakeClock]:
    settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
        runtime_log_path=tmp_path / "eval_runtime.jsonl",
        policies_dir=tmp_path / "policies",
    )
    await seed_database(settings.store_db_path, reset=True)
    return settings, FakeClock()


@pytest.mark.asyncio
async def test_e06_guest_to_logged_in_continuity_api_and_worker(tmp_path: Path) -> None:
    """E06: Guest asks to cancel charger -> signs in -> worker resumes seamlessly on thread."""
    settings, clock = await _make_env(tmp_path)
    app = create_app(settings, clock=clock)
    queue = JobQueueRepository(
        db_path=settings.store_db_path,
        clock=clock,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    tracer = LocalTracer.from_settings(settings, clock=clock)
    gateway = _ScriptedGateway(
        triage_decisions=[
            TriageDecision(
                intent="ACCOUNT_ACTION_OR_MULTI_INTENT",
                reason="Guest requested order cancellation",
                requires_auth=True,
            ),
            TriageDecision(
                intent="ACCOUNT_ACTION_OR_MULTI_INTENT",
                reason="Authenticated customer resuming charger cancellation lookup",
                requires_auth=True,
            ),
        ],
        agent_steps=[
            _tool_call(
                "e06_1",
                "tool_search",
                {"query": "list orders and items", "namespace": "orders"},
            ),
            _tool_call(
                "e06_2",
                "call_discovered_tool",
                {"tool_name": "get_orders", "arguments": {}},
            ),
            _text_reply(
                "I found your USB-C GaN Charger 65W ($25.00) on order ord_1001 "
                "(currently PENDING and eligible for cancellation)."
            ),
        ],
    )
    policy_client = _StubPolicyClient()

    async with (
        StdioStoreOpsMCPClient(settings, db_path=settings.store_db_path) as store_ops,
        open_checkpointer(settings) as checkpointer,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as http,
    ):
        policy_schemas = await policy_client.list_tool_schemas()
        store_schemas = await store_ops.list_tool_schemas()

        # Mirror worker.py: guest_graph is physically unbound from store_ops_mcp
        guest_graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=policy_schemas,
            store_ops_client=None,
            clock=clock,
            checkpointer=checkpointer,
        )
        auth_graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=policy_schemas,
            store_ops_client=store_ops,
            store_ops_tool_schemas=store_schemas,
            clock=clock,
            checkpointer=checkpointer,
        )

        # Turn 1 (Guest): submits account action
        chat_resp = await http.post(
            "/api/chat",
            json={
                "message": "Cancel the USB-C charger in my order.",
                "role": "guest",
                "customer_id": None,
            },
        )
        assert chat_resp.status_code == 200
        thread_id = chat_resp.json()["thread_id"]

        job1 = await queue.claim_next_job("eval-worker")
        assert job1 is not None
        res1 = await execute_agent_turn(
            job=job1,
            queue=queue,
            tracer=tracer,
            graph=guest_graph,
            settings=settings,
            clock=clock,
            env="eval",
        )
        assert res1["agent_calls_count"] == 0
        assert "POL-SUP-01" in res1["reply"]
        assert res1["pending_intent"] == "Cancel the USB-C charger in my order."

        # Verify checkpoints.db persists pending_intent cleanly across processes
        saved_pending = await get_thread_pending_intent(settings, thread_id)
        assert saved_pending == "Cancel the USB-C charger in my order."

        # Simulated Login: bind Alice to same thread_id -> auto-enqueues resume turn
        login_resp = await http.post(
            "/api/auth/login",
            json={"customer_id": "cust_alice", "thread_id": thread_id},
        )
        assert login_resp.status_code == 200
        login_data = login_resp.json()
        assert login_data["authenticated"] is True
        assert login_data["resumed"] is True
        assert login_data["job_id"] is not None
        assert login_data["pending_intent"] == "Cancel the USB-C charger in my order."

        # Worker picks up the auto-enqueued resume job on auth_graph
        job2 = await queue.claim_next_job("eval-worker")
        assert job2 is not None and job2.id == login_data["job_id"]
        assert job2.customer_id == "cust_alice"
        assert job2.payload["resume_pending_intent"] is True

        res2 = await execute_agent_turn(
            job=job2,
            queue=queue,
            tracer=tracer,
            graph=auth_graph,
            settings=settings,
            clock=clock,
            env="eval",
        )

        # Pending intent is cleared once consumed; re-login does not duplicate work
        assert res2["resumed_from_login"] is True
        assert res2["pending_intent"] is None
        assert await get_thread_pending_intent(settings, thread_id) is None

        relogin_resp = await http.post(
            "/api/auth/login",
            json={"customer_id": "cust_alice", "thread_id": thread_id},
        )
        assert relogin_resp.status_code == 200
        assert relogin_resp.json()["resumed"] is False
        assert relogin_resp.json()["job_id"] is None

    # Confirm agent received full thread history + live Alice order containing charger
    assert gateway.triage_calls[0]["is_authenticated"] is False
    assert gateway.triage_calls[1]["is_authenticated"] is True
    assert gateway.triage_calls[1]["user_message"] == "Cancel the USB-C charger in my order."

    first_auth_msgs = gateway.agent_requests[0]["messages"]
    assert first_auth_msgs[0]["role"] == "user"
    assert first_auth_msgs[0]["text"] == "Cancel the USB-C charger in my order."
    assert first_auth_msgs[1]["role"] == "model"
    assert first_auth_msgs[2]["role"] == "user"
    assert "signed in" in first_auth_msgs[2]["text"].lower()
    assert "[Session date: 2026-12-10]" in first_auth_msgs[2]["text"]

    orders_payload = gateway.agent_requests[2]["last_tool_results"][0]["response"]
    assert orders_payload["status"] == "OK"
    assert "USB-C GaN Charger 65W" in json.dumps(orders_payload)
    assert "ord_1001" in res2["reply"]
    assert "USB-C GaN Charger 65W" in res2["reply"]


@pytest.mark.asyncio
async def test_login_without_pending_intent_and_cross_account_thread_block(
    tmp_path: Path,
) -> None:
    """Verify clean login, 401 unauthenticated customer chat, and 403 thread hijack."""
    settings, clock = await _make_env(tmp_path)
    app = create_app(settings, clock=clock)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as http:
        # Unknown customer -> 404
        bad = await http.post("/api/auth/login", json={"customer_id": "cust_unknown"})
        assert bad.status_code == 404

        # Fresh login without prior Guest pending_intent -> resumed=False
        fresh = await http.post("/api/auth/login", json={"customer_id": "cust_alice"})
        assert fresh.status_code == 200
        fresh_data = fresh.json()
        assert fresh_data["resumed"] is False
        assert fresh_data["job_id"] is None
        alice_headers = {"Authorization": f"Bearer {fresh_data['access_token']}"}

        bob_login = await http.post("/api/auth/login", json={"customer_id": "cust_bob"})
        assert bob_login.status_code == 200
        bob_headers = {"Authorization": f"Bearer {bob_login.json()['access_token']}"}

        # Unauthenticated customer impersonation is blocked with 401
        unauth_chat = await http.post(
            "/api/chat",
            json={
                "message": "List my orders.",
                "thread_id": fresh_data["thread_id"],
                "role": "customer",
                "customer_id": "cust_alice",
            },
        )
        assert unauth_chat.status_code == 401

        # Authenticated Alice sends a chat message binding thread_id to cust_alice
        chat = await http.post(
            "/api/chat",
            json={
                "message": "List my orders.",
                "thread_id": fresh_data["thread_id"],
                "role": "customer",
                "customer_id": "cust_alice",
            },
            headers=alice_headers,
        )
        assert chat.status_code == 200
        bound_thread = chat.json()["thread_id"]

        # Bob cannot hijack Alice's thread via /api/auth/login or /api/chat
        hijack_login = await http.post(
            "/api/auth/login",
            json={"customer_id": "cust_bob", "thread_id": bound_thread},
        )
        assert hijack_login.status_code == 403

        hijack_chat = await http.post(
            "/api/chat",
            json={
                "message": "Read Alice's thread",
                "thread_id": bound_thread,
                "role": "customer",
                "customer_id": "cust_bob",
            },
            headers=bob_headers,
        )
        assert hijack_chat.status_code == 403

        # Guest also cannot post into Alice's authenticated thread
        guest_hijack = await http.post(
            "/api/chat",
            json={
                "message": "Read Alice's thread",
                "thread_id": bound_thread,
                "role": "guest",
                "customer_id": None,
            },
        )
        assert guest_hijack.status_code == 403


@pytest.mark.asyncio
async def test_e06_headless_resume_flag_reads_checkpoint_without_message(
    tmp_path: Path,
) -> None:
    """Headless eval runner can resume a Guest thread via resume_pending_intent=True alone."""
    settings, clock = await _make_env(tmp_path)
    queue = JobQueueRepository(
        db_path=settings.store_db_path,
        clock=clock,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    tracer = LocalTracer.from_settings(settings, clock=clock)
    gateway = _ScriptedGateway(
        triage_decisions=[
            TriageDecision(
                intent="ACCOUNT_ACTION_OR_MULTI_INTENT",
                reason="Guest order request",
                requires_auth=True,
            ),
            TriageDecision(
                intent="ACCOUNT_ACTION_OR_MULTI_INTENT",
                reason="Authenticated resume",
                requires_auth=True,
            ),
        ],
        agent_steps=[_text_reply("Checking your charger order now.")],
    )
    policy_client = _StubPolicyClient()

    async with open_checkpointer(settings) as checkpointer:
        graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )
        await queue.enqueue_job(
            thread_id="th_headless_e06",
            job_type="CHAT_TURN",
            role="guest",
            customer_id=None,
            payload={"message": "Cancel my USB-C charger."},
        )
        j1 = await queue.claim_next_job("eval-worker")
        assert j1 is not None
        await execute_agent_turn(
            job=j1,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )

        # Resume without passing 'message' in payload
        await queue.enqueue_job(
            thread_id="th_headless_e06",
            job_type="CHAT_TURN",
            role="customer",
            customer_id="cust_alice",
            payload={"resume_pending_intent": True},
        )
        j2 = await queue.claim_next_job("eval-worker")
        assert j2 is not None
        res2 = await execute_agent_turn(
            job=j2,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            clock=clock,
            env="eval",
        )

    assert res2["resumed_from_login"] is True
    assert res2["pending_intent"] is None
    assert gateway.triage_calls[1]["user_message"] == "Cancel my USB-C charger."