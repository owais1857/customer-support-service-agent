"""Slice 4D opt-in live Gemini smoke test: E14 high-value HITL pause + Manager approve resume."""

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
from support_agent.config import Settings, get_settings
from support_agent.db.connection import open_connection
from support_agent.db.queue import JobQueueRepository
from support_agent.db.seed import seed_database
from support_agent.llm.gateway import GeminiGateway
from support_agent.mcp.store_ops_client import StdioStoreOpsMCPClient
from support_agent.observability.tracer import LocalTracer


class _LightweightPolicyStub:
    """Grounded policy stub avoiding ONNX embedder load in live Slice 4 write smoke."""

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
        return {
            "status": "OK",
            "top_cosine_similarity": 0.90,
            "chunks": [
                {
                    "doc_id": "POL-RET-01",
                    "section_title": "Standard 14-Day Return Window and Refund Limits",
                    "content": (
                        "Delivered items may be returned within 14 days of delivery. "
                        "Autonomous refunds are capped at $50.00; refunds over $50.00 "
                        "must be submitted via issue_refund for Store Manager approval."
                    ),
                }
            ],
        }

    async def get_policy_section(
        self, doc_id: str, *, section_title: str | None = None
    ) -> dict[str, Any]:
        return {
            "status": "OK",
            "doc_id": doc_id,
            "section_title": section_title or "Standard 14-Day Return Window and Refund Limits",
            "content": "Refunds over $50.00 require Store Manager approval via issue_refund.",
        }


@pytest.mark.live_llm
@pytest.mark.asyncio
async def test_live_slice4_hitl_pause_and_manager_approve_smoke(
    tmp_path: Path,
) -> None:
    """Live E14 smoke: real Gemini triggers $120 HITL interrupt(), Manager approves, DB verified."""
    base = get_settings()
    if base.gemini_api_key is None:
        pytest.skip("GEMINI_API_KEY not configured in .env")

    settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
        runtime_log_path=tmp_path / "eval_runtime.jsonl",
        policies_dir=tmp_path / "policies",
        gemini_api_key=base.gemini_api_key,
        triage_model=base.triage_model,
        agent_model=base.agent_model,
        agent_fallback_model=base.agent_fallback_model,
        llm_timeout_seconds=base.llm_timeout_seconds,
        llm_timeout_max_retries=base.llm_timeout_max_retries,
        llm_max_retries=base.llm_max_retries,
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
    gateway = GeminiGateway.from_settings(settings)
    policy_client = _LightweightPolicyStub()
    app = create_app(settings, clock=clock)

    with TestClient(app) as client:
        mgr_login = client.post(
            "/api/auth/login",
            json={"role": "manager", "manager_id": "mgr_01"},
        )
        assert mgr_login.status_code == 200
        mgr_headers = {"Authorization": f"Bearer {mgr_login.json()['access_token']}"}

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
                thread_id="th_live_slice4_e14",
                job_type="CHAT_TURN",
                role="customer",
                customer_id="cust_alice",
                payload={
                    "message": (
                        "Please submit a full return refund right now for my "
                        "ANC Studio Headphones (item_1002_b) on order ord_1002 "
                        "because the fit is uncomfortable."
                    )
                },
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

            assert res1["paused_hitl"] is True
            packet_id = res1["handoff_packet_id"]
            assert packet_id is not None

            # Confirm zero refunds exist while suspended at interrupt()
            async with open_connection(settings.store_db_path) as conn:
                paused_refunds = (
                    await (
                        await conn.execute(
                            "SELECT COUNT(*) AS cnt FROM refunds WHERE item_id = 'item_1002_b'"
                        )
                    ).fetchone()
                )["cnt"]
            assert paused_refunds == 0

            # Manager approves via authenticated /api/manager/handoffs/{id}/decision
            dec = client.post(
                f"/api/manager/handoffs/{packet_id}/decision",
                json={
                    "decision": "APPROVED",
                    "manager_note": "Live smoke approval for $120 headphones.",
                },
                headers=mgr_headers,
            )
            assert dec.status_code == 200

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

    async with open_connection(settings.store_db_path) as conn:
        tr1 = await (
            await conn.execute(
                "SELECT model_primary, input_tokens, cached_input_tokens, "
                "thinking_tokens, output_tokens FROM traces WHERE trace_id = ?",
                (res1["trace_id"],),
            )
        ).fetchone()
        refund_row = await (
            await conn.execute(
                "SELECT amount_cents, approved_by FROM refunds WHERE item_id = 'item_1002_b'"
            )
        ).fetchone()

    print(
        f"\n[LIVE SLICE 4] model={tr1['model_primary']} | packet={packet_id} | "
        f"tokens=(in={tr1['input_tokens']}, cached={tr1['cached_input_tokens']}, "
        f"think={tr1['thinking_tokens']}, out={tr1['output_tokens']})\n"
        f"[PAUSE REPLY]  {res1['reply']}\n"
        f"[RESUME REPLY] {res2['reply']}\n"
    )

    assert res2["hitl_decision"] == "APPROVED"
    assert res2["post_action_verified"] is True
    assert "$120.00" in res2["reply"]
    assert refund_row is not None
    assert refund_row["amount_cents"] == 12000
    assert refund_row["approved_by"] == "MANAGER"