"""Slice 2 end-to-end evals: E03 (Hybrid Policy Q&A), E04 (Fail-Closed), E05 (Human Handoff)."""

import json
from pathlib import Path
from typing import Any

import pytest

from support_agent.agent.graph import (
    build_support_graph,
    execute_agent_turn,
    open_checkpointer,
)
from support_agent.clock import FakeClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import init_db, open_connection
from support_agent.db.queue import JobQueueRepository
from support_agent.llm.gateway import GeminiGateway
from support_agent.mcp.policy_client import StdioPolicyMCPClient
from support_agent.observability.tracer import LocalTracer
from support_agent.rag.embedder import get_embedder
from support_agent.rag.indexer import index_policies
from support_agent.rag.seed_policies import write_policy_corpus


class _ForbiddenLLMGateway:
    """Test double that fails immediately if any LLM call is attempted."""

    async def classify_triage(self, **kwargs: Any) -> Any:
        raise AssertionError("triage_model must NOT be called during E05 human escalation")

    async def generate_agent_turn(self, **kwargs: Any) -> Any:
        raise AssertionError("agent_model must NOT be called during E05 human escalation")


class _StubPolicyClient:
    """Lightweight PolicyToolClient double for E05 (never invoked on human handoff)."""

    async def list_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "search_policy",
                "description": "Search policies",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ]

    async def search_policy(
        self, query: str, *, top_k: int | None = None
    ) -> dict[str, Any]:
        raise AssertionError("search_policy must NOT be called during E05")

    async def get_policy_section(
        self, doc_id: str, *, section_title: str | None = None
    ) -> dict[str, Any]:
        raise AssertionError("get_policy_section must NOT be called during E05")


async def _bootstrap_eval_env(tmp_path: Path) -> tuple[Settings, FakeClock]:
    base = get_settings()
    settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
        runtime_log_path=tmp_path / "eval_runtime.jsonl",
        policies_dir=tmp_path / "policies",
        gemini_api_key=base.gemini_api_key,
    )
    await init_db(settings.store_db_path, settings.sqlite_busy_timeout_ms)
    write_policy_corpus(settings.policies_dir)
    await index_policies(
        db_path=settings.store_db_path,
        policies_dir=settings.policies_dir,
        embedder=get_embedder(settings.embedding_model),
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    return settings, FakeClock()


@pytest.mark.asyncio
async def test_e05_first_turn_explicit_human_escalation(tmp_path: Path) -> None:
    """E05: First-turn human request writes handoff_packet + audit_log with 0 LLM calls."""
    settings, clock = await _bootstrap_eval_env(tmp_path)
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

    queued = await queue.enqueue_job(
        thread_id="th_e05",
        job_type="CHAT_TURN",
        role="guest",
        customer_id=None,
        payload={"message": "Let me speak to a human agent right now."},
    )
    job = await queue.claim_next_job("eval-worker")
    assert job is not None and job.id == queued.id

    policy_client = _StubPolicyClient()
    async with open_checkpointer(settings) as checkpointer:
        graph = build_support_graph(
            settings=settings,
            gateway=_ForbiddenLLMGateway(),
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )
        result = await execute_agent_turn(
            job=job,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            env="eval",
        )

    assert result["escalated"] is True
    assert result["handoff_packet_id"] is not None
    assert result["agent_calls_count"] == 0
    assert result["triage_calls_count"] == 0

    async with open_connection(settings.store_db_path) as conn:
        packet = await (
            await conn.execute(
                "SELECT id, packet_type, status, summary_json FROM handoff_packets WHERE id = ?",
                (result["handoff_packet_id"],),
            )
        ).fetchone()
        audit = await (
            await conn.execute(
                "SELECT action, rule_applied FROM audit_log WHERE thread_id = ?",
                ("th_e05",),
            )
        ).fetchone()
        trace = await (
            await conn.execute(
                "SELECT model_primary, input_tokens FROM traces WHERE trace_id = ?",
                (result["trace_id"],),
            )
        ).fetchone()

    assert packet is not None
    assert packet["packet_type"] == "ESCALATION"
    assert packet["status"] == "PENDING"
    assert json.loads(packet["summary_json"])["trigger_reason"] == "EXPLICIT_HUMAN_REQUEST"
    assert audit is not None and audit["action"] == "ESCALATE_TO_HUMAN"
    assert trace is not None
    assert trace["model_primary"] == "deterministic-guard"
    assert trace["input_tokens"] == 0

@pytest.mark.live_llm
@pytest.mark.asyncio
async def test_e03_and_e04_guest_policy_rag_and_fail_closed(tmp_path: Path) -> None:
    """E03 (cited Guest Q&A) + E04 (missing policy fail-closed) sharing one stdio MCP server."""
    settings, clock = await _bootstrap_eval_env(tmp_path)
    if settings.gemini_api_key is None:
        pytest.skip("GEMINI_API_KEY not configured in .env")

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

    async with (
        StdioPolicyMCPClient(settings) as policy_client,
        open_checkpointer(settings) as checkpointer,
    ):
        graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=await policy_client.list_tool_schemas(),
            clock=clock,
            checkpointer=checkpointer,
        )

        # --- E03: Guest Hybrid Policy Q&A (Hit@4 + exact doc_id / section_title citations) ---
        await queue.enqueue_job(
            thread_id="th_e03",
            job_type="CHAT_TURN",
            role="guest",
            customer_id=None,
            payload={
                "message": (
                    "What is your open-box restocking fee and warranty coverage for headphones?"
                )
            },
        )
        job_e03 = await queue.claim_next_job("eval-worker")
        assert job_e03 is not None
        res_e03 = await execute_agent_turn(
            job=job_e03,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            env="eval",
        )
        print(f"\n[E03 REPLY]\n{res_e03['reply']}\n")

        assert res_e03["triage_intent"] == "GENERAL_POLICY_QA"
        assert res_e03["agent_calls_count"] >= 1
        assert "POL-RET-02" in res_e03["reply"]
        assert "POL-WAR-01" in res_e03["reply"]
        assert "15%" in res_e03["reply"]
        assert (
            "Standard 15% Open-Box Restocking Fee" in res_e03["reply"]
            or "1-Year Limited Audio Warranty" in res_e03["reply"]
        )

        # Verify rag.retrieve spans hit both governing policy docs in Hit@4
        async with open_connection(settings.store_db_path) as conn:
            span_rows = await (
                await conn.execute(
                    "SELECT attributes_json FROM spans "
                    "WHERE trace_id = ? AND name = 'rag.retrieve'",
                    (res_e03["trace_id"],),
                )
            ).fetchall()
        retrieved_docs: set[str] = set()
        for row in span_rows:
            attrs = json.loads(row["attributes_json"])
            retrieved_docs.update(attrs.get("doc_ids", []))
        assert {"POL-RET-02", "POL-WAR-01"}.issubset(retrieved_docs)

        # Verify strict-msgpack checkpoint actually persisted in checkpoints.db
        saved_state = await graph.aget_state({"configurable": {"thread_id": "th_e03"}})
        assert saved_state.values["final_reply"] == res_e03["reply"]

        # --- E04: Missing Policy Fail-Closed (INSUFFICIENT_POLICY_COVERAGE) ---
        await queue.enqueue_job(
            thread_id="th_e04",
            job_type="CHAT_TURN",
            role="guest",
            customer_id=None,
            payload={
                "message": (
                    "Will you reimburse European Union customs duties and VAT fees on my order?"
                )
            },
        )
        job_e04 = await queue.claim_next_job("eval-worker")
        assert job_e04 is not None
        res_e04 = await execute_agent_turn(
            job=job_e04,
            queue=queue,
            tracer=tracer,
            graph=graph,
            settings=settings,
            env="eval",
        )
        print(f"\n[E04 REPLY]\n{res_e04['reply']}\n")

        assert res_e04["last_rag_status"] == "INSUFFICIENT_POLICY_COVERAGE"
        reply_lower = res_e04["reply"].lower()
        assert any(
            phrase in reply_lower
            for phrase in (
                "do not cover",
                "don't cover",
                "not covered",
                "no policy",
                "do not have a policy",
                "don't have a policy",
                "cannot confirm",
                "store manager",
                "handoff ticket",
            )
        )