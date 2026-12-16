"""Slice 2 LangGraph orchestration, AsyncSqliteSaver checkpointer, and turn runner."""

import operator
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from support_agent.agent.guards import create_handoff_packet, evaluate_input_guard
from support_agent.agent.prompts import (
    AGENT_SYSTEM_PROMPT,
    TRIAGE_SYSTEM_PROMPT,
    build_core_tool_schemas,
)
from support_agent.clock import Clock
from support_agent.config import Settings
from support_agent.db.queue import Job, JobQueueRepository
from support_agent.llm.gateway import ChatMessage, LLMGateway, ToolResult
from support_agent.mcp.policy_client import PolicyToolClient
from support_agent.observability.tracer import LocalTracer, SpanRecord, TraceRecord


class SupportAgentState(TypedDict):
    """Strict-msgpack-safe LangGraph state (plain primitives, dicts, and lists only)."""

    thread_id: str
    job_id: str
    auth_context: dict[str, Any]
    messages: Annotated[list[dict[str, Any]], operator.add]
    user_message: str
    pending_intent: str | None
    triage_intent: str | None
    final_reply: str
    escalated: bool
    handoff_packet_id: str | None
    escalation_reason: str | None
    escalation_summary: str | None
    tool_steps: int
    retrieval_hops: int
    last_rag_status: str | None
    agent_calls_count: int
    triage_calls_count: int
    turn_spans: list[dict[str, Any]]
    turn_usage: dict[str, int]


def _add_usage(current: dict[str, int], delta: dict[str, int]) -> dict[str, int]:
    return {
        "input_tokens": current.get("input_tokens", 0) + delta.get("input_tokens", 0),
        "cached_input_tokens": (
            current.get("cached_input_tokens", 0) + delta.get("cached_input_tokens", 0)
        ),
        "thinking_tokens": (
            current.get("thinking_tokens", 0) + delta.get("thinking_tokens", 0)
        ),
        "output_tokens": current.get("output_tokens", 0) + delta.get("output_tokens", 0),
    }


@asynccontextmanager
async def open_checkpointer(
    settings: Settings,
    *,
    checkpoints_db_path: Path | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open LangGraph AsyncSqliteSaver with strict msgpack deserialization enforced."""
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = (
        "true" if settings.langgraph_strict_msgpack else "false"
    )
    resolved_path = checkpoints_db_path or settings.checkpoints_db_path
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(resolved_path)) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


def build_support_graph(
    *,
    settings: Settings,
    gateway: LLMGateway,
    policy_client: PolicyToolClient,
    core_tool_schemas: list[dict[str, Any]],
    clock: Clock,
    checkpointer: Any,
    db_path: Path | None = None,
) -> Any:
    """Compile the Slice 2 cyclic LangGraph state machine."""
    active_db_path = db_path or settings.store_db_path
    frozen_tools = build_core_tool_schemas(core_tool_schemas)

    async def input_guard_node(state: SupportAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        result = evaluate_input_guard(state["user_message"])
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        span = {
            "name": "guard.input",
            "status": "OK",
            "latency_ms": elapsed_ms,
            "attributes": {
                "explicit_human_request": result.explicit_human_request,
                "security.injection_suspected": result.injection_suspected,
                "pii_redaction_count": result.pii_redaction_count,
                "role": state["auth_context"].get("role", "guest"),
            },
        }
        updates: dict[str, Any] = {"turn_spans": [*state["turn_spans"], span]}
        if result.explicit_human_request:
            updates["escalation_reason"] = "EXPLICIT_HUMAN_REQUEST"
            updates["escalation_summary"] = (
                "Customer explicitly requested to speak with a human agent on turn 1."
            )
        return updates

    def route_after_input_guard(
        state: SupportAgentState,
    ) -> Literal["escalation_node", "triage_router"]:
        if state.get("escalation_reason") == "EXPLICIT_HUMAN_REQUEST":
            return "escalation_node"
        return "triage_router"

    async def triage_router_node(state: SupportAgentState) -> dict[str, Any]:
        is_auth = state["auth_context"].get("customer_id") is not None
        triage = await gateway.classify_triage(
            system_prompt=TRIAGE_SYSTEM_PROMPT,
            user_message=state["user_message"],
            is_authenticated=is_auth,
            thinking_level="MINIMAL",
        )
        span = {
            "name": "llm.triage",
            "status": "OK",
            "latency_ms": triage.latency_ms,
            "attributes": {
                "gen_ai.request.model": triage.model,
                "gen_ai.request.thinking_level": triage.thinking_level,
                "intent": triage.decision.intent,
                "requires_auth": triage.decision.requires_auth,
                "reason": triage.decision.reason,
                "retry_count": triage.retry_count,
                "tokens": triage.usage.model_dump(),
            },
        }
        return {
            "triage_intent": triage.decision.intent,
            "triage_calls_count": state["triage_calls_count"] + 1,
            "turn_usage": _add_usage(state["turn_usage"], triage.usage.model_dump()),
            "turn_spans": [*state["turn_spans"], span],
        }

    def route_after_triage(
        state: SupportAgentState,
    ) -> Literal["prompt_login", "out_of_scope", "agent_reasoner"]:
        intent = state.get("triage_intent")
        is_guest = state["auth_context"].get("customer_id") is None
        if intent == "ACCOUNT_ACTION_OR_MULTI_INTENT" and is_guest:
            return "prompt_login"
        if intent == "OUT_OF_SCOPE":
            return "out_of_scope"
        return "agent_reasoner"

    async def prompt_login_node(state: SupportAgentState) -> dict[str, Any]:
        reply = (
            "I can help with your order once you sign in to your VoltCraft Electronics account. "
            "I have saved your request on this thread so you will not need to repeat it after "
            "signing in [POL-SUP-01 — Login Requirement for Account Operations]."
        )
        return {
            "pending_intent": state["user_message"],
            "final_reply": reply,
            "messages": [ChatMessage(role="model", text=reply).model_dump()],
        }

    async def out_of_scope_node(state: SupportAgentState) -> dict[str, Any]:
        reply = (
            "I am VoltCraft Electronics Customer Support and can only help with store policies, "
            "returns, warranties, shipping, and orders. Please ask a store-related question or "
            "let me know if you would like to speak with a human Store Manager."
        )
        return {
            "final_reply": reply,
            "messages": [ChatMessage(role="model", text=reply).model_dump()],
        }

    async def agent_reasoner_node(state: SupportAgentState) -> dict[str, Any]:
        history = [ChatMessage.model_validate(m) for m in state["messages"]]
        response = await gateway.generate_agent_turn(
            system_prompt=AGENT_SYSTEM_PROMPT,
            messages=history,
            tool_schemas=frozen_tools,
            thinking_level="LOW",
        )
        span = {
            "name": "llm.agent",
            "status": "OK",
            "latency_ms": response.latency_ms,
            "attributes": {
                "gen_ai.request.model": response.model,
                "gen_ai.request.thinking_level": response.thinking_level,
                "gen_ai.response.finish_reasons": response.finish_reason,
                "tool_calls": [tc.name for tc in response.tool_calls],
                "retry_count": response.retry_count,
                "tokens": response.usage.model_dump(),
            },
        }
        model_msg = ChatMessage(
            role="model",
            text=response.text or None,
            tool_calls=response.tool_calls,
        ).model_dump()

        updates: dict[str, Any] = {
            "messages": [model_msg],
            "agent_calls_count": state["agent_calls_count"] + 1,
            "turn_usage": _add_usage(state["turn_usage"], response.usage.model_dump()),
            "turn_spans": [*state["turn_spans"], span],
        }
        if not response.tool_calls:
            updates["final_reply"] = response.text
        else:
            for tc in response.tool_calls:
                if tc.name == "escalate_to_human":
                    updates["escalation_reason"] = str(
                        tc.arguments.get("reason") or "AGENT_ESCALATION"
                    )
                    updates["escalation_summary"] = str(
                        tc.arguments.get("summary") or state["user_message"]
                    )
                    break
        return updates

    def route_after_agent(
        state: SupportAgentState,
    ) -> Literal["tool_dispatcher", "escalation_node", "__end__"]:
        if state.get("escalation_reason"):
            return "escalation_node"

        last_msg = state["messages"][-1] if state["messages"] else {}
        tool_calls = last_msg.get("tool_calls") or []
        if not tool_calls:
            return END

        has_search = any(tc.get("name") == "search_policy" for tc in tool_calls)
        if state["tool_steps"] >= settings.max_tool_steps or (
            has_search and state["retrieval_hops"] >= settings.rag_max_retrieval_hops
        ):
            return "escalation_node"
        return "tool_dispatcher"

    async def tool_dispatcher_node(state: SupportAgentState) -> dict[str, Any]:
        last_msg = ChatMessage.model_validate(state["messages"][-1])
        tool_results: list[ToolResult] = []
        new_spans = list(state["turn_spans"])
        did_search = False
        last_rag_status = state.get("last_rag_status")

        for tc in last_msg.tool_calls:
            started = time.perf_counter()
            if tc.name == "search_policy":
                did_search = True
                query = str(tc.arguments.get("query", ""))
                top_k = tc.arguments.get("top_k")
                payload = await policy_client.search_policy(
                    query,
                    top_k=int(top_k) if top_k is not None else None,
                )
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                last_rag_status = str(payload.get("status", "INSUFFICIENT_POLICY_COVERAGE"))
                doc_ids = [c.get("doc_id") for c in payload.get("chunks", [])]
                section_titles = [
                    c.get("section_title") for c in payload.get("chunks", [])
                ]
                new_spans.append(
                    {
                        "name": "rag.retrieve",
                        "status": "OK",
                        "latency_ms": elapsed_ms,
                        "attributes": {
                            "mcp_server": "policy_mcp",
                            "tool": "search_policy",
                            "query": query,
                            "rag_status": last_rag_status,
                            "top_cosine_similarity": payload.get(
                                "top_cosine_similarity", 0.0
                            ),
                            "doc_ids": doc_ids,
                            "section_titles": section_titles,
                        },
                    }
                )
            elif tc.name == "get_policy_section":
                doc_id = str(tc.arguments.get("doc_id", ""))
                section_title = tc.arguments.get("section_title")
                payload = await policy_client.get_policy_section(
                    doc_id,
                    section_title=str(section_title) if section_title else None,
                )
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                new_spans.append(
                    {
                        "name": "tool.execute",
                        "status": "OK",
                        "latency_ms": elapsed_ms,
                        "attributes": {
                            "mcp_server": "policy_mcp",
                            "tool": "get_policy_section",
                            "doc_id": doc_id,
                            "section_title": section_title,
                            "result_status": payload.get("status"),
                        },
                    }
                )
            else:
                payload = {
                    "status": "ERROR",
                    "message": f"Tool '{tc.name}' is not available in this session.",
                }
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                new_spans.append(
                    {
                        "name": "tool.execute",
                        "status": "ERROR",
                        "latency_ms": elapsed_ms,
                        "attributes": {"tool": tc.name, "error": "UNKNOWN_TOOL"},
                    }
                )

            tool_results.append(
                ToolResult(call_id=tc.call_id, name=tc.name, response=payload)
            )

        tool_msg = ChatMessage(role="tool", tool_results=tool_results).model_dump()
        return {
            "messages": [tool_msg],
            "tool_steps": state["tool_steps"] + len(last_msg.tool_calls),
            "retrieval_hops": state["retrieval_hops"] + (1 if did_search else 0),
            "last_rag_status": last_rag_status,
            "turn_spans": new_spans,
        }

    async def escalation_node(state: SupportAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        reason = state.get("escalation_reason") or (
            "RETRIEVAL_BUDGET_EXCEEDED"
            if state["retrieval_hops"] >= settings.rag_max_retrieval_hops
            else "STEP_BUDGET_EXCEEDED"
        )
        summary_text = (
            state.get("escalation_summary")
            or "Escalated to Store Manager after reaching automated policy bounds."
        )
        packet_id = await create_handoff_packet(
            db_path=active_db_path,
            clock=clock,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
            thread_id=state["thread_id"],
            job_id=state["job_id"],
            customer_id=state["auth_context"].get("customer_id"),
            packet_type="ESCALATION",
            trigger_reason=reason,
            summary={
                "role": state["auth_context"].get("role", "guest"),
                "customer_message": state["user_message"],
                "summary": summary_text,
                "last_rag_status": state.get("last_rag_status"),
            },
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        span = {
            "name": "escalation.handoff",
            "status": "OK",
            "latency_ms": elapsed_ms,
            "attributes": {
                "handoff_packet_id": packet_id,
                "trigger_reason": reason,
                "last_rag_status": state.get("last_rag_status"),
            },
        }
        reply = (
            f"I have transferred your request to a human Store Manager (handoff ticket "
            f"{packet_id}). Our team reviews escalations during business hours with a target "
            "response time of 2 business hours [POL-SUP-02 — Immediate Human Handoff on Request]."
        )
        return {
            "escalated": True,
            "handoff_packet_id": packet_id,
            "escalation_reason": reason,
            "final_reply": reply,
            "messages": [ChatMessage(role="model", text=reply).model_dump()],
            "turn_spans": [*state["turn_spans"], span],
        }

    builder = StateGraph(SupportAgentState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node("triage_router", triage_router_node)
    builder.add_node("prompt_login", prompt_login_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("agent_reasoner", agent_reasoner_node)
    builder.add_node("tool_dispatcher", tool_dispatcher_node)
    builder.add_node("escalation_node", escalation_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", route_after_input_guard)
    builder.add_conditional_edges("triage_router", route_after_triage)
    builder.add_edge("prompt_login", END)
    builder.add_edge("out_of_scope", END)
    builder.add_conditional_edges("agent_reasoner", route_after_agent)
    builder.add_edge("tool_dispatcher", "agent_reasoner")
    builder.add_edge("escalation_node", END)

    return builder.compile(checkpointer=checkpointer)


async def execute_agent_turn(
    *,
    job: Job,
    queue: JobQueueRepository,
    tracer: LocalTracer,
    graph: Any,
    settings: Settings,
    env: str = "runtime",
) -> dict[str, Any]:
    """Execute one queued chat turn through LangGraph, SSE events, and LocalTracer."""
    started = time.perf_counter()
    user_message = str(job.payload.get("message", ""))

    await queue.append_event(
        job.id,
        "status",
        {"status": "RUNNING", "message": "Analyzing request and checking store policies..."},
    )

    initial_input = {
        "thread_id": job.thread_id,
        "job_id": job.id,
        "auth_context": {"role": job.role, "customer_id": job.customer_id},
        "messages": [ChatMessage(role="user", text=user_message).model_dump()],
        "user_message": user_message,
        "triage_intent": None,
        "final_reply": "",
        "escalated": False,
        "handoff_packet_id": None,
        "escalation_reason": None,
        "escalation_summary": None,
        "tool_steps": 0,
        "retrieval_hops": 0,
        "last_rag_status": None,
        "agent_calls_count": 0,
        "triage_calls_count": 0,
        "turn_spans": [],
        "turn_usage": {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "thinking_tokens": 0,
            "output_tokens": 0,
        },
    }

    final_state = await graph.ainvoke(
        initial_input,
        config={"configurable": {"thread_id": job.thread_id}},
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    if final_state["agent_calls_count"] > 0:
        model_primary = settings.agent_model
    elif final_state["triage_calls_count"] > 0:
        model_primary = settings.triage_model
    else:
        model_primary = "deterministic-guard"

    usage = final_state["turn_usage"]
    spans = [
        SpanRecord(
            name=s["name"],
            status=s.get("status", "OK"),
            latency_ms=int(s.get("latency_ms", 0)),
            attributes=dict(s.get("attributes", {})),
        )
        for s in final_state["turn_spans"]
    ]

    trace = TraceRecord(
        thread_id=job.thread_id,
        job_id=job.id,
        env=env,
        status="OK",
        model_primary=model_primary,
        input_tokens=usage.get("input_tokens", 0),
        cached_input_tokens=usage.get("cached_input_tokens", 0),
        thinking_tokens=usage.get("thinking_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        latency_ms=elapsed_ms,
        spans=spans,
    )
    redactions = await tracer.record_trace(trace)

    result: dict[str, Any] = {
        "reply": final_state["final_reply"],
        "trace_id": trace.trace_id,
        "pii_redactions": str(redactions),
        "escalated": bool(final_state["escalated"]),
        "handoff_packet_id": final_state.get("handoff_packet_id"),
        "triage_intent": final_state.get("triage_intent"),
        "last_rag_status": final_state.get("last_rag_status"),
        "agent_calls_count": int(final_state["agent_calls_count"]),
        "triage_calls_count": int(final_state["triage_calls_count"]),
    }
    await queue.append_event(job.id, "final", result)
    await queue.complete_job(job.id, result=result, final_status="DONE")
    return result