"""Slice 2 & 3 LangGraph orchestration, AsyncSqliteSaver checkpointer, and turn runner."""

import json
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
from support_agent.agent.tool_registry import search_deferred_tools
from support_agent.clock import Clock
from support_agent.config import Settings
from support_agent.db.connection import format_utc
from support_agent.db.queue import Job, JobQueueRepository
from support_agent.llm.gateway import ChatMessage, LLMGateway, ToolResult
from support_agent.mcp.policy_client import PolicyToolClient
from support_agent.mcp.store_ops_client import (
    SERVER_INJECTED_PARAMS,
    StoreOpsToolClient,
)
from support_agent.observability.tracer import LocalTracer, SpanRecord, TraceRecord


def _merge_active_tools(
    current: list[str] | None,
    update: list[str] | None,
) -> list[str]:
    """Append-only deduplicating reducer keeping discovered tool names sticky per thread."""
    merged = list(current or [])
    for name in update or []:
        if name not in merged:
            merged.append(name)
    return merged


def _coerce_arguments_dict(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Accept a dict or JSON-encoded object string; reject invalid shapes cleanly."""
    if raw_args is None:
        return {}, None
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON string in arguments: {exc}"
        if isinstance(parsed, dict):
            return parsed, None
        return None, "Decoded arguments JSON must be an object."
    return None, f"Arguments must be a JSON object, got {type(raw_args).__name__}."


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
    active_tools: Annotated[list[str], _merge_active_tools]
    tool_steps: int
    retrieval_hops: int
    unresolved_loops: int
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


async def get_thread_pending_intent(
    settings: Settings,
    thread_id: str,
    *,
    checkpoints_db_path: Path | None = None,
) -> str | None:
    """Read any saved Guest pending_intent for thread_id from checkpoints.db."""
    resolved_path = checkpoints_db_path or settings.checkpoints_db_path
    if not resolved_path.exists():
        return None
    async with open_checkpointer(
        settings, checkpoints_db_path=resolved_path
    ) as checkpointer:
        saved = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
    if saved is None or not saved.checkpoint:
        return None
    channel_values = saved.checkpoint.get("channel_values") or {}
    pending = channel_values.get("pending_intent")
    if isinstance(pending, str) and pending.strip():
        return pending.strip()
    return None


def build_support_graph(
    *,
    settings: Settings,
    gateway: LLMGateway,
    policy_client: PolicyToolClient,
    core_tool_schemas: list[dict[str, Any]],
    clock: Clock,
    checkpointer: Any,
    store_ops_client: StoreOpsToolClient | None = None,
    store_ops_tool_schemas: list[dict[str, Any]] | None = None,
    db_path: Path | None = None,
) -> Any:
    """Compile the Slice 2 & 3 cyclic LangGraph state machine with frozen tool prefix."""
    active_db_path = db_path or settings.store_db_path
    frozen_tools = build_core_tool_schemas(core_tool_schemas)
    cached_store_schemas: list[dict[str, Any]] | None = (
        list(store_ops_tool_schemas) if store_ops_tool_schemas is not None else None
    )

    async def _get_deferred_schemas() -> list[dict[str, Any]]:
        nonlocal cached_store_schemas
        if store_ops_client is None:
            return []
        if cached_store_schemas is None:
            cached_store_schemas = await store_ops_client.list_tool_schemas()
        return cached_store_schemas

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
        role = state["auth_context"].get("role", "guest")
        is_auth = role != "guest" and state["auth_context"].get("customer_id") is not None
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
        role = state["auth_context"].get("role", "guest")
        is_guest = role == "guest" or state["auth_context"].get("customer_id") is None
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
                "fallback_used": getattr(response, "fallback_used", False),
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
        if (
            state["tool_steps"] >= settings.max_tool_steps
            or state.get("unresolved_loops", 0) >= settings.max_unresolved_loops
            or (has_search and state["retrieval_hops"] >= settings.rag_max_retrieval_hops)
        ):
            return "escalation_node"
        return "tool_dispatcher"

    async def tool_dispatcher_node(state: SupportAgentState) -> dict[str, Any]:
        last_msg = ChatMessage.model_validate(state["messages"][-1])
        tool_results: list[ToolResult] = []
        new_spans = list(state["turn_spans"])
        did_search = False
        last_rag_status = state.get("last_rag_status")
        existing_active = list(state.get("active_tools") or [])
        newly_loaded_tools: list[str] = []

        role = str(state["auth_context"].get("role") or "guest")
        customer_id = state["auth_context"].get("customer_id")
        store_ops_allowed = (
            role != "guest" and bool(customer_id) and store_ops_client is not None
        )

        any_succeeded = False
        any_failed = False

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
                any_succeeded = True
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
                any_succeeded = True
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
            elif tc.name == "tool_search":
                query = str(tc.arguments.get("query", ""))
                raw_ns = tc.arguments.get("namespace")
                namespace = str(raw_ns) if raw_ns is not None else None
                if not store_ops_allowed:
                    any_failed = True
                    payload = {
                        "status": "AUTH_REQUIRED",
                        "tools": [],
                        "message": (
                            "Store account tools are unavailable in Guest mode. "
                            "Ask the customer to sign in first."
                        ),
                    }
                    elapsed_ms = int((time.perf_counter() - started) * 1000)
                    new_spans.append(
                        {
                            "name": "tool.execute",
                            "status": "BLOCKED",
                            "latency_ms": elapsed_ms,
                            "attributes": {
                                "tool": "tool_search",
                                "query": query,
                                "namespace": namespace,
                                "error": "GUEST_TOOL_ISOLATION",
                            },
                        }
                    )
                else:
                    deferred_schemas = await _get_deferred_schemas()
                    matched, namespaces = search_deferred_tools(
                        deferred_schemas,
                        query,
                        namespace=namespace,
                        top_k=settings.tool_search_top_k,
                    )
                    matched_names = [s["name"] for s in matched]
                    for name in matched_names:
                        if name not in newly_loaded_tools:
                            newly_loaded_tools.append(name)
                    merged_names = _merge_active_tools(existing_active, newly_loaded_tools)
                    any_succeeded = True
                    payload = {
                        "status": "OK" if matched else "NO_MATCHING_TOOLS",
                        "query": query,
                        "namespace": namespace,
                        "available_namespaces": namespaces,
                        "matched_count": len(matched),
                        "tools": matched,
                        "active_tools": merged_names,
                    }
                    elapsed_ms = int((time.perf_counter() - started) * 1000)
                    new_spans.append(
                        {
                            "name": "tool.execute",
                            "status": "OK",
                            "latency_ms": elapsed_ms,
                            "attributes": {
                                "mcp_server": "store_ops_mcp",
                                "tool": "tool_search",
                                "query": query,
                                "namespace": namespace,
                                "matched_tools": matched_names,
                                "active_tools_after": merged_names,
                            },
                        }
                    )
            elif tc.name == "call_discovered_tool":
                target_tool = str(tc.arguments.get("tool_name", "")).strip()
                tool_args, arg_error = _coerce_arguments_dict(tc.arguments.get("arguments"))
                effective_active = set(existing_active) | set(newly_loaded_tools)

                if arg_error is not None or tool_args is None:
                    any_failed = True
                    payload = {
                        "status": "INVALID_ARGUMENTS",
                        "tool_name": target_tool,
                        "message": arg_error or "Invalid tool arguments.",
                    }
                    elapsed_ms = int((time.perf_counter() - started) * 1000)
                    new_spans.append(
                        {
                            "name": "tool.execute",
                            "status": "ERROR",
                            "latency_ms": elapsed_ms,
                            "attributes": {
                                "mcp_server": "store_ops_mcp",
                                "tool": target_tool,
                                "error": "INVALID_ARGUMENTS",
                            },
                        }
                    )
                else:
                    idor_override_attempt = any(
                        k in SERVER_INJECTED_PARAMS for k in tool_args
                    )
                    sanitized_args = {
                        k: v
                        for k, v in tool_args.items()
                        if k not in SERVER_INJECTED_PARAMS
                    }

                    if not store_ops_allowed or store_ops_client is None:
                        any_failed = True
                        payload = {
                            "status": "AUTH_REQUIRED",
                            "tool_name": target_tool,
                            "message": (
                                "Account operations require signing in to your "
                                "VoltCraft Electronics account."
                            ),
                        }
                        elapsed_ms = int((time.perf_counter() - started) * 1000)
                        new_spans.append(
                            {
                                "name": "tool.execute",
                                "status": "BLOCKED",
                                "latency_ms": elapsed_ms,
                                "attributes": {
                                    "tool": target_tool,
                                    "error": "GUEST_TOOL_ISOLATION",
                                    "security.idor_param_override_attempt": (
                                        idor_override_attempt
                                    ),
                                },
                            }
                        )
                    elif target_tool not in effective_active:
                        any_failed = True
                        payload = {
                            "status": "TOOL_NOT_LOADED",
                            "tool_name": target_tool,
                            "message": (
                                f"Tool '{target_tool}' is not loaded. "
                                "Call tool_search first to load its schema."
                            ),
                        }
                        elapsed_ms = int((time.perf_counter() - started) * 1000)
                        new_spans.append(
                            {
                                "name": "tool.execute",
                                "status": "ERROR",
                                "latency_ms": elapsed_ms,
                                "attributes": {
                                    "mcp_server": "store_ops_mcp",
                                    "tool": target_tool,
                                    "error": "TOOL_NOT_LOADED",
                                },
                            }
                        )
                    else:
                        deferred_schemas = await _get_deferred_schemas()
                        allowed_names = {s["name"] for s in deferred_schemas}
                        if target_tool not in allowed_names:
                            any_failed = True
                            payload = {
                                "status": "UNKNOWN_TOOL",
                                "tool_name": target_tool,
                                "message": (
                                    f"Tool '{target_tool}' is not an available "
                                    "read-only store tool."
                                ),
                            }
                            elapsed_ms = int((time.perf_counter() - started) * 1000)
                            new_spans.append(
                                {
                                    "name": "tool.execute",
                                    "status": "ERROR",
                                    "latency_ms": elapsed_ms,
                                    "attributes": {
                                        "mcp_server": "store_ops_mcp",
                                        "tool": target_tool,
                                        "error": "UNKNOWN_TOOL",
                                    },
                                }
                            )
                        else:
                            try:
                                payload = await store_ops_client.call_tool(
                                    target_tool,
                                    customer_id=str(customer_id),
                                    arguments=sanitized_args,
                                    as_of_utc=format_utc(clock.now()),
                                )
                                elapsed_ms = int((time.perf_counter() - started) * 1000)
                                any_succeeded = True
                                new_spans.append(
                                    {
                                        "name": "tool.execute",
                                        "status": "OK",
                                        "latency_ms": elapsed_ms,
                                        "attributes": {
                                            "mcp_server": "store_ops_mcp",
                                            "tool": target_tool,
                                            "sanitized_args": sanitized_args,
                                            "result_status": payload.get("status"),
                                            "security.idor_param_override_attempt": (
                                                idor_override_attempt
                                            ),
                                        },
                                    }
                                )
                            except Exception as exc:
                                elapsed_ms = int((time.perf_counter() - started) * 1000)
                                any_failed = True
                                payload = {
                                    "status": "TOOL_EXECUTION_ERROR",
                                    "tool_name": target_tool,
                                    "message": str(exc),
                                }
                                new_spans.append(
                                    {
                                        "name": "tool.execute",
                                        "status": "ERROR",
                                        "latency_ms": elapsed_ms,
                                        "attributes": {
                                            "mcp_server": "store_ops_mcp",
                                            "tool": target_tool,
                                            "sanitized_args": sanitized_args,
                                            "error": type(exc).__name__,
                                            "security.idor_param_override_attempt": (
                                                idor_override_attempt
                                            ),
                                        },
                                    }
                                )
            else:
                any_failed = True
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

        next_unresolved = (
            0
            if any_succeeded
            else (
                state.get("unresolved_loops", 0) + 1
                if any_failed
                else state.get("unresolved_loops", 0)
            )
        )
        tool_msg = ChatMessage(role="tool", tool_results=tool_results).model_dump()
        return {
            "messages": [tool_msg],
            "active_tools": newly_loaded_tools,
            "tool_steps": state["tool_steps"] + len(last_msg.tool_calls),
            "retrieval_hops": state["retrieval_hops"] + (1 if did_search else 0),
            "unresolved_loops": next_unresolved,
            "last_rag_status": last_rag_status,
            "turn_spans": new_spans,
        }

    async def escalation_node(state: SupportAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        if state.get("escalation_reason"):
            reason = str(state["escalation_reason"])
        elif state.get("unresolved_loops", 0) >= settings.max_unresolved_loops:
            reason = "UNRESOLVED_LOOP_BUDGET_EXCEEDED"
        elif state["retrieval_hops"] >= settings.rag_max_retrieval_hops:
            reason = "RETRIEVAL_BUDGET_EXCEEDED"
        else:
            reason = "STEP_BUDGET_EXCEEDED"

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
    clock: Clock | None = None,
    env: str = "runtime",
) -> dict[str, Any]:
    """Execute one queued chat turn through LangGraph, SSE events, and LocalTracer."""
    started = time.perf_counter()
    resume_pending_intent = bool(job.payload.get("resume_pending_intent", False))
    user_message = str(job.payload.get("message", "")).strip()

    if resume_pending_intent:
        saved_state = await graph.aget_state(
            {"configurable": {"thread_id": job.thread_id}}
        )
        saved_intent = (
            (saved_state.values or {}).get("pending_intent") if saved_state else None
        )
        if not user_message and isinstance(saved_intent, str):
            user_message = saved_intent.strip()
        if not user_message:
            raise ValueError(
                f"No pending_intent found on thread '{job.thread_id}' to resume."
            )
        base_agent_text = (
            "I have signed in to my account. Please proceed with my saved request: "
            f"{user_message}"
        )
        status_msg = "Signed in. Resuming your saved request..."
    else:
        base_agent_text = user_message
        status_msg = "Analyzing request and checking store policies..."

    # Append YYYY-MM-DD at the tail of authenticated user turns (never in frozen system prompt)
    is_authenticated = job.role != "guest" and job.customer_id is not None
    if is_authenticated and clock is not None:
        session_date = clock.now().date().isoformat()
        agent_user_text = f"{base_agent_text}\n\n[Session date: {session_date}]"
    else:
        agent_user_text = base_agent_text

    await queue.append_event(
        job.id,
        "status",
        {"status": "RUNNING", "message": status_msg},
    )

    initial_input: dict[str, Any] = {
        "thread_id": job.thread_id,
        "job_id": job.id,
        "auth_context": {"role": job.role, "customer_id": job.customer_id},
        "messages": [ChatMessage(role="user", text=agent_user_text).model_dump()],
        "user_message": user_message,
        "triage_intent": None,
        "final_reply": "",
        "escalated": False,
        "handoff_packet_id": None,
        "escalation_reason": None,
        "escalation_summary": None,
        "active_tools": [],
        "tool_steps": 0,
        "retrieval_hops": 0,
        "unresolved_loops": 0,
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
    # Clear consumed/superseded pending_intent once the session is authenticated
    if is_authenticated or resume_pending_intent:
        initial_input["pending_intent"] = None

    final_state = await graph.ainvoke(
        initial_input,
        config={"configurable": {"thread_id": job.thread_id}},
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    agent_models = [
        str(s["attributes"].get("gen_ai.request.model"))
        for s in final_state["turn_spans"]
        if s["name"] == "llm.agent" and s["attributes"].get("gen_ai.request.model")
    ]
    if agent_models:
        model_primary = agent_models[-1]
    elif final_state["agent_calls_count"] > 0:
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
        "pending_intent": final_state.get("pending_intent"),
        "resumed_from_login": resume_pending_intent,
        "active_tools": list(final_state.get("active_tools") or []),
        "agent_calls_count": int(final_state["agent_calls_count"]),
        "triage_calls_count": int(final_state["triage_calls_count"]),
    }
    await queue.append_event(job.id, "final", result)
    await queue.complete_job(job.id, result=result, final_status="DONE")
    return result