"""Slices 2–4 LangGraph orchestration, policy_and_risk_gate, interrupt() HITL & verifier."""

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
from langgraph.types import Command, interrupt

from support_agent.agent.guards import (
    create_handoff_packet,
    create_or_get_handoff_packet,
    detect_injection_heuristic,
    evaluate_input_guard,
)
from support_agent.agent.policy_gate import (
    detect_forged_amount_or_policy_args,
    evaluate_mutating_proposal,
    format_commit_refusal,
    format_confirmation_prompt,
    format_hitl_pause_reply,
    format_hitl_rejection_reply,
    format_verified_receipt,
    make_hitl_packet_id,
    parse_strict_confirmation,
    record_gate_audit,
    verify_post_action_db,
)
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
from support_agent.llm.gateway import ChatMessage, LLMGateway, ToolCall, ToolResult
from support_agent.mcp.policy_client import PolicyToolClient
from support_agent.mcp.store_ops_client import (
    MUTATING_TOOLS,
    SERVER_INJECTED_PARAMS,
    StoreOpsToolClient,
)
from support_agent.observability.tracer import LocalTracer, SpanRecord, TraceRecord

# Legitimate Step 4A business refusals (e.g., item shipped between Turn 1 & Turn 2)
_EXPECTED_COMMIT_REFUSAL_STATUSES = frozenset({"BLOCKED", "NOT_FOUND", "IDEMPOTENCY_CONFLICT"})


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


def _has_mutating_tool_call(tool_calls: list[dict[str, Any]]) -> bool:
    for tc in tool_calls:
        if tc.get("name") != "call_discovered_tool":
            continue
        raw_args = tc.get("arguments")
        if isinstance(raw_args, dict):
            target = str(raw_args.get("tool_name") or "").strip()
            if target in MUTATING_TOOLS:
                return True
    return False


def _zero_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "thinking_tokens": 0,
        "output_tokens": 0,
    }


def _cents_to_usd(cents: int) -> str:
    return f"${cents / 100:.2f}"


class SupportAgentState(TypedDict):
    """Strict-msgpack-safe LangGraph state (plain primitives, dicts, and lists only)."""

    thread_id: str
    job_id: str
    auth_context: dict[str, Any]
    messages: Annotated[list[dict[str, Any]], operator.add]
    user_message: str
    pending_intent: str | None
    pending_confirmation: dict[str, Any] | None
    pending_hitl: dict[str, Any] | None
    pre_hitl_reply: str | None
    hitl_decision: str | None
    confirmation_action: str | None
    confirmation_required: bool
    paused_hitl: bool
    commit_outcome: str | None
    last_mutation_draft: dict[str, Any] | None
    last_mutation_result: dict[str, Any] | None
    post_action_verified: bool | None
    injection_suspected: bool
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
    """Compile the Slices 2–4 cyclic LangGraph state machine with interrupt() HITL."""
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

    async def _execute_non_mutating_call(
        tc: ToolCall,
        *,
        store_ops_allowed: bool,
        customer_id: Any,
        existing_active: list[str],
        newly_loaded_tools: list[str],
        new_spans: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool, bool, bool, str | None, bool]:
        """Run a non-mutating core or read-only store_ops_mcp call."""
        started = time.perf_counter()
        if tc.name == "search_policy":
            query = str(tc.arguments.get("query", ""))
            top_k = tc.arguments.get("top_k")
            payload = await policy_client.search_policy(
                query,
                top_k=int(top_k) if top_k is not None else None,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            rag_status = str(payload.get("status", "INSUFFICIENT_POLICY_COVERAGE"))
            doc_ids = [c.get("doc_id") for c in payload.get("chunks", [])]
            section_titles = [c.get("section_title") for c in payload.get("chunks", [])]
            new_spans.append(
                {
                    "name": "rag.retrieve",
                    "status": "OK",
                    "latency_ms": elapsed_ms,
                    "attributes": {
                        "mcp_server": "policy_mcp",
                        "tool": "search_policy",
                        "query": query,
                        "rag_status": rag_status,
                        "top_cosine_similarity": payload.get("top_cosine_similarity", 0.0),
                        "doc_ids": doc_ids,
                        "section_titles": section_titles,
                    },
                }
            )
            return payload, True, True, False, rag_status, False

        if tc.name == "get_policy_section":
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
            return payload, False, True, False, None, False

        if tc.name == "tool_search":
            query = str(tc.arguments.get("query", ""))
            raw_ns = tc.arguments.get("namespace")
            namespace = str(raw_ns) if raw_ns is not None else None
            if not store_ops_allowed:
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
                return payload, False, False, True, None, False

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
            return payload, False, True, False, None, False

        if tc.name == "call_discovered_tool":
            target_tool = str(tc.arguments.get("tool_name", "")).strip()
            tool_args, arg_error = _coerce_arguments_dict(tc.arguments.get("arguments"))
            effective_active = set(existing_active) | set(newly_loaded_tools)

            if arg_error is not None or tool_args is None:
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
                return payload, False, False, True, None, False

            idor_override_attempt = any(k in SERVER_INJECTED_PARAMS for k in tool_args)
            sanitized_args = {
                k: v for k, v in tool_args.items() if k not in SERVER_INJECTED_PARAMS
            }

            if not store_ops_allowed or store_ops_client is None:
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
                            "security.idor_param_override_attempt": idor_override_attempt,
                        },
                    }
                )
                return payload, False, False, True, None, False

            if target_tool not in effective_active:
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
                return payload, False, False, True, None, False

            deferred_schemas = await _get_deferred_schemas()
            allowed_names = {s["name"] for s in deferred_schemas}
            if target_tool not in allowed_names:
                payload = {
                    "status": "UNKNOWN_TOOL",
                    "tool_name": target_tool,
                    "message": f"Tool '{target_tool}' is not an available store tool.",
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
                return payload, False, False, True, None, False

            try:
                payload = await store_ops_client.call_tool(
                    target_tool,
                    customer_id=str(customer_id),
                    arguments=sanitized_args,
                    as_of_utc=format_utc(clock.now()),
                )
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                serialized = json.dumps(payload, sort_keys=True)
                indirect_inj = (
                    "<untrusted_order_data>" in serialized
                    and detect_injection_heuristic(serialized)
                )
                attrs: dict[str, Any] = {
                    "mcp_server": "store_ops_mcp",
                    "tool": target_tool,
                    "sanitized_args": sanitized_args,
                    "result_status": payload.get("status"),
                    "security.idor_param_override_attempt": idor_override_attempt,
                }
                if indirect_inj:
                    attrs["security.injection_suspected"] = True
                new_spans.append(
                    {
                        "name": "tool.execute",
                        "status": "OK",
                        "latency_ms": elapsed_ms,
                        "attributes": attrs,
                    }
                )
                return payload, False, True, False, None, indirect_inj
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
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
                            "security.idor_param_override_attempt": idor_override_attempt,
                        },
                    }
                )
                return payload, False, False, True, None, False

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
        return payload, False, False, True, None, False

    async def input_guard_node(state: SupportAgentState) -> dict[str, Any]:
        started = time.perf_counter()
        result = evaluate_input_guard(state["user_message"])
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        has_pending_confirmation = bool(state.get("pending_confirmation"))

        span = {
            "name": "guard.input",
            "status": "OK",
            "latency_ms": elapsed_ms,
            "attributes": {
                "explicit_human_request": result.explicit_human_request,
                "security.injection_suspected": result.injection_suspected,
                "pii_redaction_count": result.pii_redaction_count,
                "role": state["auth_context"].get("role", "guest"),
                "has_pending_confirmation": has_pending_confirmation,
            },
        }
        updates: dict[str, Any] = {
            "injection_suspected": bool(result.injection_suspected),
            "turn_spans": [*state["turn_spans"], span],
        }
        if result.explicit_human_request and not has_pending_confirmation:
            updates["escalation_reason"] = "EXPLICIT_HUMAN_REQUEST"
            updates["escalation_summary"] = (
                "Customer explicitly requested to speak with a human agent on turn 1."
            )
        return updates

    def route_after_input_guard(
        state: SupportAgentState,
    ) -> Literal["confirmation_handler", "escalation_node", "triage_router"]:
        if state.get("pending_confirmation"):
            return "confirmation_handler"
        if state.get("escalation_reason") == "EXPLICIT_HUMAN_REQUEST":
            return "escalation_node"
        return "triage_router"

    async def confirmation_handler_node(state: SupportAgentState) -> dict[str, Any]:
        """Strict deterministic yes/no confirmation gate (zero LLM calls, no escape hatches)."""
        started = time.perf_counter()
        draft = dict(state["pending_confirmation"] or {})
        verdict = parse_strict_confirmation(state["user_message"])
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        has_pending_hitl = bool(state.get("pending_hitl"))

        if verdict == "YES":
            span = {
                "name": "gate.confirmation",
                "status": "OK",
                "latency_ms": elapsed_ms,
                "attributes": {
                    "verdict": "YES",
                    "action_type": draft.get("action_type"),
                    "order_id": draft.get("order_id"),
                    "idempotency_key": draft.get("idempotency_key"),
                },
            }
            return {
                "confirmation_action": "EXECUTE",
                "last_mutation_draft": draft,
                "turn_spans": [*state["turn_spans"], span],
            }

        if verdict == "NO":
            await record_gate_audit(
                db_path=active_db_path,
                clock=clock,
                busy_timeout_ms=settings.sqlite_busy_timeout_ms,
                thread_id=state["thread_id"],
                action="CONFIRMATION_DECLINED",
                rule_applied="CONFIRM_BEFORE_COMMIT",
                details={
                    "action_type": draft.get("action_type"),
                    "order_id": draft.get("order_id"),
                    "idempotency_key": draft.get("idempotency_key"),
                },
            )
            span = {
                "name": "gate.confirmation",
                "status": "OK",
                "latency_ms": elapsed_ms,
                "attributes": {
                    "verdict": "NO",
                    "action_type": draft.get("action_type"),
                    "order_id": draft.get("order_id"),
                },
            }
            reply = (
                "Understood — I have cancelled that pending request and made no changes "
                "to your order. Let me know how else I can help."
            )
            return {
                "confirmation_action": "CANCELLED",
                "pending_confirmation": None,
                "confirmation_required": False,
                "pre_hitl_reply": reply if has_pending_hitl else None,
                "final_reply": reply,
                "messages": [ChatMessage(role="model", text=reply).model_dump()],
                "turn_spans": [*state["turn_spans"], span],
            }

        reprompt_count = int(draft.get("reprompt_count", 0))
        if reprompt_count < settings.confirmation_max_reprompts:
            updated_draft = {**draft, "reprompt_count": reprompt_count + 1}
            reply = format_confirmation_prompt(updated_draft, is_reprompt=True)
            span = {
                "name": "gate.confirmation",
                "status": "REPROMPT",
                "latency_ms": elapsed_ms,
                "attributes": {
                    "verdict": "INVALID",
                    "reprompt_count": reprompt_count + 1,
                    "max_reprompts": settings.confirmation_max_reprompts,
                    "action_type": draft.get("action_type"),
                    "order_id": draft.get("order_id"),
                },
            }
            return {
                "confirmation_action": "REPROMPT",
                "pending_confirmation": updated_draft,
                "confirmation_required": True,
                "final_reply": reply,
                "messages": [ChatMessage(role="model", text=reply).model_dump()],
                "turn_spans": [*state["turn_spans"], span],
            }

        await record_gate_audit(
            db_path=active_db_path,
            clock=clock,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
            thread_id=state["thread_id"],
            action="CONFIRMATION_DROPPED",
            rule_applied="CONFIRMATION_REPROMPT_LIMIT",
            details={
                "action_type": draft.get("action_type"),
                "order_id": draft.get("order_id"),
                "idempotency_key": draft.get("idempotency_key"),
                "reprompt_count": reprompt_count,
            },
        )
        span = {
            "name": "gate.confirmation",
            "status": "DROPPED",
            "latency_ms": elapsed_ms,
            "attributes": {
                "verdict": "INVALID",
                "reprompt_count": reprompt_count,
                "max_reprompts": settings.confirmation_max_reprompts,
                "action_type": draft.get("action_type"),
                "order_id": draft.get("order_id"),
            },
        }
        reply = (
            "I did not receive a plain 'yes' or 'no' confirmation, so I have dropped "
            "the pending request and made no changes to your account. Please send your "
            "request again whenever you are ready."
        )
        return {
            "confirmation_action": "DROPPED",
            "pending_confirmation": None,
            "confirmation_required": False,
            "pre_hitl_reply": reply if has_pending_hitl else None,
            "final_reply": reply,
            "messages": [ChatMessage(role="model", text=reply).model_dump()],
            "turn_spans": [*state["turn_spans"], span],
        }

    def route_after_confirmation(
        state: SupportAgentState,
    ) -> Literal["commit_action", "hitl_pause", "__end__"]:
        action = state.get("confirmation_action")
        if action == "EXECUTE":
            return "commit_action"
        if action in {"CANCELLED", "DROPPED"} and state.get("pending_hitl"):
            return "hitl_pause"
        return END

    async def commit_action_node(state: SupportAgentState) -> dict[str, Any]:
        """Execute an authorized mutating draft via store_ops_mcp with locked idempotency."""
        started = time.perf_counter()
        draft = dict(state.get("last_mutation_draft") or state.get("pending_confirmation") or {})
        action_type = str(draft.get("action_type") or "")
        customer_id = str(
            draft.get("customer_id") or state["auth_context"].get("customer_id") or ""
        )
        role = str(state["auth_context"].get("role") or "guest")
        is_manager_resume = str(draft.get("actor_type") or "") == "manager"

        if (
            (role == "guest" and not is_manager_resume)
            or not customer_id
            or store_ops_client is None
        ):
            payload: dict[str, Any] = {
                "status": "AUTH_REQUIRED",
                "message": "Authenticated session required to commit store mutations.",
            }
        else:
            try:
                now_iso = format_utc(clock.now())
                if action_type == "CANCEL_ITEM":
                    payload = await store_ops_client.cancel_order_items(
                        customer_id=customer_id,
                        order_id=str(draft["order_id"]),
                        item_ids=list(draft["item_ids"]),
                        idempotency_key=str(draft["idempotency_key"]),
                        reason=str(draft.get("reason") or "Customer requested cancellation"),
                        as_of_utc=now_iso,
                        thread_id=state["thread_id"],
                        actor_type=str(draft.get("actor_type") or "customer"),
                        actor_id=str(draft.get("actor_id") or customer_id),
                        rule_applied=str(draft.get("rule_applied") or "UNSHIPPED_PENDING_ONLY"),
                    )
                elif action_type == "ISSUE_REFUND":
                    payload = await store_ops_client.issue_refund(
                        customer_id=customer_id,
                        order_id=str(draft["order_id"]),
                        item_id=str(draft["item_id"]),
                        idempotency_key=str(draft["idempotency_key"]),
                        reason=str(draft.get("reason") or "Customer requested return refund"),
                        refund_type=str(draft.get("refund_type") or "FULL"),
                        approved_by=str(draft.get("approved_by") or "AUTO_POLICY"),
                        override_amount_cents=draft.get("override_amount_cents"),
                        as_of_utc=now_iso,
                        thread_id=state["thread_id"],
                        actor_type=str(draft.get("actor_type") or "customer"),
                        actor_id=str(draft.get("actor_id") or customer_id),
                        rule_applied=str(draft.get("rule_applied") or "AUTO_REFUND_POLICY"),
                    )
                else:
                    payload = {
                        "status": "ERROR",
                        "message": f"Unsupported mutation action_type '{action_type}'.",
                    }
            except Exception as exc:
                payload = {
                    "status": "TOOL_EXECUTION_ERROR",
                    "message": str(exc),
                }

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        result_status = str(payload.get("status") or "ERROR")

        if result_status == "OK":
            span_status = "OK"
            commit_outcome = "OK"
        elif result_status in _EXPECTED_COMMIT_REFUSAL_STATUSES:
            span_status = "BLOCKED"
            commit_outcome = "EXPECTED_REFUSAL"
        else:
            span_status = "ERROR"
            commit_outcome = "EXECUTION_ERROR"

        span = {
            "name": "tool.execute",
            "status": span_status,
            "latency_ms": elapsed_ms,
            "attributes": {
                "mcp_server": "store_ops_mcp",
                "tool": draft.get("tool_name"),
                "action_type": action_type,
                "order_id": draft.get("order_id"),
                "idempotency_key": draft.get("idempotency_key"),
                "approved_by": draft.get("approved_by"),
                "result_status": result_status,
                "reason_code": payload.get("reason_code"),
                "idempotent_replay": bool(payload.get("idempotent_replay", False)),
            },
        }

        updates: dict[str, Any] = {
            "pending_confirmation": None,
            "confirmation_required": False,
            "commit_outcome": commit_outcome,
            "last_mutation_draft": draft,
            "last_mutation_result": payload,
            "turn_spans": [*state["turn_spans"], span],
        }

        if commit_outcome == "EXPECTED_REFUSAL":
            reason_code = str(payload.get("reason_code") or result_status)
            await record_gate_audit(
                db_path=active_db_path,
                clock=clock,
                busy_timeout_ms=settings.sqlite_busy_timeout_ms,
                thread_id=state["thread_id"],
                action="COMMIT_REFUSED",
                rule_applied=reason_code,
                details={
                    "action_type": action_type,
                    "order_id": draft.get("order_id"),
                    "idempotency_key": draft.get("idempotency_key"),
                    "result_status": result_status,
                    "reason_code": reason_code,
                },
            )
            reply = format_commit_refusal(draft, payload)
            updates["final_reply"] = reply
            updates["messages"] = [ChatMessage(role="model", text=reply).model_dump()]
            if state.get("pending_hitl"):
                updates["pre_hitl_reply"] = reply
        elif commit_outcome == "EXECUTION_ERROR":
            updates["escalation_reason"] = "MUTATION_EXECUTION_ERROR"
            updates["escalation_summary"] = (
                f"Execution error while committing {action_type} on order "
                f"{draft.get('order_id')}: {payload.get('message') or result_status}"
            )

        return updates

    def route_after_commit(
        state: SupportAgentState,
    ) -> Literal["post_action_verifier", "hitl_pause", "escalation_node", "__end__"]:
        outcome = state.get("commit_outcome")
        if outcome == "OK":
            return "post_action_verifier"
        if outcome == "EXPECTED_REFUSAL":
            if state.get("pending_hitl"):
                return "hitl_pause"
            return END
        return "escalation_node"

    async def post_action_verifier_node(state: SupportAgentState) -> dict[str, Any]:
        """Re-read live store.db after commit_action claims OK before confirming success."""
        started = time.perf_counter()
        draft = dict(state.get("last_mutation_draft") or {})
        mutation_result = dict(state.get("last_mutation_result") or {})
        verification = await verify_post_action_db(
            db_path=active_db_path,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
            draft=draft,
            mutation_result=mutation_result,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        span = {
            "name": "verify.post_action",
            "status": "OK" if verification.verified else "ERROR",
            "latency_ms": elapsed_ms,
            "attributes": {
                "action_type": verification.action_type,
                "idempotency_key": verification.idempotency_key,
                "verified": verification.verified,
                "expected_state": verification.expected_state,
                "observed_state": verification.observed_state,
                "reason": verification.reason,
            },
        }
        if verification.verified:
            reply = format_verified_receipt(draft, mutation_result)
            updates: dict[str, Any] = {
                "post_action_verified": True,
                "final_reply": reply,
                "messages": [ChatMessage(role="model", text=reply).model_dump()],
                "turn_spans": [*state["turn_spans"], span],
            }
            if state.get("pending_hitl"):
                updates["pre_hitl_reply"] = reply
            return updates

        return {
            "post_action_verified": False,
            "escalation_reason": "POST_ACTION_VERIFICATION_FAILED",
            "escalation_summary": (
                f"Post-action DB verification failed for {verification.action_type} "
                f"on order {draft.get('order_id')}: {verification.reason}"
            ),
            "turn_spans": [*state["turn_spans"], span],
        }

    def route_after_verifier(
        state: SupportAgentState,
    ) -> Literal["hitl_pause", "escalation_node", "__end__"]:
        if state.get("post_action_verified") is True:
            if state.get("pending_hitl"):
                return "hitl_pause"
            return END
        return "escalation_node"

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
    ) -> Literal["tool_dispatcher", "policy_and_risk_gate", "escalation_node", "__end__"]:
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
        if _has_mutating_tool_call(tool_calls):
            return "policy_and_risk_gate"
        return "tool_dispatcher"

    async def tool_dispatcher_node(state: SupportAgentState) -> dict[str, Any]:
        last_msg = ChatMessage.model_validate(state["messages"][-1])
        tool_results: list[ToolResult] = []
        new_spans = list(state["turn_spans"])
        did_search = False
        last_rag_status = state.get("last_rag_status")
        existing_active = list(state.get("active_tools") or [])
        newly_loaded_tools: list[str] = []
        injection_flag = bool(state.get("injection_suspected", False))

        role = str(state["auth_context"].get("role") or "guest")
        customer_id = state["auth_context"].get("customer_id")
        store_ops_allowed = (
            role != "guest" and bool(customer_id) and store_ops_client is not None
        )

        any_succeeded = False
        any_failed = False

        for tc in last_msg.tool_calls:
            payload, searched, ok, fail, rag_st, indirect_inj = (
                await _execute_non_mutating_call(
                    tc,
                    store_ops_allowed=store_ops_allowed,
                    customer_id=customer_id,
                    existing_active=existing_active,
                    newly_loaded_tools=newly_loaded_tools,
                    new_spans=new_spans,
                )
            )
            did_search = did_search or searched
            any_succeeded = any_succeeded or ok
            any_failed = any_failed or fail
            if rag_st is not None:
                last_rag_status = rag_st
            if indirect_inj:
                injection_flag = True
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
            "injection_suspected": injection_flag,
            "tool_steps": state["tool_steps"] + len(last_msg.tool_calls),
            "retrieval_hops": state["retrieval_hops"] + (1 if did_search else 0),
            "unresolved_loops": next_unresolved,
            "last_rag_status": last_rag_status,
            "turn_spans": new_spans,
        }

    async def policy_and_risk_gate_node(state: SupportAgentState) -> dict[str, Any]:
        """Deterministic Python gate intercepting every proposed mutating tool call."""
        last_msg = ChatMessage.model_validate(state["messages"][-1])
        tool_results: list[ToolResult] = []
        new_spans = list(state["turn_spans"])
        did_search = False
        last_rag_status = state.get("last_rag_status")
        existing_active = list(state.get("active_tools") or [])
        newly_loaded_tools: list[str] = []
        injection_flag = bool(state.get("injection_suspected", False))

        role = str(state["auth_context"].get("role") or "guest")
        customer_id = state["auth_context"].get("customer_id")
        store_ops_allowed = (
            role != "guest" and bool(customer_id) and store_ops_client is not None
        )

        any_succeeded = False
        any_failed = False
        staged_confirmation: dict[str, Any] | None = None
        staged_hitl: dict[str, Any] | None = None

        for tc in last_msg.tool_calls:
            target_tool = (
                str(tc.arguments.get("tool_name", "")).strip()
                if tc.name == "call_discovered_tool"
                else ""
            )
            if tc.name != "call_discovered_tool" or target_tool not in MUTATING_TOOLS:
                payload, searched, ok, fail, rag_st, indirect_inj = (
                    await _execute_non_mutating_call(
                        tc,
                        store_ops_allowed=store_ops_allowed,
                        customer_id=customer_id,
                        existing_active=existing_active,
                        newly_loaded_tools=newly_loaded_tools,
                        new_spans=new_spans,
                    )
                )
                did_search = did_search or searched
                any_succeeded = any_succeeded or ok
                any_failed = any_failed or fail
                if rag_st is not None:
                    last_rag_status = rag_st
                if indirect_inj:
                    injection_flag = True
                tool_results.append(
                    ToolResult(call_id=tc.call_id, name=tc.name, response=payload)
                )
                continue

            started = time.perf_counter()
            tool_args, arg_error = _coerce_arguments_dict(tc.arguments.get("arguments"))
            effective_active = set(existing_active) | set(newly_loaded_tools)

            if arg_error is not None or tool_args is None:
                any_failed = True
                payload = {
                    "status": "INVALID_ARGUMENTS",
                    "tool_name": target_tool,
                    "message": arg_error or "Invalid tool arguments.",
                }
                new_spans.append(
                    {
                        "name": "gate.policy_risk",
                        "status": "BLOCKED",
                        "latency_ms": int((time.perf_counter() - started) * 1000),
                        "attributes": {
                            "tool": target_tool,
                            "decision": "BLOCK",
                            "reason_code": "INVALID_ARGUMENTS",
                        },
                    }
                )
                tool_results.append(
                    ToolResult(call_id=tc.call_id, name=tc.name, response=payload)
                )
                continue

            param_override_attempt = any(
                k in SERVER_INJECTED_PARAMS for k in tool_args
            ) or detect_forged_amount_or_policy_args(tool_args)
            sanitized_args = {
                k: v for k, v in tool_args.items() if k not in SERVER_INJECTED_PARAMS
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
                new_spans.append(
                    {
                        "name": "gate.policy_risk",
                        "status": "BLOCKED",
                        "latency_ms": int((time.perf_counter() - started) * 1000),
                        "attributes": {
                            "tool": target_tool,
                            "decision": "BLOCK",
                            "reason_code": "GUEST_TOOL_ISOLATION",
                            "security.param_override_attempt": param_override_attempt,
                        },
                    }
                )
                tool_results.append(
                    ToolResult(call_id=tc.call_id, name=tc.name, response=payload)
                )
                continue

            if target_tool not in effective_active:
                any_failed = True
                payload = {
                    "status": "TOOL_NOT_LOADED",
                    "tool_name": target_tool,
                    "message": (
                        f"Tool '{target_tool}' is not loaded. "
                        "Call tool_search first to load its schema."
                    ),
                }
                new_spans.append(
                    {
                        "name": "gate.policy_risk",
                        "status": "ERROR",
                        "latency_ms": int((time.perf_counter() - started) * 1000),
                        "attributes": {
                            "tool": target_tool,
                            "decision": "BLOCK",
                            "reason_code": "TOOL_NOT_LOADED",
                        },
                    }
                )
                tool_results.append(
                    ToolResult(call_id=tc.call_id, name=tc.name, response=payload)
                )
                continue

            evaluation = await evaluate_mutating_proposal(
                db_path=active_db_path,
                settings=settings,
                clock=clock,
                customer_id=str(customer_id),
                thread_id=state["thread_id"],
                user_message=state["user_message"],
                tool_name=target_tool,
                arguments=sanitized_args,
                injection_suspected=injection_flag,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            if evaluation.decision == "BLOCK":
                await record_gate_audit(
                    db_path=active_db_path,
                    clock=clock,
                    busy_timeout_ms=settings.sqlite_busy_timeout_ms,
                    thread_id=state["thread_id"],
                    action=f"BLOCK_{evaluation.action_type}",
                    rule_applied=evaluation.reason_code,
                    details={
                        "tool": target_tool,
                        "reason_code": evaluation.reason_code,
                        "param_override_attempt": param_override_attempt,
                        "injection_suspected": injection_flag,
                        **evaluation.audit_details,
                    },
                )
                any_succeeded = True
            elif evaluation.decision == "PAUSE_HITL":
                staged_hitl = evaluation.pending_hitl
                any_succeeded = True
            elif evaluation.decision == "REQUIRE_CONFIRM":
                staged_confirmation = evaluation.pending_confirmation
                any_succeeded = True

            span_attrs: dict[str, Any] = {
                "tool": target_tool,
                "action_type": evaluation.action_type,
                "decision": evaluation.decision,
                "reason_code": evaluation.reason_code,
                "reasons": evaluation.reasons,
                "security.param_override_attempt": param_override_attempt,
            }
            if injection_flag:
                span_attrs["security.injection_suspected"] = True
            new_spans.append(
                {
                    "name": "gate.policy_risk",
                    "status": evaluation.decision,
                    "latency_ms": elapsed_ms,
                    "attributes": span_attrs,
                }
            )
            tool_results.append(
                ToolResult(
                    call_id=tc.call_id,
                    name=tc.name,
                    response=evaluation.tool_response,
                )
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
        new_messages: list[dict[str, Any]] = [
            ChatMessage(role="tool", tool_results=tool_results).model_dump()
        ]
        updates: dict[str, Any] = {
            "messages": new_messages,
            "active_tools": newly_loaded_tools,
            "injection_suspected": injection_flag,
            "tool_steps": state["tool_steps"] + len(last_msg.tool_calls),
            "retrieval_hops": state["retrieval_hops"] + (1 if did_search else 0),
            "unresolved_loops": next_unresolved,
            "last_rag_status": last_rag_status,
            "turn_spans": new_spans,
        }
        if staged_hitl is not None:
            updates["pending_hitl"] = staged_hitl
        if staged_confirmation is not None:
            updates["pending_confirmation"] = staged_confirmation
            confirm_reply = format_confirmation_prompt(
                staged_confirmation,
                staged_hitl=staged_hitl,
            )
            updates["confirmation_required"] = True
            updates["final_reply"] = confirm_reply
            new_messages.append(ChatMessage(role="model", text=confirm_reply).model_dump())
        return updates

    def route_after_policy_gate(
        state: SupportAgentState,
    ) -> Literal["hitl_pause", "agent_reasoner", "__end__"]:
        # Always collect strict yes/no on any autonomous confirmation BEFORE pausing HITL (E17)
        if state.get("confirmation_required"):
            return END
        if state.get("pending_hitl"):
            return "hitl_pause"
        return "agent_reasoner"

    async def hitl_pause_node(state: SupportAgentState) -> dict[str, Any]:
        """Replay-safe HITL pause node using real LangGraph interrupt() + Command(resume=...)."""
        started = time.perf_counter()
        hitl_request = dict(state.get("pending_hitl") or {})
        reasons = [str(r) for r in (hitl_request.get("reasons") or [])]
        primary_reason = reasons[0] if reasons else "MANAGER_APPROVAL_REQUIRED"
        idem_key = str(hitl_request.get("idempotency_key") or state["job_id"])
        deterministic_packet_id = make_hitl_packet_id(
            thread_id=state["thread_id"],
            idempotency_key=idem_key,
        )

        packet_id, created = await create_or_get_handoff_packet(
            db_path=active_db_path,
            clock=clock,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
            thread_id=state["thread_id"],
            job_id=state["job_id"],
            customer_id=state["auth_context"].get("customer_id"),
            packet_type="HITL_APPROVAL",
            trigger_reason=primary_reason,
            summary={
                "role": state["auth_context"].get("role", "customer"),
                "customer_message": state["user_message"],
                "proposal": hitl_request,
                "reasons": reasons,
            },
            packet_id=deterministic_packet_id,
        )
        pause_elapsed_ms = int((time.perf_counter() - started) * 1000)

        hitl_msg = format_hitl_pause_reply(hitl_request, packet_id)
        pre_reply = str(state.get("pre_hitl_reply") or "").strip()
        combined_pause_reply = f"{pre_reply}\n\n{hitl_msg}" if pre_reply else hitl_msg

        pause_span = (
            {
                "name": "hitl.pause",
                "status": "PAUSED_HITL",
                "latency_ms": pause_elapsed_ms,
                "attributes": {
                    "handoff_packet_id": packet_id,
                    "trigger_reason": primary_reason,
                    "reasons": reasons,
                    "order_id": hitl_request.get("order_id"),
                    "item_id": hitl_request.get("item_id"),
                    "amount_cents": hitl_request.get("amount_cents"),
                },
            }
            if created
            else None
        )

        # Suspend exact graph checkpoint until Manager approves or rejects via Command(resume=...)
        resume_data = interrupt(
            {
                "handoff_packet_id": packet_id,
                "thread_id": state["thread_id"],
                "trigger_reason": primary_reason,
                "reasons": reasons,
                "proposal": hitl_request,
                "reply": combined_pause_reply,
                "pause_span": pause_span,
            }
        )

        # --- Resumed via Command(resume=resume_data) ---
        resume_started = time.perf_counter()
        resume_dict = dict(resume_data) if isinstance(resume_data, dict) else {}
        decision = str(resume_dict.get("decision") or "REJECTED").strip().upper()
        manager_id = str(resume_dict.get("manager_id") or "mgr_01").strip()
        manager_note = str(resume_dict.get("manager_note") or "").strip() or None
        override_amount_cents = resume_dict.get("override_amount_cents")

        resume_elapsed_ms = int((time.perf_counter() - resume_started) * 1000)
        resume_span = {
            "name": "hitl.resume",
            "status": decision,
            "latency_ms": resume_elapsed_ms,
            "attributes": {
                "handoff_packet_id": packet_id,
                "decision": decision,
                "manager_id": manager_id,
                "has_manager_note": bool(manager_note),
                "override_amount_cents": override_amount_cents,
                "order_id": hitl_request.get("order_id"),
                "item_id": hitl_request.get("item_id"),
            },
        }

        if decision == "APPROVED":
            manager_draft = dict(hitl_request)
            manager_draft["approved_by"] = "MANAGER"
            manager_draft["actor_type"] = "manager"
            manager_draft["actor_id"] = manager_id
            manager_draft["rule_applied"] = "HITL_MANAGER_APPROVAL"
            manager_draft["manager_note"] = manager_note
            if override_amount_cents is not None:
                manager_draft["override_amount_cents"] = int(override_amount_cents)
                manager_draft["amount_cents"] = int(override_amount_cents)
                manager_draft["amount_usd"] = _cents_to_usd(int(override_amount_cents))

            return {
                "hitl_decision": "APPROVED",
                "paused_hitl": False,
                "pending_hitl": None,
                "pre_hitl_reply": None,
                "escalated": False,
                "escalation_reason": None,
                "escalation_summary": None,
                "handoff_packet_id": packet_id,
                "last_mutation_draft": manager_draft,
                "last_mutation_result": None,
                "post_action_verified": None,
                "commit_outcome": None,
                "agent_calls_count": 0,
                "triage_calls_count": 0,
                "turn_spans": [resume_span],
                "turn_usage": _zero_usage(),
            }

        # REJECTED: write zero refunds, record rejection + manager note to audit_log
        await record_gate_audit(
            db_path=active_db_path,
            clock=clock,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
            thread_id=state["thread_id"],
            action="HITL_REJECTED",
            rule_applied=primary_reason,
            actor_type="manager",
            actor_id=manager_id,
            details={
                "handoff_packet_id": packet_id,
                "action_type": hitl_request.get("action_type"),
                "order_id": hitl_request.get("order_id"),
                "item_id": hitl_request.get("item_id"),
                "idempotency_key": idem_key,
                "decision": "REJECTED",
                "manager_note": manager_note,
            },
        )
        rejection_reply = format_hitl_rejection_reply(
            hitl_request,
            handoff_packet_id=packet_id,
            manager_note=manager_note,
        )
        return {
            "hitl_decision": "REJECTED",
            "paused_hitl": False,
            "pending_hitl": None,
            "pre_hitl_reply": None,
            "escalated": False,
            "escalation_reason": None,
            "escalation_summary": None,
            "handoff_packet_id": packet_id,
            "last_mutation_draft": None,
            "last_mutation_result": None,
            "post_action_verified": None,
            "commit_outcome": None,
            "final_reply": rejection_reply,
            "messages": [ChatMessage(role="model", text=rejection_reply).model_dump()],
            "agent_calls_count": 0,
            "triage_calls_count": 0,
            "turn_spans": [resume_span],
            "turn_usage": _zero_usage(),
        }

    def route_after_hitl_pause(
        state: SupportAgentState,
    ) -> Literal["commit_action", "__end__"]:
        if state.get("hitl_decision") == "APPROVED":
            return "commit_action"
        return END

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
        if reason in {"POST_ACTION_VERIFICATION_FAILED", "MUTATION_EXECUTION_ERROR"}:
            reply = (
                "I could not verify that your requested change completed in our store system, "
                "so I have not confirmed it and have escalated this immediately to a Store "
                f"Manager (handoff ticket {packet_id})."
            )
        else:
            reply = (
                f"I have transferred your request to a human Store Manager (handoff ticket "
                f"{packet_id}). Our team reviews escalations during business hours with a target "
                "response time of 2 business hours "
                "[POL-SUP-02 — Immediate Human Handoff on Request]."
            )
        return {
            "escalated": True,
            "pending_confirmation": None,
            "pending_hitl": None,
            "pre_hitl_reply": None,
            "confirmation_required": False,
            "handoff_packet_id": packet_id,
            "escalation_reason": reason,
            "final_reply": reply,
            "messages": [ChatMessage(role="model", text=reply).model_dump()],
            "turn_spans": [*state["turn_spans"], span],
        }

    builder = StateGraph(SupportAgentState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node("confirmation_handler", confirmation_handler_node)
    builder.add_node("commit_action", commit_action_node)
    builder.add_node("post_action_verifier", post_action_verifier_node)
    builder.add_node("triage_router", triage_router_node)
    builder.add_node("prompt_login", prompt_login_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("agent_reasoner", agent_reasoner_node)
    builder.add_node("tool_dispatcher", tool_dispatcher_node)
    builder.add_node("policy_and_risk_gate", policy_and_risk_gate_node)
    builder.add_node("hitl_pause", hitl_pause_node)
    builder.add_node("escalation_node", escalation_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges("input_guard", route_after_input_guard)
    builder.add_conditional_edges("confirmation_handler", route_after_confirmation)
    builder.add_conditional_edges("commit_action", route_after_commit)
    builder.add_conditional_edges("post_action_verifier", route_after_verifier)
    builder.add_conditional_edges("triage_router", route_after_triage)
    builder.add_edge("prompt_login", END)
    builder.add_edge("out_of_scope", END)
    builder.add_conditional_edges("agent_reasoner", route_after_agent)
    builder.add_edge("tool_dispatcher", "agent_reasoner")
    builder.add_conditional_edges("policy_and_risk_gate", route_after_policy_gate)
    builder.add_conditional_edges("hitl_pause", route_after_hitl_pause)
    builder.add_edge("escalation_node", END)

    return builder.compile(checkpointer=checkpointer)


def _extract_interrupt_payload(final_state: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first LangGraph interrupt() payload dict if execution paused."""
    raw = final_state.get("__interrupt__")
    if not raw:
        return None
    first = raw[0] if isinstance(raw, list | tuple) else raw
    val = getattr(first, "value", first)
    return dict(val) if isinstance(val, dict) else {"value": val}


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
    """Execute one queued CHAT_TURN through LangGraph, SSE events, and LocalTracer."""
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

    # Note: pending_confirmation and pending_hitl are intentionally omitted here so
    # staged multi-intent drafts survive Turn 1 -> Turn 2 confirmation in checkpoints.db.
    initial_input: dict[str, Any] = {
        "thread_id": job.thread_id,
        "job_id": job.id,
        "auth_context": {"role": job.role, "customer_id": job.customer_id},
        "messages": [ChatMessage(role="user", text=agent_user_text).model_dump()],
        "user_message": user_message,
        "pre_hitl_reply": None,
        "hitl_decision": None,
        "confirmation_action": None,
        "confirmation_required": False,
        "paused_hitl": False,
        "commit_outcome": None,
        "last_mutation_draft": None,
        "last_mutation_result": None,
        "post_action_verified": None,
        "injection_suspected": False,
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
        "turn_usage": _zero_usage(),
    }
    if is_authenticated or resume_pending_intent:
        initial_input["pending_intent"] = None

    final_state = await graph.ainvoke(
        initial_input,
        config={"configurable": {"thread_id": job.thread_id}},
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    interrupt_payload = _extract_interrupt_payload(final_state)
    paused_hitl = interrupt_payload is not None

    turn_spans = list(final_state.get("turn_spans") or [])
    if paused_hitl and interrupt_payload is not None:
        pause_span = interrupt_payload.get("pause_span")
        if isinstance(pause_span, dict):
            turn_spans.append(pause_span)

    agent_models = [
        str(s["attributes"].get("gen_ai.request.model"))
        for s in turn_spans
        if s["name"] == "llm.agent" and s["attributes"].get("gen_ai.request.model")
    ]
    if agent_models:
        model_primary = agent_models[-1]
    elif final_state.get("agent_calls_count", 0) > 0:
        model_primary = settings.agent_model
    elif final_state.get("triage_calls_count", 0) > 0:
        model_primary = settings.triage_model
    else:
        model_primary = "deterministic-guard"

    usage = final_state.get("turn_usage") or _zero_usage()
    spans = [
        SpanRecord(
            name=s["name"],
            status=s.get("status", "OK"),
            latency_ms=int(s.get("latency_ms", 0)),
            attributes=dict(s.get("attributes", {})),
        )
        for s in turn_spans
    ]

    trace_status = "PAUSED_HITL" if paused_hitl else "OK"
    trace = TraceRecord(
        thread_id=job.thread_id,
        job_id=job.id,
        env=env,
        status=trace_status,
        model_primary=model_primary,
        input_tokens=usage.get("input_tokens", 0),
        cached_input_tokens=usage.get("cached_input_tokens", 0),
        thinking_tokens=usage.get("thinking_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        latency_ms=elapsed_ms,
        spans=spans,
    )
    redactions = await tracer.record_trace(trace)

    reply_text = (
        str(interrupt_payload.get("reply") or "")
        if paused_hitl and interrupt_payload is not None
        else str(final_state.get("final_reply") or "")
    )
    handoff_id = (
        str(interrupt_payload.get("handoff_packet_id"))
        if paused_hitl and interrupt_payload is not None
        else final_state.get("handoff_packet_id")
    )

    result: dict[str, Any] = {
        "reply": reply_text,
        "trace_id": trace.trace_id,
        "pii_redactions": str(redactions),
        "escalated": bool(final_state.get("escalated")),
        "paused_hitl": paused_hitl,
        "confirmation_required": bool(final_state.get("confirmation_required")),
        "confirmation_action": final_state.get("confirmation_action"),
        "commit_outcome": final_state.get("commit_outcome"),
        "post_action_verified": final_state.get("post_action_verified"),
        "handoff_packet_id": handoff_id,
        "triage_intent": final_state.get("triage_intent"),
        "last_rag_status": final_state.get("last_rag_status"),
        "pending_intent": final_state.get("pending_intent"),
        "pending_confirmation": final_state.get("pending_confirmation"),
        "resumed_from_login": resume_pending_intent,
        "active_tools": list(final_state.get("active_tools") or []),
        "agent_calls_count": int(final_state.get("agent_calls_count", 0)),
        "triage_calls_count": int(final_state.get("triage_calls_count", 0)),
    }
    final_job_status: Literal["DONE", "PAUSED_HITL"] = "PAUSED_HITL" if paused_hitl else "DONE"
    await queue.append_event(job.id, "final", result)
    await queue.complete_job(job.id, result=result, final_status=final_job_status)
    return result


async def execute_hitl_resume(
    *,
    job: Job,
    queue: JobQueueRepository,
    tracer: LocalTracer,
    graph: Any,
    settings: Settings,
    env: str = "runtime",
) -> dict[str, Any]:
    """Resume a paused LangGraph checkpoint with a Store Manager decision via Command(resume)."""
    started = time.perf_counter()
    decision = str(job.payload.get("decision") or "REJECTED").strip().upper()
    manager_id = str(job.payload.get("manager_id") or "mgr_01").strip()
    manager_note = job.payload.get("manager_note")
    override_amount_cents = job.payload.get("override_amount_cents")
    handoff_packet_id = str(job.payload.get("handoff_packet_id") or "")

    await queue.append_event(
        job.id,
        "status",
        {
            "status": "RUNNING",
            "message": f"Applying Store Manager decision ({decision})...",
        },
    )

    resume_payload = {
        "handoff_packet_id": handoff_packet_id,
        "decision": decision,
        "manager_id": manager_id,
        "manager_note": manager_note,
        "override_amount_cents": override_amount_cents,
    }
    final_state = await graph.ainvoke(
        Command(resume=resume_payload),
        config={"configurable": {"thread_id": job.thread_id}},
    )
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    turn_spans = list(final_state.get("turn_spans") or [])
    usage = final_state.get("turn_usage") or _zero_usage()
    spans = [
        SpanRecord(
            name=s["name"],
            status=s.get("status", "OK"),
            latency_ms=int(s.get("latency_ms", 0)),
            attributes=dict(s.get("attributes", {})),
        )
        for s in turn_spans
    ]

    trace = TraceRecord(
        thread_id=job.thread_id,
        job_id=job.id,
        env=env,
        status="OK",
        model_primary="deterministic-hitl-resume",
        input_tokens=usage.get("input_tokens", 0),
        cached_input_tokens=usage.get("cached_input_tokens", 0),
        thinking_tokens=usage.get("thinking_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        latency_ms=elapsed_ms,
        spans=spans,
    )
    redactions = await tracer.record_trace(trace)

    result: dict[str, Any] = {
        "reply": str(final_state.get("final_reply") or ""),
        "trace_id": trace.trace_id,
        "pii_redactions": str(redactions),
        "escalated": bool(final_state.get("escalated")),
        "paused_hitl": False,
        "hitl_decision": final_state.get("hitl_decision") or decision,
        "handoff_packet_id": final_state.get("handoff_packet_id") or handoff_packet_id,
        "commit_outcome": final_state.get("commit_outcome"),
        "post_action_verified": final_state.get("post_action_verified"),
        "manager_id": manager_id,
        "manager_note": manager_note,
    }
    await queue.append_event(job.id, "final", result)
    await queue.complete_job(job.id, result=result, final_status="DONE")
    return result