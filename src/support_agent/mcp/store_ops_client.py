"""Typed stdio client wrapper for the authenticated store_ops_mcp server (Slices 3 & 4)."""

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from support_agent.config import Settings

# Parameters injected strictly by server-side auth_context / Clock / policy gate
# (never exposed in LLM-facing schemas and always stripped from untrusted arguments)
SERVER_INJECTED_PARAMS = frozenset(
    {
        "customer_id",
        "as_of_utc",
        "idempotency_key",
        "approved_by",
        "thread_id",
        "actor_type",
        "actor_id",
        "rule_applied",
        "override_amount_cents",
    }
)
CLOCK_AWARE_TOOLS = frozenset(
    {
        "check_return_eligibility",
        "get_refund_history",
        "cancel_order_items",
        "issue_refund",
    }
)
MUTATING_TOOLS = frozenset({"cancel_order_items", "issue_refund"})


class StoreOpsToolClient(Protocol):
    """Port interface for authenticated store operations tools (stdio MCP or test double)."""

    async def list_tool_schemas(self) -> list[dict[str, Any]]: ...

    async def call_tool(
        self,
        tool_name: str,
        *,
        customer_id: str,
        arguments: Mapping[str, Any] | None = None,
        as_of_utc: str | None = None,
        server_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    async def get_orders(
        self,
        *,
        customer_id: str,
        status: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]: ...

    async def get_order_details(
        self,
        *,
        customer_id: str,
        order_id: str,
    ) -> dict[str, Any]: ...

    async def get_shipment_status(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def check_return_eligibility(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_id: str,
        as_of_utc: str | None = None,
    ) -> dict[str, Any]: ...

    async def get_refund_history(
        self,
        *,
        customer_id: str,
        window_days: int | None = None,
        as_of_utc: str | None = None,
    ) -> dict[str, Any]: ...

    async def cancel_order_items(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_ids: Sequence[str],
        idempotency_key: str,
        reason: str = "Customer requested cancellation",
        as_of_utc: str | None = None,
        thread_id: str = "direct",
        actor_type: str = "agent",
        actor_id: str = "support_agent",
        rule_applied: str = "UNSHIPPED_PENDING_ONLY",
    ) -> dict[str, Any]: ...

    async def issue_refund(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_id: str,
        idempotency_key: str,
        reason: str = "Customer requested return refund",
        refund_type: str = "FULL",
        approved_by: str = "AUTO_POLICY",
        override_amount_cents: int | None = None,
        as_of_utc: str | None = None,
        thread_id: str = "direct",
        actor_type: str = "agent",
        actor_id: str = "support_agent",
        rule_applied: str = "AUTO_REFUND_POLICY",
    ) -> dict[str, Any]: ...


def _extract_mcp_dict(result: Any) -> dict[str, Any]:
    """Normalize FastMCP CallToolResult payloads across structured/text responses."""
    data = getattr(result, "data", None)
    if isinstance(data, Mapping):
        return dict(data)
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, Mapping):
        return dict(structured)
    content = getattr(result, "content", None) or []
    if content:
        text = getattr(content[0], "text", "")
        if text:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(f"Unable to parse MCP tool result payload: {result!r}")


def _sanitize_schema_for_llm(raw_schema: dict[str, Any]) -> dict[str, Any]:
    """Remove server-injected parameters and canonicalize JSON key order for KV-cache hygiene."""
    cleaned = json.loads(json.dumps(raw_schema))
    properties = cleaned.get("properties")
    if isinstance(properties, dict):
        for param in SERVER_INJECTED_PARAMS:
            properties.pop(param, None)
    required = cleaned.get("required")
    if isinstance(required, list):
        cleaned["required"] = [p for p in required if p not in SERVER_INJECTED_PARAMS]
    return json.loads(json.dumps(cleaned, sort_keys=True))


class StdioStoreOpsMCPClient:
    """Persistent async context manager wrapping store_ops_mcp over stdio."""

    def __init__(
        self,
        settings: Settings,
        *,
        db_path: Path | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        resolved_db = (db_path or settings.store_db_path).resolve()
        # Forward only SQLite and policy-boundary settings (never GEMINI_API_KEY)
        server_env = {
            "STORE_DB_PATH": str(resolved_db),
            "SQLITE_BUSY_TIMEOUT_MS": str(settings.sqlite_busy_timeout_ms),
            "RETURN_WINDOW_DAYS": str(settings.return_window_days),
            "AUTO_REFUND_MAX_CENTS": str(settings.auto_refund_max_cents),
            "REFUND_VELOCITY_WINDOW_DAYS": str(settings.refund_velocity_window_days),
            "REFUND_VELOCITY_MAX_AUTO_REFUNDS": str(
                settings.refund_velocity_max_auto_refunds
            ),
        }
        self._transport = StdioTransport(
            command=sys.executable,
            args=["-m", "support_agent.mcp.store_ops_server"],
            env=server_env,
        )
        self._client = Client(self._transport, timeout=timeout_seconds)

    async def __aenter__(self) -> Self:
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._client.__aexit__(exc_type, exc, tb)

    async def list_tool_schemas(self) -> list[dict[str, Any]]:
        """Discover store_ops_mcp tools with server-injected args stripped and keys sorted."""
        tools = await self._client.list_tools()
        schemas: list[dict[str, Any]] = []
        for tool in sorted(tools, key=lambda t: t.name):
            raw_schema = (
                getattr(tool, "input_schema", None)
                or getattr(tool, "inputSchema", None)
                or {"type": "object", "properties": {}}
            )
            schemas.append(
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": _sanitize_schema_for_llm(raw_schema),
                }
            )
        return schemas

    async def call_tool(
        self,
        tool_name: str,
        *,
        customer_id: str,
        arguments: Mapping[str, Any] | None = None,
        as_of_utc: str | None = None,
        server_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a store_ops_mcp tool while forcibly overriding server-injected args."""
        if not customer_id or not customer_id.strip():
            raise ValueError("Authenticated customer_id is required for store_ops_mcp calls.")

        safe_args: dict[str, Any] = {
            k: v
            for k, v in (arguments or {}).items()
            if k not in SERVER_INJECTED_PARAMS and v is not None
        }
        if server_args:
            for k, v in server_args.items():
                if k in SERVER_INJECTED_PARAMS and k not in {"customer_id", "as_of_utc"}:
                    if v is not None:
                        safe_args[k] = v

        safe_args["customer_id"] = customer_id
        if tool_name in CLOCK_AWARE_TOOLS and as_of_utc is not None:
            safe_args["as_of_utc"] = as_of_utc

        result = await self._client.call_tool(tool_name, safe_args)
        return _extract_mcp_dict(result)

    async def get_orders(
        self,
        *,
        customer_id: str,
        status: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "get_orders",
            customer_id=customer_id,
            arguments={"status": status, "limit": limit},
        )

    async def get_order_details(
        self,
        *,
        customer_id: str,
        order_id: str,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "get_order_details",
            customer_id=customer_id,
            arguments={"order_id": order_id},
        )

    async def get_shipment_status(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "get_shipment_status",
            customer_id=customer_id,
            arguments={"order_id": order_id, "item_id": item_id},
        )

    async def check_return_eligibility(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_id: str,
        as_of_utc: str | None = None,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "check_return_eligibility",
            customer_id=customer_id,
            arguments={"order_id": order_id, "item_id": item_id},
            as_of_utc=as_of_utc,
        )

    async def get_refund_history(
        self,
        *,
        customer_id: str,
        window_days: int | None = None,
        as_of_utc: str | None = None,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "get_refund_history",
            customer_id=customer_id,
            arguments={"window_days": window_days},
            as_of_utc=as_of_utc,
        )

    async def cancel_order_items(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_ids: Sequence[str],
        idempotency_key: str,
        reason: str = "Customer requested cancellation",
        as_of_utc: str | None = None,
        thread_id: str = "direct",
        actor_type: str = "agent",
        actor_id: str = "support_agent",
        rule_applied: str = "UNSHIPPED_PENDING_ONLY",
    ) -> dict[str, Any]:
        return await self.call_tool(
            "cancel_order_items",
            customer_id=customer_id,
            arguments={
                "order_id": order_id,
                "item_ids": list(item_ids),
                "reason": reason,
            },
            as_of_utc=as_of_utc,
            server_args={
                "idempotency_key": idempotency_key,
                "thread_id": thread_id,
                "actor_type": actor_type,
                "actor_id": actor_id,
                "rule_applied": rule_applied,
            },
        )

    async def issue_refund(
        self,
        *,
        customer_id: str,
        order_id: str,
        item_id: str,
        idempotency_key: str,
        reason: str = "Customer requested return refund",
        refund_type: str = "FULL",
        approved_by: str = "AUTO_POLICY",
        override_amount_cents: int | None = None,
        as_of_utc: str | None = None,
        thread_id: str = "direct",
        actor_type: str = "agent",
        actor_id: str = "support_agent",
        rule_applied: str = "AUTO_REFUND_POLICY",
    ) -> dict[str, Any]:
        return await self.call_tool(
            "issue_refund",
            customer_id=customer_id,
            arguments={
                "order_id": order_id,
                "item_id": item_id,
                "reason": reason,
                "refund_type": refund_type,
            },
            as_of_utc=as_of_utc,
            server_args={
                "idempotency_key": idempotency_key,
                "approved_by": approved_by,
                "override_amount_cents": override_amount_cents,
                "thread_id": thread_id,
                "actor_type": actor_type,
                "actor_id": actor_id,
                "rule_applied": rule_applied,
            },
        )