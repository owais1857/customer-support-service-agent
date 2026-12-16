"""Typed stdio client wrapper for the local read-only policy_mcp server."""

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from support_agent.config import Settings


class PolicyToolClient(Protocol):
    """Port interface for calling read-only policy tools (stdio MCP or test double)."""

    async def list_tool_schemas(self) -> list[dict[str, Any]]: ...

    async def search_policy(
        self, query: str, *, top_k: int | None = None
    ) -> dict[str, Any]: ...

    async def get_policy_section(
        self, doc_id: str, *, section_title: str | None = None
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


class StdioPolicyMCPClient:
    """Persistent async context manager wrapping policy_mcp over stdio."""

    def __init__(
        self,
        settings: Settings,
        *,
        db_path: Path | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        resolved_db = (db_path or settings.store_db_path).resolve()
        # Forward only SQLite/RAG config vars (never GEMINI_API_KEY) to the read-only server
        server_env = {
            "STORE_DB_PATH": str(resolved_db),
            "POLICIES_DIR": str(settings.policies_dir.resolve()),
            "EMBEDDING_MODEL": settings.embedding_model,
            "RAG_TOP_K": str(settings.rag_top_k),
            "RAG_MIN_COSINE_SIM": str(settings.rag_min_cosine_sim),
            "SQLITE_BUSY_TIMEOUT_MS": str(settings.sqlite_busy_timeout_ms),
        }
        self._transport = StdioTransport(
            command=sys.executable,
            args=["-m", "support_agent.mcp.policy_server"],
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
        """Discover tool definitions exposed by policy_mcp with sorted schema keys."""
        tools = await self._client.list_tools()
        schemas: list[dict[str, Any]] = []
        for tool in sorted(tools, key=lambda t: t.name):
            raw_schema = tool.input_schema or {"type": "object", "properties": {}}
            # Canonical key sorting preserves KV-cache prefix byte stability
            canonical_schema = json.loads(json.dumps(raw_schema, sort_keys=True))
            schemas.append(
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": canonical_schema,
                }
            )
        return schemas

    async def search_policy(
        self, query: str, *, top_k: int | None = None
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"query": query}
        if top_k is not None:
            args["top_k"] = top_k
        result = await self._client.call_tool("search_policy", args)
        return _extract_mcp_dict(result)

    async def get_policy_section(
        self, doc_id: str, *, section_title: str | None = None
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"doc_id": doc_id}
        if section_title is not None:
            args["section_title"] = section_title
        result = await self._client.call_tool("get_policy_section", args)
        return _extract_mcp_dict(result)