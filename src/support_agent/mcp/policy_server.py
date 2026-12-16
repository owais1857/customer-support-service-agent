"""Local read-only FastMCP server exposing hybrid store policy search over stdio."""

from typing import Any

from fastmcp import FastMCP

from support_agent.config import get_settings
from support_agent.rag.embedder import get_embedder
from support_agent.rag.retriever import PolicyRetriever

mcp = FastMCP(
    name="policy_mcp",
    instructions=(
        "Read-only VoltCraft Electronics store policy server. "
        "Available to both Guest and Authenticated sessions."
    ),
)

_retriever: PolicyRetriever | None = None


def _get_retriever() -> PolicyRetriever:
    """Lazily initialize one PolicyRetriever + ONNX embedder per MCP subprocess."""
    global _retriever
    if _retriever is None:
        settings = get_settings()
        embedder = get_embedder(settings.embedding_model)
        _retriever = PolicyRetriever.from_settings(settings, embedder=embedder)
    return _retriever


@mcp.tool
async def search_policy(query: str, top_k: int | None = None) -> dict[str, Any]:
    """Search VoltCraft Electronics store policies using hybrid BM25 + vector search.

    Returns status='OK' with top citation-ready policy chunks (doc_id, section_title,
    content), or status='INSUFFICIENT_POLICY_COVERAGE' when no policy covers the query.
    """
    retriever = _get_retriever()
    result = await retriever.search_policy(query, top_k=top_k)
    return result.model_dump()


@mcp.tool
async def get_policy_section(
    doc_id: str,
    section_title: str | None = None,
) -> dict[str, Any]:
    """Fetch exact store policy section(s) by doc_id and optional section_title."""
    retriever = _get_retriever()
    sections = await retriever.get_policy_section(doc_id, section_title)
    if not sections:
        return {
            "status": "NOT_FOUND",
            "doc_id": doc_id,
            "section_title": section_title,
            "sections": [],
        }
    return {
        "status": "OK",
        "doc_id": doc_id,
        "section_title": section_title,
        "sections": sections,
    }


if __name__ == "__main__":
    # show_banner=False prevents banner text from corrupting the JSON-RPC stdio stream
    mcp.run(transport="stdio", show_banner=False)