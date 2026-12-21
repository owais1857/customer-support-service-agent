"""Deterministic deferred tool registry and search matcher for tool_search (Slices 3 & 4)."""

import json
import re
from typing import Any

_NAMESPACE_RE = re.compile(r"Namespace:\s*([a-z0-9_-]+)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_NAMESPACE_ALIASES: dict[str, str] = {
    "order": "orders",
    "orders": "orders",
    "cancel": "cancellations",
    "cancellation": "cancellations",
    "cancellations": "cancellations",
    "ship": "shipping",
    "shipment": "shipping",
    "shipments": "shipping",
    "shipping": "shipping",
    "track": "shipping",
    "tracking": "shipping",
    "delivery": "shipping",
    "refund": "refunds",
    "refunds": "refunds",
    "return": "refunds",
    "returns": "refunds",
    "eligibility": "refunds",
}

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "can",
        "do",
        "for",
        "from",
        "i",
        "in",
        "is",
        "me",
        "my",
        "of",
        "on",
        "the",
        "to",
        "what",
        "with",
    }
)

_SYNONYMS: dict[str, tuple[str, ...]] = {
    "where": ("shipment", "shipping", "tracking", "status", "delivery", "order"),
    "track": ("shipment", "shipping", "tracking", "delivery", "carrier", "eta", "delayed"),
    "package": ("shipment", "shipping", "tracking", "delivery"),
    "delay": ("shipment", "shipping", "delayed", "eta"),
    "delayed": ("shipment", "shipping", "delayed", "eta"),
    "ship": ("shipment", "shipping", "carrier", "tracking"),
    "carrier": ("shipment", "shipping", "tracking"),
    "cancel": ("cancel", "cancellation", "order", "item", "unshipped", "pending"),
    "return": ("refund", "return", "issue", "eligibility", "window", "delivered"),
    "refund": ("refund", "return", "issue", "eligibility", "history", "velocity"),
    "eligible": ("eligibility", "return", "refund", "window"),
    "history": ("refund", "prior", "velocity", "window"),
    "prior": ("refund", "history", "velocity"),
    "price": ("order", "detail", "item"),
    "list": ("order", "history"),
}


def _stem(token: str) -> str:
    if (
        len(token) > 4
        and token.endswith("es")
        and token[:-2].endswith(("s", "x", "z", "ch", "sh"))
    ):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _raw_tokens(text: str) -> list[str]:
    normalized = text.replace("_", " ").replace("-", " ")
    return _TOKEN_RE.findall(normalized.lower())


def _tokenize_content(text: str) -> set[str]:
    """Tokenize tool names, descriptions, and parameters into stemmed lowercase tokens."""
    return {_stem(raw) for raw in _raw_tokens(text) if raw not in _STOPWORDS}


def _extract_query_tokens(query: str) -> tuple[set[str], set[str]]:
    """Return (exact_tokens, expanded_synonym_tokens), expanding intent words before pruning."""
    raw = _raw_tokens(query)
    exact: set[str] = set()
    expanded: set[str] = set()

    for tok in raw:
        stemmed = _stem(tok)
        for syn in _SYNONYMS.get(tok, ()) + _SYNONYMS.get(stemmed, ()):
            expanded.add(_stem(syn))
        if tok not in _STOPWORDS:
            exact.add(stemmed)
            expanded.add(stemmed)

    return exact, expanded - exact


def extract_namespace(schema: dict[str, Any]) -> str:
    """Extract 'Namespace: <name>' from a tool description, defaulting to 'general'."""
    match = _NAMESPACE_RE.search(str(schema.get("description") or ""))
    return match.group(1).lower() if match else "general"


def canonicalize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a recursively key-sorted copy of a tool schema dict."""
    return json.loads(json.dumps(schema, sort_keys=True))


def search_deferred_tools(
    schemas: list[dict[str, Any]],
    query: str,
    *,
    namespace: str | None = None,
    top_k: int = 3,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Rank deferred store_ops_mcp schemas by namespace and keyword overlap.

    Returns (matched_schemas, available_namespaces).
    """
    available_namespaces = sorted({extract_namespace(s) for s in schemas})
    raw_ns = namespace.strip().lower() if namespace and namespace.strip() else None
    resolved_ns = _NAMESPACE_ALIASES.get(raw_ns, raw_ns) if raw_ns else None

    if resolved_ns and resolved_ns in available_namespaces:
        candidates = [s for s in schemas if extract_namespace(s) == resolved_ns]
    else:
        # Unknown namespace falls back to full catalog instead of dead-ending
        candidates = list(schemas)

    exact_tokens, syn_tokens = _extract_query_tokens(query)
    all_query_tokens = exact_tokens | syn_tokens
    scored: list[tuple[int, str, dict[str, Any]]] = []

    for schema in candidates:
        name = str(schema["name"])
        ns = extract_namespace(schema)
        description = str(schema.get("description") or "")
        params = schema.get("parameters") or {}
        prop_names = " ".join((params.get("properties") or {}).keys())

        name_tokens = _tokenize_content(name)
        ns_tokens = _tokenize_content(ns)
        desc_tokens = _tokenize_content(description)
        prop_tokens = _tokenize_content(prop_names)

        score = 0
        if resolved_ns and ns == resolved_ns:
            score += 3
        score += 4 * len(exact_tokens & name_tokens)
        score += 2 * len(syn_tokens & name_tokens)
        score += 2 * len(exact_tokens & ns_tokens)
        score += 1 * len(syn_tokens & ns_tokens)
        score += 2 * len(exact_tokens & desc_tokens)
        score += 1 * len(syn_tokens & desc_tokens)
        score += 1 * len(all_query_tokens & prop_tokens)

        if score > 0:
            scored.append((score, name, canonicalize_schema(schema)))

    scored.sort(key=lambda item: (-item[0], item[1]))
    limit = max(1, int(top_k))
    return [item[2] for item in scored[:limit]], available_namespaces