# VoltCraft Electronics — Customer Support Service Agent

A local-first, production-minded **E-Commerce Customer Support Service Agent** built with Python 3.12, FastAPI (SSE), SQLite WAL, LangGraph, FastMCP, and Google Gemini.

The architecture pairs genuine LLM reasoning inside a bounded tool loop with deterministic Python boundaries for authentication, cross-account ownership, return/refund policy enforcement, observability redaction, and human-in-the-loop escalation.

---

## Current Capabilities (Through Slice 3)

- **Two-Process Async Architecture:** Stateless FastAPI web server (`api.py`) with Server-Sent Events (SSE) paired with a background async polling worker (`worker.py`) over SQLite WAL (`data/store.db`) with atomic job claiming (`UPDATE ... RETURNING *`) and stale-lease recovery.
- **Hybrid Policy RAG (`policy_mcp`):** 24 Markdown store policies (48 heading-scoped chunks) indexed with SQLite FTS5 (BM25 lexical search with 3x heading boost) + `sqlite-vec` (384-d `BAAI/bge-small-en-v1.5` CPU ONNX embeddings via `fastembed`), fused via Reciprocal Rank Fusion (RRF) with a `0.71` cosine similarity fail-closed floor (`INSUFFICIENT_POLICY_COVERAGE`).
- **2-Model Gemini Cascade + Fallback:** `gemini-3.5-flash-lite` (`MINIMAL` thinking) for structured intent triage and `gemini-4-hydrogen` (`LOW`/`MEDIUM` thinking, preserving `thought_signature`) for multi-step reasoning, with automatic failover to `gemini-3.8-flash` on daily RPD exhaustion or transient `429`/`503` failures and bounded per-call timeouts.
- **Authenticated Read-Only Store Operations (`store_ops_mcp`):** Account-scoped MCP server over stdio providing line-item order tracking, shipment details, return eligibility checks, and 90-day refund history. Physically unbound on Guest sessions (`guest_graph` vs. `auth_graph`), with server-injected `customer_id` / `as_of_utc` and `<untrusted_order_data>` sanitization on untrusted fields like `orders.gift_note`.
- **Frozen-Prefix Deferred Tool Loading (`tool_search`):** Keeps the system prompt and 5 core tool schemas byte-identical at token 0 for KV-cache prefix stability, appending discovered `store_ops_mcp` JSON schemas at the conversation tail and persisting `active_tools` across strict-msgpack LangGraph checkpoints (`data/checkpoints.db`).
- **Guest-to-Logged-In Continuity:** Saves an unauthenticated customer's account request (`pending_intent`) on their `thread_id`, enforces cross-account thread ownership (`403`), and automatically resumes the saved intent upon simulated login (`POST /api/auth/login`).
- **PII-Redacted Observability:** Deterministic Luhn credit-card, password, SSN, and secret scrubbing before writing traces and spans to SQLite (`traces`, `spans`) and `logs/runtime.jsonl`.

---

## Architecture Overview

```text
Browser UI (web/index.html: Chat + Login Switcher + Local Traces)
        │  HTTP POST (/api/chat, /api/auth/login) + SSE (/api/jobs/{id}/stream)
        ▼
Process 1: FastAPI API (api.py)  ◄── SQLite WAL (store.db) ──►  Process 2: Async Worker (worker.py)
                                                                       │
                                              ┌────────────────────────┴────────────────────────┐
                                              ▼                                                 ▼
                                   LangGraph State Machine                           Local FastMCP (stdio)
                                 (checkpoints.db, strict msgpack)                 ├─ policy_mcp (Guest & Auth)
                                 ├─ guest_graph (store_ops unbound)               └─ store_ops_mcp (Auth only)
                                 └─ auth_graph  (tool_search + scoped ops)
```

---

## Quick Start

### Prerequisites
- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A Google AI Studio API key (`GEMINI_API_KEY`)

### 1. Install & Configure

```powershell
uv sync
```

Create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your_google_ai_studio_api_key
LANGGRAPH_STRICT_MSGPACK=true

# Optional: override models or timeouts without editing code
# AGENT_MODEL=gemini-4-hydrogen
# AGENT_FALLBACK_MODEL=gemini-3.8-flash
```

### 2. Seed Store Data & Build the Hybrid Policy Index

```powershell
uv run python -m support_agent.db.seed
uv run python -m support_agent.rag.seed_policies
uv run python -m support_agent.rag.indexer
```

### 3. Run Locally (Two Terminals)

Terminal 1 — FastAPI web server:
```powershell
uv run uvicorn support_agent.api:app --reload --port 8000
```

Terminal 2 — Async LangGraph + MCP worker:
```powershell
uv run python -m support_agent.worker
```

Open `http://127.0.0.1:8000` to test Guest policy Q&A, Guest-to-Logged-In continuity (try asking to cancel your USB-C charger as Guest, then switch to **Alice Chen**), line-item tracking (`ord_1001`), and the **Local Traces** tab.

---

## Verification & Evaluation Tests

Default `pytest` runs are **100% offline** (0 live LLM quota spent) to protect free-tier daily limits; live Gemini smoke tests are opt-in via `-m live_llm`.

```powershell
# Lint & format check
uv run ruff check .

# Full offline suite (22 tests: E01, E02, E05, E06, E07, E08, E09 + RAG/MCP/gateway)
uv run pytest -v

# Opt-in live Gemini smoke tests (3 tests)
uv run pytest -v -s -m live_llm -k "slice3"
uv run pytest -v -s -m live_llm
```

---

## Build Roadmap

- [x] **Slice 1:** Walking skeleton, SQLite WAL queue & lease recovery, deterministic fixtures, PII-redacted tracer, thin SSE UI (`E01`–`E02`).
- [x] **Slice 2:** 24 policy docs, Hybrid FTS5 + `sqlite-vec` RAG, `policy_mcp`, 2-model Gemini cascade, LangGraph checkpointer, first-turn human escalation (`E03`–`E05`).
- [x] **Slice 3:** Authenticated read-only `store_ops_mcp`, frozen-prefix `tool_search`, physical Guest/Auth graph split, simulated login auto-resume continuity (`E06`–`E09`).
- [ ] **Slice 4:** Mutating tools (`cancel_order_items`, `issue_refund`), deterministic `policy_and_risk_gate` (Confirm-Before-Commit, `<= $50` cap, 14-day window, 90-day velocity cap), transactional `idempotency_keys`, LangGraph `interrupt()` Manager HITL UI, `post_action_verifier` (`E10`–`E20`).
- [ ] **Slice 5:** Full eval runner CLI (`pass^3`, opt-in calibrated binary `--judge`), Local Telemetry UI upgrades, open/axial trace error analysis, and v1 baseline report.