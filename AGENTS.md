# AGENTS.md — E-Commerce Customer Support Service Agent

Living engineering context for human contributors and coding agents. Full specifications live in `docs/scope-and-requirements.md`, `docs/design.md`, `docs/adr.md`, and `docs/evaluation.md`.

## 1. Project Overview & Constraints

- **Domain:** Embedded customer support agent for **VoltCraft Electronics** supporting Guest policy Q&A, authenticated line-item order operations, deterministic safety gates, and Manager HITL approvals.
- **Core Philosophy:** Genuinely agentic inside the reasoning/tool loop (`LangGraph`), surrounded by deterministic Python code gates for ownership, financial limits, idempotency, and escalation.
- **Environment Constraints (v1):** Windows laptop (16 GB RAM, ~6 GB free), **no Docker/Redis/Postgres in v1**, free-tier cloud LLM APIs only, lightweight local CPU embeddings.

## 2. Locked Stack & Model Cascade

- **Runtime & Tooling:** Python 3.12 managed by `uv` (`pyproject.toml` + `uv.lock`), `src/support_agent/` package layout, `ruff` (line length 100), `pytest` + `pytest-asyncio`.
- **Two-Process Split:** Process 1 (`api.py`, FastAPI + SSE) and Process 2 (`worker.py`, async polling worker) communicating through SQLite WAL.
- **Persistence:** Unified SQLite in WAL mode (`data/store.db` for storefront, queue, hybrid policy index, audit, traces; separate `data/checkpoints.db` for LangGraph `AsyncSqliteSaver`).
- **2-Model Free-Tier Cascade (via `google-genai` inside `llm/gateway.py`):**
  - `triage_model`: `gemini-3.5-flash-lite` (`MINIMAL`/`LOW` thinking) for structured routing.
  - `agent_model`: `gemini-4-hydrogen` (`LOW`/`MEDIUM` thinking; `MINIMAL` rejected) for multi-step reasoning & tool use.
  - **Gemini 4 API Hygiene:** Omit `temperature`, `top_p`, and `top_k`; steer reasoning via `thinking_level`; preserve `thought_signature` across multi-turn function calls.
- **Tool Layer:** Local `fastmcp` stdio servers (`policy_mcp` read-only for all roles; `store_ops_mcp` authenticated only, deferred via `tool_search`).
- **Policy RAG:** 24 Markdown policy docs (48 heading-scoped chunks) in `data/policies/` indexed in SQLite FTS5 (BM25, 3x `section_title` boost) + `sqlite-vec` (384-d `BAAI/bge-small-en-v1.5` via `fastembed`) fused via RRF, top-4 chunks, `0.71` cosine similarity fail-closed floor (`INSUFFICIENT_POLICY_COVERAGE`).

## 3. Standard Commands

```powershell
# Quality & tests
uv run ruff check .
uv run ruff format .
uv run pytest -v

# Reset & seed local storefront DB / policy corpus / hybrid index
uv run python -m support_agent.db.seed
uv run python -m support_agent.rag.seed_policies
uv run python -m support_agent.rag.indexer

# Run two-process app locally (2 separate terminals)
uv run uvicorn support_agent.api:app --reload --port 8000
uv run python -m support_agent.worker
```

## 4. Repository Map (Current — Post-Slice 2)

```text
customer-support-service-agent/
├── AGENTS.md                            # Living architecture & slice handoff context
├── data/
│   └── policies/                        # 24 VoltCraft Electronics Markdown policy files
├── docs/                                # Locked specs (scope, design, ADRs, evaluation)
├── src/support_agent/
│   ├── config.py                        # SSOT pydantic-settings (Settings, get_settings)
│   ├── clock.py                         # Clock Protocol, SystemClock, FakeClock
│   ├── api.py                           # FastAPI HTTP/SSE server & thin UI routes
│   ├── worker.py                        # Async SQLite queue worker + LangGraph runner
│   ├── db/
│   │   ├── schema.sql                   # Store, queue, integrity, traces & hybrid RAG tables
│   │   ├── connection.py                # WAL/PRAGMA helper (optional load_vec=True) & format_utc()
│   │   ├── queue.py                     # JobQueueRepository (atomic claim + stale leases)
│   │   └── seed.py                      # Deterministic fixtures (Alice, Bob, Charlie)
│   ├── rag/
│   │   ├── seed_policies.py             # Materializes the 24 Markdown policy docs
│   │   ├── chunker.py                   # Heading-based parser preserving (doc_id, section_title)
│   │   ├── embedder.py                  # Lazy local CPU ONNX fastembed wrapper
│   │   ├── indexer.py                   # SHA-256 idempotent atomic FTS5 + sqlite-vec indexer
│   │   └── retriever.py                 # PolicyRetriever (BM25 + cosine + RRF + 0.71 floor)
│   ├── mcp/
│   │   ├── policy_server.py             # Local fastmcp stdio server (search_policy, get_policy_section)
│   │   └── policy_client.py             # PolicyToolClient Protocol + StdioPolicyMCPClient
│   ├── llm/
│   │   └── gateway.py                   # LLMGateway Protocol + GeminiGateway (2-model cascade + backoff)
│   ├── agent/
│   │   ├── prompts.py                   # Frozen KV-cache-safe prompts + sorted core tool schemas
│   │   ├── guards.py                    # Deterministic input_guard + atomic handoff_packets/audit writer
│   │   └── graph.py                     # LangGraph state machine, AsyncSqliteSaver & execute_agent_turn()
│   ├── observability/
│   │   ├── redactor.py                  # Luhn card + secret/SSN/email PII scrubber
│   │   └── tracer.py                    # Tracer Protocol + LocalTracer (SQLite + JSONL)
│   └── web/
│       └── index.html                   # Thin vanilla HTML/JS Chat + Traces UI
└── tests/
    ├── test_slice1_evals.py             # Seed, E01 (queue/lease), E02 (PII redaction)
    ├── test_slice2_rag.py               # Hybrid RAG Hit@4 + fail-closed floor
    ├── test_slice2_mcp_and_gateway.py   # policy_mcp stdio + GeminiGateway + live cascade smoke
    └── test_slice2_evals.py             # E03 (Guest RAG), E04 (fail-closed), E05 (human handoff)
```

## 5. Non-Negotiable Architectural Invariants

1. **SSOT & Ports/Adapters:** All tunable thresholds, model names, retry/backoff knobs, and loop budgets live exclusively in `Settings` (`config.py`) and are injected via `from_settings()`. External SDKs sit behind `Protocol` seams (`Clock`, `Tracer`, `LLMGateway`, `PolicyToolClient`).
2. **SQLite Concurrency:** Always use `open_connection()` (`isolation_level=None`, `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout`). Pass `load_vec=True` only when touching `policy_chunks_vec`. Wrap all writes in explicit `BEGIN IMMEDIATE ... COMMIT / ROLLBACK`.
3. **Money & Time:** Store all currency amounts as `INTEGER` cents (`*_cents`). Inject `Clock` (`Protocol`) for all timestamps and format with `format_utc()`.
4. **Observability Chokepoint:** All runtime/eval telemetry must flow through `LocalTracer.record_trace()` so PII redaction runs automatically before hitting SQLite or `logs/runtime.jsonl`.
5. **Security & Policy Gates:** Server-inject `customer_id` from session context (never from LLM args); wrap untrusted DB text (`gift_note`, etc.) in `<untrusted_order_data>` delimiters; compute refund amounts server-side from `order_items.unit_price_cents`; enforce `≤ $50` auto-refund cap, 90-day velocity cap, and `PENDING` status checks in deterministic Python code.
6. **KV-Cache Hygiene:** Keep system prompt + key-sorted core tool schemas (`tool_search`, `search_policy`, `escalate_to_human`) frozen at the top; append discovered tool schemas at the tail; never inject live `HH:MM:SS` timestamps into the prefix.
7. **Checkpoint Hardening:** Configure LangGraph `AsyncSqliteSaver` with `LANGGRAPH_STRICT_MSGPACK=true` and store only plain JSON/msgpack primitives in `SupportAgentState`.

## 6. Build Slice Status

- [x] **Slice 1:** Walking skeleton, SQLite WAL schema & atomic queue, seed data, PII-redacted tracer, thin SSE UI, and passing evals (`E01`, `E02`).
- [x] **Slice 2:** 24 Markdown policy docs, Hybrid FTS5 + `sqlite-vec` RRF indexer, `policy_mcp`, SDK-isolated 2-model Gemini cascade, LangGraph skeleton + `AsyncSqliteSaver`, `input_guard` first-turn human escalation, and passing evals (`E03`–`E05`).
- [ ] **Slice 3 (Next):** Simulated auth continuity, `store_ops_mcp` (authenticated read-only order/shipment/eligibility tools), `tool_search` deferred loading with tail-appended schemas, line-item tracking, and evals (`E06`–`E09`).
- [ ] **Slice 4:** Mutating tools inside `store_ops_mcp` (`cancel_order_items`, `issue_refund`), deterministic `policy_and_risk_gate`, transactional idempotency, LangGraph `interrupt()` HITL + Manager Review UI, `post_action_verifier`, and evals (`E10`–`E20`).
- [ ] **Slice 5:** Full eval CLI (`evals.run`, `pass^3`, opt-in calibrated binary `--judge`), open/axial trace error analysis, and v1 benchmark log.