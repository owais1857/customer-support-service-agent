# AGENTS.md — E-Commerce Customer Support Service Agent

Living engineering context for human contributors and coding agents. Full specifications live in `docs/scope-and-requirements.md`, `docs/design.md`, `docs/adr.md`, and `docs/evaluation.md`.

## 1. Project Overview & Constraints

- **Domain:** Embedded customer support agent for an electronics & accessories storefront supporting Guest policy Q&A, authenticated line-item order operations, deterministic safety gates, and Manager HITL approvals.
- **Core Philosophy:** Genuinely agentic inside the reasoning/tool loop (`LangGraph`), surrounded by deterministic Python code gates for ownership, financial limits, idempotency, and escalation.
- **Environment Constraints (v1):** Windows laptop (16 GB RAM, ~6 GB free), **no Docker/Redis/Postgres in v1**, free-tier cloud LLM APIs only, lightweight local CPU embeddings.

## 2. Locked Stack & Model Cascade

- **Runtime & Tooling:** Python 3.12 managed by `uv` (`pyproject.toml` + `uv.lock`), `src/support_agent/` package layout, `ruff` (line length 100), `pytest` + `pytest-asyncio`.
- **Two-Process Split:** Process 1 (`api.py`, FastAPI + SSE) and Process 2 (`worker.py`, async polling worker) communicating through SQLite WAL.
- **Persistence:** Unified SQLite in WAL mode (`data/store.db` for storefront, queue, hybrid policy index, audit, traces; separate `data/checkpoints.db` for LangGraph `AsyncSqliteSaver`).
- **2-Model Free-Tier Cascade:**
  - `triage_model`: `gemini-3.5-flash-lite` (`MINIMAL`/`LOW` thinking) for routing & simple policy Q&A.
  - `agent_model`: `gemini-4-hydrogen` (`LOW`/`MEDIUM` thinking) for multi-step reasoning & tool use.
  - **Gemini 4 API Hygiene:** Omit `temperature`, `top_p`, and `top_k` on `gemini-4-hydrogen`; steer reasoning via `thinking_level`.
- **Tool Layer:** Local `fastmcp` stdio servers (`policy_mcp` read-only for all roles; `store_ops_mcp` authenticated only, deferred via `tool_search`).
- **Policy RAG (Slice 2):** 20–30 Markdown policy docs indexed in SQLite FTS5 (BM25) + `sqlite-vec` (384-d local CPU embeddings) fused via RRF, top-4 chunks, relevance-floor fail-closed.

## 3. Standard Commands

```powershell
# Quality & tests
uv run ruff check .
uv run ruff format .
uv run pytest -v

# Reset & seed local storefront DB
uv run python -m support_agent.db.seed

# Run two-process app locally (2 separate terminals)
uv run uvicorn support_agent.api:app --reload --port 8000
uv run python -m support_agent.worker
```

## 4. Repository Map (Current)

```text
customer-support-service-agent/
├── docs/                                # Locked specs (scope, design, ADRs, evaluation)
├── src/support_agent/
│   ├── config.py                        # Typed pydantic-settings (Settings, get_settings)
│   ├── clock.py                         # Clock Protocol, SystemClock, FakeClock
│   ├── api.py                           # FastAPI HTTP/SSE server & thin UI routes
│   ├── worker.py                        # Async SQLite queue worker loop
│   ├── db/
│   │   ├── schema.sql                   # All store, queue, integrity & trace tables
│   │   ├── connection.py                # WAL/PRAGMA connection helper & format_utc()
│   │   ├── queue.py                     # JobQueueRepository (atomic claim + stale leases)
│   │   └── seed.py                      # Deterministic fixtures (Alice, Bob, Charlie)
│   ├── observability/
│   │   ├── redactor.py                  # Luhn card + secret/SSN/email PII scrubber
│   │   └── tracer.py                    # Tracer Protocol + LocalTracer (SQLite + JSONL)
│   └── web/
│       └── index.html                   # Thin vanilla HTML/JS Chat + Traces UI
└── tests/
    └── test_slice1_evals.py             # Seed, E01 (queue/lease), E02 (PII redaction)
```

## 5. Non-Negotiable Architectural Invariants

1. **SQLite Concurrency:** Always use `open_connection()` (`isolation_level=None`, `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout`). Wrap all writes in explicit `BEGIN IMMEDIATE ... COMMIT / ROLLBACK`.
2. **Money & Time:** Store all currency amounts as `INTEGER` cents (`*_cents`). Inject `Clock` (`Protocol`) for all timestamps and format with `format_utc()` (fixed-width UTC ISO-8601).
3. **Observability Chokepoint:** All runtime/eval telemetry must flow through `LocalTracer.record_trace()` so PII redaction runs automatically before hitting SQLite or `logs/runtime.jsonl`.
4. **Security & Policy Gates:** Server-inject `customer_id` from session context (never from LLM args); compute refund amounts server-side from `order_items.unit_price_cents`; enforce `≤ $50` auto-refund cap, 90-day velocity cap, and `PENDING` status checks in deterministic Python code.
5. **KV-Cache Hygiene:** Keep system prompt + core tool schemas frozen at the top; append discovered tool schemas (`tool_search`) at the tail; never inject live `HH:MM:SS` timestamps into the prefix.
6. **Checkpoint Hardening:** Configure LangGraph `AsyncSqliteSaver` with `LANGGRAPH_STRICT_MSGPACK=true`.

## 6. Build Slice Status

- [x] **Slice 1:** Walking skeleton, SQLite WAL schema & atomic queue, seed data, PII-redacted tracer, thin SSE UI, and passing evals (`E01`, `E02`).
- [ ] **Slice 2 (Next):** 20–30 Markdown policy docs, Hybrid FTS5 + `sqlite-vec` RRF indexer, `policy_mcp`, LangGraph skeleton + `AsyncSqliteSaver`, 2-model Gemini cascade, `input_guard` first-turn human escalation, and evals (`E03`–`E05`).
- [ ] **Slice 3:** Simulated auth continuity, `store_ops_mcp`, `tool_search` deferred loading, line-item tracking, and evals (`E06`–`E09`).
- [ ] **Slice 4:** Deterministic `policy_and_risk_gate`, transactional idempotency, LangGraph `interrupt()` HITL + Manager Review UI, `post_action_verifier`, and evals (`E10`–`E20`).
- [ ] **Slice 5:** Full eval CLI (`evals.run`, `pass^3`, opt-in calibrated binary `--judge`), open/axial trace error analysis, and v1 benchmark log.