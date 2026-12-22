# AGENTS.md — E-Commerce Customer Support Service Agent

Living engineering context for human contributors and coding agents. Full specifications live in `docs/scope-and-requirements.md`, `docs/design.md`, `docs/adr.md`, and `docs/evaluation.md`.

## 1. Project Overview & Constraints

- **Domain:** Embedded customer support agent for **VoltCraft Electronics** supporting Guest policy Q&A, authenticated line-item order operations, deterministic safety gates, and Manager HITL approvals.
- **Core Philosophy:** Genuinely agentic inside the reasoning/tool loop (`LangGraph`), surrounded by deterministic Python code gates for ownership, financial limits, idempotency, and escalation.
- **Environment Constraints (v1):** Windows laptop (16 GB RAM, ~6 GB free), **no Docker/Redis/Postgres in v1**, free-tier cloud LLM APIs only, lightweight local CPU embeddings.

## 2. Locked Stack & Model Cascade

- **Runtime & Tooling:** Python 3.12 managed by `uv` (`pyproject.toml` + `uv.lock`), `src/support_agent/` package layout, `ruff` (line length 100), `pytest` + `pytest-asyncio`.
- **Two-Process Split:** Process 1 (`api.py`, FastAPI + SSE + `/manager` portal + HMAC Bearer RBAC) and Process 2 (`worker.py`, async polling worker handling `CHAT_TURN` and `RESUME_HITL`) communicating through SQLite WAL.
- **Persistence:** Unified SQLite in WAL mode (`data/store.db` for storefront, queue, idempotency, handoffs, hybrid policy index, audit, traces; separate `data/checkpoints.db` for LangGraph `AsyncSqliteSaver`).
- **2-Model Free-Tier Cascade + Fallback (via `google-genai` inside `llm/gateway.py`):**
  - `triage_model`: `gemini-3.5-flash-lite` (`MINIMAL`/`LOW` thinking) for structured routing.
  - `agent_model`: `gemini-4-hydrogen` (`LOW`/`MEDIUM` thinking; `MINIMAL` rejected) for multi-step reasoning & tool use.
  - `agent_fallback_model`: `gemini-3.8-flash` (automatic failover on daily `429` RPD exhaustion or exhausted transient `429`/`503` retries; never double-spends on `504`/timeout).
  - **Resilience Tuning (SSOT in `config.py`):** `llm_timeout_seconds=90.0`, `llm_timeout_max_retries=0`, `llm_max_retries=3`, `job_lease_seconds=180`, SDK `HttpRetryOptions(attempts=1)` so `GeminiGateway` is the single retry owner.
  - **Gemini 4 API Hygiene:** Omit `temperature`, `top_p`, and `top_k`; steer reasoning via `thinking_level`; preserve `thought_signature` across multi-turn function calls.
- **Tool Layer:** Local `fastmcp` stdio servers:
  - `policy_mcp`: read-only for all roles (`search_policy`, `get_policy_section`).
  - `store_ops_mcp`: authenticated read-only (`get_orders`, `get_order_details`, `get_shipment_status`, `check_return_eligibility`, `get_refund_history`) + transactional mutating tools (`cancel_order_items`, `issue_refund` under `BEGIN IMMEDIATE` with idempotency-first checks and server-side pricing), physically unbound on `guest_graph` and loaded lazily via frozen-prefix `tool_search` + `call_discovered_tool`.
- **Deterministic Safety Gates & HITL:** `policy_and_risk_gate` (`BLOCK` → `PAUSE_HITL` → `REQUIRE_CONFIRM`), strict single-token yes/no `confirmation_handler` (0 LLM calls, bounded reprompts), replay-safe LangGraph `interrupt()` + `Command(resume=...)` in `hitl_pause`, and `post_action_verifier` re-reading live `store.db` before confirming mutations.
- **Policy RAG:** 24 Markdown policy docs (48 heading-scoped chunks) in `data/policies/` indexed in SQLite FTS5 (BM25, 3x `section_title` boost) + `sqlite-vec` (384-d `BAAI/bge-small-en-v1.5` via `fastembed`) fused via RRF, top-4 chunks, `0.71` cosine similarity fail-closed floor (`INSUFFICIENT_POLICY_COVERAGE`).

## 3. Standard Commands

```powershell
# Quality & offline tests (default: 0 live API calls, skips @pytest.mark.live_llm)
uv run ruff check .
uv run ruff format .
uv run pytest -v

# Opt-in live Gemini smoke tests (uses free-tier RPD quota)
uv run pytest -v -s -m live_llm -k "slice4"
uv run pytest -v -s -m live_llm

# Reset & seed local storefront DB / policy corpus / hybrid index
uv run python -m support_agent.db.seed
uv run python -m support_agent.rag.seed_policies
uv run python -m support_agent.rag.indexer

# Run two-process app locally (2 separate terminals)
# Customer UI: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)  |  Manager Portal: [http://127.0.0.1:8000/manager](http://127.0.0.1:8000/manager)
uv run uvicorn support_agent.api:app --reload --port 8000
uv run python -m support_agent.worker
```

## 4. Repository Map (Current — Post-Slice 4)

```text
customer-support-service-agent/
├── AGENTS.md                            # Living architecture & slice handoff context
├── README.md                            # Project overview, setup, and architecture guide
├── .env.example                         # Environment template (GEMINI_API_KEY, AUTH_TOKEN_SECRET)
├── data/
│   └── policies/                        # 24 VoltCraft Electronics Markdown policy files
├── docs/                                # Locked specs (scope, design, ADRs, evaluation)
├── src/support_agent/
│   ├── config.py                        # SSOT pydantic-settings (Settings, get_settings)
│   ├── clock.py                         # Clock Protocol, SystemClock, FakeClock
│   ├── auth.py                          # Stdlib HMAC-SHA256 Bearer RBAC + seeded mgr_01
│   ├── api.py                           # FastAPI HTTP/SSE, /manager, RBAC, HITL decision & locks
│   ├── worker.py                        # Async SQLite worker (CHAT_TURN + RESUME_HITL)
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
│   │   ├── policy_client.py             # PolicyToolClient Protocol + StdioPolicyMCPClient
│   │   ├── store_ops_server.py          # Authenticated read + transactional write fastmcp server
│   │   └── store_ops_client.py          # StoreOpsToolClient Protocol + 9-param server injection
│   ├── llm/
│   │   └── gateway.py                   # LLMGateway Protocol + GeminiGateway (cascade, timeouts, fallback)
│   ├── agent/
│   │   ├── prompts.py                   # Frozen KV-cache-safe prompts + 5 sorted core tool schemas
│   │   ├── tool_registry.py             # Deterministic deferred tool matcher + namespace aliases
│   │   ├── guards.py                    # Deterministic input_guard + replay-safe handoff_packets writer
│   │   ├── policy_gate.py               # Deterministic policy_and_risk_gate, strict yes/no & verifier
│   │   └── graph.py                     # LangGraph state machine, interrupt() HITL & turn/resume runners
│   ├── observability/
│   │   ├── redactor.py                  # Luhn card + secret/SSN/email PII scrubber
│   │   └── tracer.py                    # Tracer Protocol + LocalTracer (SQLite + JSONL)
│   └── web/
│       ├── index.html                   # Customer Chat (tab-scoped Bearer, HITL poll) + Traces UI
│       └── manager.html                 # Dedicated /manager Store Manager Review Portal
└── tests/
    ├── conftest.py                      # Skips @pytest.mark.live_llm by default (0 quota)
    ├── test_slice1_evals.py             # Seed, E01 (queue/lease), E02 (PII redaction)
    ├── test_slice2_rag.py               # Hybrid RAG Hit@4 + fail-closed floor
    ├── test_slice2_mcp_and_gateway.py   # policy_mcp stdio + gateway resilience + live cascade smoke
    ├── test_slice2_evals.py             # E03 (Guest RAG), E04 (fail-closed), E05 (human handoff)
    ├── test_slice3_store_ops_mcp.py     # store_ops_mcp stdio, IDOR, sanitizer, FakeClock boundaries
    ├── test_slice3_evals.py             # tool_registry, E07, E08, E09, loop cap + live Slice 3 smoke
    ├── test_slice3_continuity.py        # E06 (Guest-to-Logged-In continuity) + 403 thread hijack
    ├── test_slice4_store_ops_writes.py  # Transactional writes, idempotency replay/conflict, rollups
    ├── test_slice4_policy_gate_evals.py # Strict yes/no, TOCTOU refusal, E10-E13, E18-E20
    ├── test_slice4_hitl_evals.py        # LangGraph interrupt()/Command(resume), RBAC, E14-E17
    └── test_slice4_live_smoke.py        # Opt-in live Gemini E14 HITL pause + Manager approve smoke
```

## 5. Non-Negotiable Architectural Invariants

1. **SSOT & Ports/Adapters:** All tunable thresholds, policy limits (`return_window_days=14`, `auto_refund_max_cents=5000`, `refund_velocity_window_days=90`, `refund_velocity_max_auto_refunds=2`, `confirmation_max_reprompts=1`), RBAC token settings (`auth_token_secret`, `auth_token_ttl_seconds`), model names, timeout/retry knobs, and loop budgets live exclusively in `Settings` (`config.py`) and are injected via `from_settings()`. External SDKs sit behind `Protocol` seams (`Clock`, `Tracer`, `LLMGateway`, `PolicyToolClient`, `StoreOpsToolClient`).
2. **SQLite Concurrency:** Always use `open_connection()` (`isolation_level=None`, `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout`). Pass `load_vec=True` only when touching `policy_chunks_vec`. Wrap all writes in explicit `BEGIN IMMEDIATE ... COMMIT / ROLLBACK`, checking `idempotency_keys` first inside mutating write transactions.
3. **Money & Time:** Store all currency amounts as `INTEGER` cents (`*_cents`). Recompute refund amounts strictly from live `order_items.unit_price_cents` (never trust LLM amounts). Inject `Clock` (`Protocol`) for all timestamps and token TTLs, pass `as_of_utc` across MCP subprocess boundaries, and format with `format_utc()`.
4. **Observability Chokepoint:** All runtime/eval telemetry must flow through `LocalTracer.record_trace()` so PII redaction runs automatically before hitting SQLite or `logs/runtime.jsonl`.
5. **Security, RBAC & Isolation:** Physically unbind `store_ops_mcp` on `guest_graph`; strip all 9 server-injected parameters (`customer_id`, `as_of_utc`, `idempotency_key`, `approved_by`, `thread_id`, `actor_type`, `actor_id`, `rule_applied`, `override_amount_cents`) from LLM-facing schemas and untrusted arguments; enforce `WHERE ... AND customer_id = ?` in SQL; wrap untrusted DB text (`gift_note`) in `<untrusted_order_data>` delimiters; enforce `403` thread ownership and `409` `PAUSED_HITL` chat locks in `api.py`; enforce `require_manager` (`401`/`403`) on all `/api/manager/*` endpoints.
6. **Confirm-Before-Commit & Replay-Safe HITL:** Active `pending_confirmation` drafts accept strict single-token yes/no only (0 LLM calls, bounded reprompts, no human-escalation detour). `hitl_pause` writes deterministic `packet_id` rows via `create_or_get_handoff_packet` before calling `interrupt()` so `Command(resume=...)` replays create zero duplicate packets or spans. `post_action_verifier` runs only on claimed-`OK` commits; expected Turn-2 business refusals (`BLOCKED`/`NOT_FOUND`) return a truthful refusal without escalating.
7. **KV-Cache Hygiene (Option A Frozen Prefix):** Keep system prompt + key-sorted 5 core tool schemas (`call_discovered_tool`, `escalate_to_human`, `get_policy_section`, `search_policy`, `tool_search`) frozen at token 0; append discovered schemas in tail `tool` results and `[Session date: YYYY-MM-DD]` at the tail of authenticated user messages; keep `active_tools` sticky per thread.
8. **Checkpoint Hardening:** Configure LangGraph `AsyncSqliteSaver` with `LANGGRAPH_STRICT_MSGPACK=true` and store only plain JSON/msgpack primitives in `SupportAgentState`.
9. **Slice 5 Hardening Backlog:** Enforce Bearer authentication on `POST /api/chat` (for customer role), `GET /api/threads/{thread_id}/latest-resume`, and `GET /api/traces` (closing legacy unauthenticated test fallbacks), and document all final Slice 4–5 auth & eval decisions in `docs/adr.md`.

## 6. Build Slice Status

- [x] **Slice 1:** Walking skeleton, SQLite WAL schema & atomic queue, seed data, PII-redacted tracer, thin SSE UI, and passing evals (`E01`, `E02`).
- [x] **Slice 2:** 24 Markdown policy docs, Hybrid FTS5 + `sqlite-vec` RRF indexer, `policy_mcp`, SDK-isolated 2-model Gemini cascade, LangGraph skeleton + `AsyncSqliteSaver`, `input_guard` first-turn human escalation, and passing evals (`E03`–`E05`).
- [x] **Slice 3:** Authenticated read-only `store_ops_mcp`, Option A frozen-prefix `tool_search` + `call_discovered_tool`, physical Guest/Auth graph split, simulated login (`POST /api/auth/login`) with Guest-to-Logged-In `pending_intent` auto-resume, gateway timeout/RPD fallback hardening, `@pytest.mark.live_llm` split, and passing evals (`E06`–`E09`).
- [x] **Slice 4:** Transactional mutating `store_ops_mcp` tools (`cancel_order_items`, `issue_refund` with idempotency-first `BEGIN IMMEDIATE` & server-side pricing), deterministic `policy_and_risk_gate`, strict single-token yes/no confirmation, `post_action_verifier`, replay-safe LangGraph `interrupt()` + `Command(resume=...)` HITL, dedicated `/manager` portal + HMAC Bearer RBAC (`mgr_01`), and passing evals (`E10`–`E20`; **70** offline + **4** opt-in `@pytest.mark.live_llm`).
- [ ] **Slice 5 (Next):** Full eval CLI (`evals.run`, `--slice`, `--tag critical --trials 3` for `pass^3`, opt-in calibrated binary `--judge --limit N`, `logs/eval_report.json`), Local Telemetry UI polish (token rollups, cache hit ratio, shadow cost, audit ledger tab), Bearer auth hardening on `/api/chat`, `latest-resume`, and `/api/traces`, open/axial trace error analysis, `docs/adr.md` & `docs/evaluation.md` v1 baseline update, and final `README.md` polish.