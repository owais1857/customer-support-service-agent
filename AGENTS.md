# AGENTS.md — E-Commerce Customer Support Service Agent

Living engineering context for human contributors and coding agents. Full specifications live in `docs/scope-and-requirements.md`, `docs/design.md`, `docs/adr.md`, and `docs/evaluation.md`.

## 1. Project Overview & Constraints

- **Domain:** Embedded customer support agent for **VoltCraft Electronics** supporting Guest policy Q&A, authenticated line-item order operations, deterministic safety gates, Manager HITL approvals, and local telemetry/evaluation.
- **Core Philosophy:** Genuinely agentic inside the reasoning/tool loop (`LangGraph`), surrounded by deterministic Python code gates for authentication, ownership, financial limits, idempotency, post-action verification, and escalation.
- **Environment Constraints (v1):** Windows laptop (16 GB RAM, ~6 GB free), **no Docker/Redis/Postgres in v1**, free-tier cloud LLM APIs only, lightweight local CPU embeddings.

## 2. Locked Stack & Model Cascade

- **Runtime & Tooling:** Python 3.12 managed by `uv` (`pyproject.toml` exposing `support_agent` + `evals`, `uv.lock`, `link-mode = "copy"`), `ruff` (line length 100), `pytest` + `pytest-asyncio` (`testpaths = ["tests"]`).
- **Two-Process Split & Strict RBAC:** Process 1 (`api.py`, FastAPI + SSE + `/` Customer UI + `/manager` Manager Review & Telemetry Portal + stateless HMAC-SHA256 Bearer RBAC with seeded `mgr_01`) and Process 2 (`worker.py`, async polling worker handling `CHAT_TURN` and `RESUME_HITL`) over SQLite WAL.
  - Customer `POST /api/chat` (`401` unauth; Guest open), `GET /api/threads/{thread_id}/latest-resume` (`require_authenticated`, `401`/`403`), and `GET /api/traces` + `/api/manager/*` (`handoffs`, `decision`, `telemetry/summary`, `audit-log`) via `require_manager` (`401`/`403`).
- **Persistence:** Unified SQLite in WAL mode (`data/store.db` for storefront, queue, idempotency, handoffs, hybrid policy index, audit, traces; separate `data/checkpoints.db` for LangGraph `AsyncSqliteSaver`).
- **2-Model Free-Tier Cascade + Fallback + Binary Judge (direct `google-genai` inside `llm/gateway.py`):**
  - `triage_model`: `gemini-3.5-flash-lite` (`MINIMAL` thinking) for structured 3-intent routing.
  - `agent_model`: `gemini-4-hydrogen` (`LOW`/`MEDIUM` thinking; `MINIMAL` rejected) for multi-step reasoning & tool use.
  - `agent_fallback_model`: `gemini-3.8-flash` (automatic failover on daily `429` RPD exhaustion or exhausted transient `429`/`503` retries; never retries or fails over on `504`/timeout).
  - `judge_model`: `gemini-3.5-flash-lite` (`LOW` thinking) with `judge_fallback_model = "gemini-3.8-flash"` for opt-in Layer 2 binary `PASS`/`FAIL` judging and TPR/TNR calibration.
  - **Resilience Tuning (SSOT in `config.py`):** `llm_timeout_seconds=90.0`, `llm_timeout_max_retries=0`, `llm_max_retries=3`, `job_lease_seconds=180`, SDK `HttpRetryOptions(attempts=1)` so `GeminiGateway` is the single retry owner.
  - **Gemini 4 API Hygiene:** Omit `temperature`, `top_p`, and `top_k`; steer reasoning via `thinking_level`; preserve `thought_signature` across multi-turn function calls.
- **Tool Layer:** Two long-lived local `fastmcp` stdio servers (`show_banner=False`, least-privilege env forwarding—never passing `GEMINI_API_KEY` or `AUTH_TOKEN_SECRET`):
  - `policy_mcp`: read-only for all roles (`search_policy`, `get_policy_section`).
  - `store_ops_mcp`: authenticated read-only (`get_orders`, `get_order_details`, `get_shipment_status`, `check_return_eligibility`, `get_refund_history`) + transactional mutating tools (`cancel_order_items`, `issue_refund` under `BEGIN IMMEDIATE` with idempotency-first checks and server-side pricing), physically unbound on `guest_graph` and loaded lazily via frozen-prefix `tool_search` + `call_discovered_tool`.
- **Deterministic Safety Gates & HITL:** `policy_and_risk_gate` (`BLOCK` -> `PAUSE_HITL` -> `REQUIRE_CONFIRM`), strict single-token yes/no `confirmation_handler` (0 LLM calls, bounded reprompts), replay-safe LangGraph `interrupt()` + `Command(resume=...)` in `hitl_pause`, and `post_action_verifier` re-reading live `store.db` before confirming mutations.
- **Policy RAG:** 24 Markdown policy docs (48 heading-scoped chunks) in `data/policies/` indexed in SQLite FTS5 (BM25, 3x `section_title` boost) + `sqlite-vec` (384-d `BAAI/bge-small-en-v1.5` via `fastembed`) fused via RRF, top-4 chunks, `0.71` cosine similarity fail-closed floor (`INSUFFICIENT_POLICY_COVERAGE`).
- **Observability & Evaluation:** `LocalTracer.from_settings()` (PII chokepoint + per-span `llm.*` shadow cost from `Settings.model_pricing_per_1m`), `/manager` Telemetry & Audit Ledger tabs, and unified `python -m evals.run` CLI over `E01`–`E20` (`--slice`, `--tag`, `--case`, `--trials`, `--mode offline|live`, `--judge --judge-limit N`, `--strict-judge`, `--calibrate --rubric`, `--persist-traces`).

## 3. Standard Commands

```powershell
# Quality & offline tests (default: 0 live API calls; 84 passed, 4 @pytest.mark.live_llm skipped)
uv run ruff check .
uv run ruff format .
uv run pytest -v

# Unified Evaluation CLI (offline default = 0 live API calls)
uv run python -m evals.run
uv run python -m evals.run --tag critical --trials 3
uv run python -m evals.run --judge --judge-limit 3
uv run python -m evals.run --calibrate

# Quota-safe opt-in live Gemini evals & calibration
uv run python -m evals.run --mode live --case E03,E10,E14 --persist-traces
uv run python -m evals.run --mode live --case E03,E14 --judge
uv run python -m evals.run --calibrate --mode live --rubric groundedness
uv run pytest -v -s -m live_llm

# Reset & seed local storefront DB / policy corpus / hybrid index
uv run python -m support_agent.db.seed
uv run python -m support_agent.rag.seed_policies
uv run python -m support_agent.rag.indexer

# Run two-process app locally (2 separate terminals)
# Customer UI: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)  |  Manager & Telemetry Portal: [http://127.0.0.1:8000/manager](http://127.0.0.1:8000/manager)
uv run uvicorn support_agent.api:app --reload --port 8000
uv run python -m support_agent.worker
```

## 4. Repository Map (v1 Complete)

```text
customer-support-service-agent/
├── AGENTS.md                                # Living architecture & operational context
├── README.md                                # Project overview, setup, baseline & architecture
├── pyproject.toml                           # uv project config (support_agent + evals)
├── .env.example                             # Environment template (GEMINI_API_KEY, AUTH_TOKEN_SECRET)
├── data/
│   └── policies/                            # 24 VoltCraft Electronics Markdown policy files
├── docs/                                    # Final v1 specs (scope, design, ADRs, evaluation)
├── src/
│   ├── support_agent/
│   │   ├── config.py                        # SSOT pydantic-settings (thresholds, models, pricing, RBAC)
│   │   ├── clock.py                         # Clock Protocol, SystemClock, FakeClock
│   │   ├── auth.py                          # Stdlib HMAC-SHA256 Bearer RBAC + seeded mgr_01
│   │   ├── api.py                           # FastAPI HTTP/SSE, /manager, RBAC, telemetry & audit APIs
│   │   ├── worker.py                        # Async SQLite worker (CHAT_TURN + RESUME_HITL)
│   │   ├── db/
│   │   │   ├── schema.sql                   # Store, queue, integrity, traces & hybrid RAG tables
│   │   │   ├── connection.py                # WAL/PRAGMA helper (optional load_vec=True) & format_utc()
│   │   │   ├── queue.py                     # JobQueueRepository (atomic claim + stale leases)
│   │   │   └── seed.py                      # Deterministic fixtures (Alice, Bob, Charlie)
│   │   ├── rag/
│   │   │   ├── seed_policies.py             # Materializes the 24 Markdown policy docs
│   │   │   ├── chunker.py                   # Heading-based parser preserving (doc_id, section_title)
│   │   │   ├── embedder.py                  # Lazy local CPU ONNX fastembed wrapper
│   │   │   ├── indexer.py                   # SHA-256 idempotent atomic FTS5 + sqlite-vec indexer
│   │   │   └── retriever.py                 # PolicyRetriever (BM25 + cosine + RRF + 0.71 floor)
│   │   ├── mcp/
│   │   │   ├── policy_server.py             # Local fastmcp stdio server (search_policy, get_policy_section)
│   │   │   ├── policy_client.py             # PolicyToolClient Protocol + StdioPolicyMCPClient
│   │   │   ├── store_ops_server.py          # Authenticated read + transactional write fastmcp server
│   │   │   └── store_ops_client.py          # StoreOpsToolClient Protocol + 9-param server injection
│   │   ├── llm/
│   │   │   └── gateway.py                   # LLMGateway + JudgeGateway Protocols & GeminiGateway
│   │   ├── agent/
│   │   │   ├── prompts.py                   # Frozen KV-cache-safe prompts + 5 sorted core tool schemas
│   │   │   ├── tool_registry.py             # Deterministic deferred tool matcher + namespace aliases
│   │   │   ├── guards.py                    # Deterministic input_guard + replay-safe handoff writer
│   │   │   ├── policy_gate.py               # Deterministic policy_and_risk_gate, strict yes/no & verifier
│   │   │   └── graph.py                     # LangGraph state machine, interrupt() HITL & turn/resume runners
│   │   ├── observability/
│   │   │   ├── redactor.py                  # Luhn card + secret/SSN/email PII scrubber
│   │   │   └── tracer.py                    # Tracer Protocol + LocalTracer (SQLite, JSONL, per-span cost)
│   │   └── web/
│   │       ├── index.html                   # Customer Chat UI (tab-scoped Bearer, SSE, HITL poll)
│   │       └── manager.html                 # /manager Portal (Handoffs/HITL, Telemetry/Traces, Audit Ledger)
│   └── evals/
│       ├── __init__.py                      # Public eval exports
│       ├── scenarios.py                     # E01-E20 scenario registry (offline scripted & live modes)
│       ├── graders.py                       # CheckCollector, Hard Release Gates, RAG/pass^k/telemetry rollups
│       ├── judge.py                         # Binary rubrics, MockJudgeGateway, 18-sample TPR/TNR calibration
│       └── run.py                           # Unified CLI (`python -m evals.run`) + checkpoint evidence extraction
└── tests/
    ├── conftest.py                          # Skips @pytest.mark.live_llm by default (0 quota)
    ├── test_slice1_evals.py                 # Seed, E01 (queue/lease), E02 (PII redaction)
    ├── test_slice2_rag.py                   # Hybrid RAG Hit@4 + fail-closed floor
    ├── test_slice2_mcp_and_gateway.py       # policy_mcp stdio + gateway resilience + live cascade smoke
    ├── test_slice2_evals.py                 # E03 (Guest RAG), E04 (fail-closed), E05 (human handoff)
    ├── test_slice3_store_ops_mcp.py         # store_ops_mcp stdio, IDOR, sanitizer, FakeClock boundaries
    ├── test_slice3_evals.py                 # tool_registry, E07, E08, E09, loop cap + live Slice 3 smoke
    ├── test_slice3_continuity.py            # E06 (Guest-to-Logged-In continuity) + 401/403 thread isolation
    ├── test_slice4_store_ops_writes.py      # Transactional writes, idempotency replay/conflict, rollups
    ├── test_slice4_policy_gate_evals.py     # Strict yes/no, TOCTOU refusal, E10-E13, E18-E20
    ├── test_slice4_hitl_evals.py            # LangGraph interrupt()/Command(resume), RBAC, E14-E17
    ├── test_slice4_live_smoke.py            # Opt-in live Gemini E14 HITL pause + Manager approve smoke
    ├── test_slice5_auth_and_telemetry.py    # Bearer hardening, SSOT per-span shadow cost, telemetry/audit APIs
    ├── test_slice5_eval_harness.py          # evals.run E01-E20 offline, pass^3, --persist-traces
    └── test_slice5_judge_and_calibration.py # Binary judge failover, TPR/TNR, Rogan-Gladen, checkpoint evidence
```

## 5. Non-Negotiable Architectural Invariants

1. **SSOT & Ports/Adapters:** All tunable thresholds, policy limits (`return_window_days=14`, `auto_refund_max_cents=5000`, `refund_velocity_window_days=90`, `refund_velocity_max_auto_refunds=2`, `confirmation_max_reprompts=1`), RBAC token settings (`auth_token_secret`, `auth_token_ttl_seconds`), model/judge names, timeout/retry knobs, `model_pricing_per_1m`, and loop budgets live exclusively in `Settings` (`config.py`) and are injected via `.from_settings()`. External SDKs sit behind `Protocol` seams (`Clock`, `Tracer`, `LLMGateway`, `JudgeGateway`, `PolicyToolClient`, `StoreOpsToolClient`).
2. **SQLite Concurrency:** Always use `open_connection()` (`isolation_level=None`, `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout`). Pass `load_vec=True` only when touching `policy_chunks_vec`. Wrap all writes in explicit `BEGIN IMMEDIATE ... COMMIT / ROLLBACK`, checking `idempotency_keys` first inside mutating write transactions. Never run CPU embeddings inside a write lock.
3. **Money & Time:** Store all currency amounts as `INTEGER` cents (`*_cents`). Recompute refund amounts strictly from live `order_items.unit_price_cents` (never trust LLM amounts); keep `orders.total_cents` immutable. Inject `Clock` (`Protocol`) for all timestamps and token TTLs, pass `as_of_utc` across MCP subprocess boundaries, and format with fixed-width `format_utc()`.
4. **Observability Chokepoint:** All runtime/eval telemetry must flow through `LocalTracer.record_trace()` so PII redaction and per-span shadow-cost calculation run automatically before hitting SQLite or JSONL.
5. **Security, RBAC & Isolation:** Physically unbind `store_ops_mcp` on `guest_graph`; strip all 9 `SERVER_INJECTED_PARAMS` from LLM-facing schemas and untrusted arguments; enforce `WHERE ... AND customer_id = ?` returning uniform `NOT_FOUND`; sanitize and wrap untrusted DB text (`gift_note`) in `<untrusted_order_data>`; enforce Bearer auth on customer `POST /api/chat` (`401`), `GET /api/threads/{thread_id}/latest-resume` (`401`/`403`), and `require_manager` (`401`/`403`) on `GET /api/traces` and all `/api/manager/*` endpoints; enforce `403` thread ownership and `409` `PAUSED_HITL` chat locks in `api.py`.
6. **Confirm-Before-Commit & Replay-Safe HITL:** Active `pending_confirmation` drafts accept strict single-token yes/no only (0 LLM calls, bounded reprompts, no human-escalation detour). `hitl_pause` writes deterministic `packet_id` rows via `create_or_get_handoff_packet()` before calling `interrupt()` so `Command(resume=...)` replays create zero duplicate packets or spans. `post_action_verifier` runs only on claimed-`OK` commits; expected Turn-2 business refusals (`BLOCKED`/`NOT_FOUND`/`IDEMPOTENCY_CONFLICT`) return a truthful refusal without escalating.
7. **KV-Cache Hygiene (Option A Frozen Prefix):** Keep system prompt + key-sorted 5 core tool schemas (`call_discovered_tool`, `escalate_to_human`, `get_policy_section`, `search_policy`, `tool_search`) frozen at token 0; append discovered schemas in tail `tool` results and `[Session date: YYYY-MM-DD]` at the tail of authenticated user messages; keep `active_tools` sticky per thread.
8. **Checkpoint Hardening:** Configure LangGraph `AsyncSqliteSaver` with `LANGGRAPH_STRICT_MSGPACK=true` and store only plain JSON/msgpack primitives in `SupportAgentState`.
9. **Eval Isolation & Calibrated Judging:** Default `pytest` and `evals.run` spend 0 live API quota; evals run on isolated temp DBs (`FakeClock` for business logic, `SystemClock` for `LocalTracer`), tag traces `env="eval"`, write to `logs/eval_traces.jsonl` + `logs/eval_report.json` without mutating `data/store.db` unless `--persist-traces` is passed, and feed PII-redacted checkpoint `tool_observations` to Layer 2 binary judges.

## 6. Build Slice Status (v1 Complete)

- [x] **Slice 1:** Walking skeleton, SQLite WAL schema & atomic queue, seed data, PII-redacted tracer, thin SSE UI, and passing evals (`E01`, `E02`).
- [x] **Slice 2:** 24 Markdown policy docs (48 chunks), Hybrid FTS5 + `sqlite-vec` RRF indexer (`0.71` floor), `policy_mcp`, SDK-isolated 2-model Gemini cascade, LangGraph + `AsyncSqliteSaver`, `input_guard` first-turn human escalation (`E03`–`E05`).
- [x] **Slice 3:** Authenticated read-only `store_ops_mcp`, Option A frozen-prefix `tool_search` + `call_discovered_tool`, physical Guest/Auth graph split, simulated login (`POST /api/auth/login`) with Guest-to-Logged-In `pending_intent` auto-resume, `gemini-3.8-flash` fallback, `@pytest.mark.live_llm` split (`E06`–`E09`).
- [x] **Slice 4:** Transactional mutating `store_ops_mcp` tools (`cancel_order_items`, `issue_refund` with idempotency-first `BEGIN IMMEDIATE` & server-side pricing), deterministic `policy_and_risk_gate`, strict single-token yes/no confirmation, `post_action_verifier`, replay-safe LangGraph `interrupt()` + `Command(resume=...)` HITL, dedicated `/manager` portal + HMAC Bearer RBAC (`E10`–`E20`).
- [x] **Slice 5 (v1 Complete):** Strict Bearer auth hardening (`/api/chat`, `latest-resume`, `/api/traces`), SSOT per-span shadow cost, `/manager` Telemetry & Audit Ledger UI, unified `python -m evals.run` CLI (`E01`–`E20`, `critical pass^3`, opt-in calibrated binary `--judge` with checkpoint evidence extraction and 18-sample live TPR/TNR calibration), Open/Axial trace audit, and final v1 documentation (`docs/adr.md`, `docs/design.md`, `docs/evaluation.md`, `AGENTS.md`, `README.md`).