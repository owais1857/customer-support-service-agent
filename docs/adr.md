# Architecture Decision Records (ADRs)

| Field | Value |
| :--- | :--- |
| **Format** | MADR-style (Context · Considered Options · Decision · Consequences) |
| **Version** | 1.0 (Final v1 Baseline) |
| **Related Docs** | [System Design Document](./design.md) · [Requirements & Scope](./scope-and-requirements.md) · [Evaluation Plan](./evaluation.md) |

## Decision Index

| ID | Title | Status |
| :--- | :--- | :--- |
| [ADR-001](#adr-001-two-model-free-tier-cascade-direct-sdk-gateway--resilience) | Two-Model Free-Tier Cascade, Direct SDK Gateway & Resilience | Accepted |
| [ADR-002](#adr-002-single-stateful-agent-frozen-prefix-tool_search--short-horizon-context) | Single Stateful Agent, Frozen-Prefix `tool_search` & Short-Horizon Context | Accepted |
| [ADR-003](#adr-003-langgraph-with-asyncsqlitesaver--physical-guestauth-graph-split) | LangGraph with `AsyncSqliteSaver` & Physical Guest/Auth Graph Split | Accepted |
| [ADR-004](#adr-004-long-lived-local-mcp-servers-fastmcp-over-stdio--server-side-isolation) | Long-Lived Local MCP Servers (`fastmcp` over `stdio`) & Server-Side Isolation | Accepted |
| [ADR-005](#adr-005-unified-sqlite-wal-persistence-raw-aiosqlite--deterministic-primitives) | Unified SQLite WAL Persistence, Raw `aiosqlite` & Deterministic Primitives | Accepted |
| [ADR-006](#adr-006-two-process-async-worker-topology-sse--login-continuity) | Two-Process Async Worker Topology, SSE & Login Continuity | Accepted |
| [ADR-007](#adr-007-local-hybrid-policy-rag-fts5--sqlite-vec--calibrated-071-fail-closed-floor) | Local Hybrid Policy RAG (FTS5 + `sqlite-vec`) & Calibrated `0.71` Fail-Closed Floor | Accepted |
| [ADR-008](#adr-008-local-otel-aligned-telemetry-pii-chokepoint--per-span-shadow-cost) | Local OTel-Aligned Telemetry, PII Chokepoint & Per-Span Shadow Cost | Accepted |
| [ADR-009](#adr-009-single-source-of-truth-configuration-settings--ports-and-adapters-di) | Single Source of Truth Configuration (`Settings`) & Ports-and-Adapters DI | Accepted |
| [ADR-010](#adr-010-idempotency-first-transactional-writes--truthful-post-action-verification) | Idempotency-First Transactional Writes & Truthful Post-Action Verification | Accepted |
| [ADR-011](#adr-011-policy-gate-precedence-strict-yesno-confirmation--replay-safe-hitl) | Policy Gate Precedence, Strict Yes/No Confirmation & Replay-Safe HITL | Accepted |
| [ADR-012](#adr-012-stateless-hmac-sha256-bearer-rbac--dedicated-manager-portal) | Stateless HMAC-SHA256 Bearer RBAC & Dedicated `/manager` Portal | Accepted |
| [ADR-013](#adr-013-offline-first-evaluation-harness--calibrated-binary-llm-as-a-judge) | Offline-First Evaluation Harness & Calibrated Binary LLM-as-a-Judge | Accepted |

---

## ADR-001: Two-Model Free-Tier Cascade, Direct SDK Gateway & Resilience

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
The agent runs on free-tier cloud LLMs (`gemini-4-hydrogen` capped at 20 RPD) while requiring multi-step tool calling, Gemini 4 wire hygiene (`thought_signature` round-tripping, no sampling params), exact token telemetry, and resilience against `429`/`503` spikes without hanging on unbounded SDK timeouts or burning RPD on `504` retries.

### Considered Options
1. **Direct `google-genai` SDK behind an `LLMGateway` / `JudgeGateway` Protocol** with a 2-model cascade (`gemini-3.5-flash-lite` + `gemini-4-hydrogen`), `gemini-3.8-flash` fallback, and split retry budgets.
2. **LangChain `ChatModel` wrappers** over a single frontier model with default SDK retries.
3. **Fail over to fallback on `504`/timeout** as well as `429`/`503`.

### Decision
Adopt **Option 1**:
- Assign `gemini-3.5-flash-lite` to `triage_model` (`MINIMAL` thinking) and `judge_model` (`LOW` thinking), and `gemini-4-hydrogen` to `agent_model` (`LOW`/`MEDIUM` thinking; `MINIMAL` rejected pre-request).
- Configure `agent_fallback_model` and `judge_fallback_model` to `gemini-3.8-flash`: fail over immediately on daily `429` RPD exhaustion (`PerDay`/`per day`) or after exhausted transient `429`/`503` retries (`llm_max_retries=3` with exponential backoff + jitter). Never retry or fail over on `504`/timeout (`llm_timeout_seconds=90.0`, `llm_timeout_max_retries=0`) to avoid double-spending RPD.
- Enforce `HttpRetryOptions(attempts=1)` + `asyncio.wait_for()` so `GeminiGateway` is the sole retry owner; omit `temperature`, `top_p`, and `top_k`; preserve base64-encoded `thought_signature` across multi-turn function calls while filtering `part.thought == True` internal thoughts from visible text; parse structured outputs across Pydantic, `dict`, and fenced JSON responses.

### Consequences
- **Positive:** Preserves tight `gemini-4-hydrogen` RPD quota; guarantees full control over Gemini 4 wire semantics, exact `usage_metadata` splits, and msgpack-safe state (`ChatMessage`/`ToolCall`/`ToolResult`); prevents silent SDK hangs or double-spent timeouts.
- **Negative:** Requires owning small SDK translation helpers (`_to_genai_contents`, `_parse_model_parts`); a genuinely stalled request waits up to 90s before failing.
- **v2 Upgrade Path:** Swap `triage_model` to a dedicated decision model or add paid/local providers behind the same `LLMGateway` Protocol.

---

## ADR-002: Single Stateful Agent, Frozen-Prefix `tool_search` & Short-Horizon Context

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
Support turns combine multiple intents against live mutable DB state, require immediate first-turn human escalation (`E05`), and must keep provider KV-cache prefixes stable without mutating earlier messages or leaking stale memory into transactional decisions.

### Considered Options
1. **Single stateful agent + Option A frozen 5-tool prefix (`tool_search` + `call_discovered_tool`) + deterministic `input_guard` & `policy_and_risk_gate` + append-only short-horizon context.**
2. **Multi-agent orchestrator or blind Plan-and-Execute** with dynamic request-level `tools=` expansion (Option B).
3. **Rolling chat summarization or cross-session semantic memory** in v1.

### Decision
Adopt **Option 1**:
- **Deterministic pre-triage guard:** `input_guard` intercepts explicit human requests on turn 1 (`0` LLM calls -> `escalation_node`) and flags injection heuristics before `triage_router`. `triage_router` routes all store/commerce questions (including unsupported policies) to `GENERAL_POLICY_QA` so grounded RAG decides coverage, reserving `OUT_OF_SCOPE` for non-store requests.
- **Option A frozen prefix:** Keep `AGENT_SYSTEM_PROMPT` and 5 canonically key-sorted core schemas (`call_discovered_tool`, `escalate_to_human`, `get_policy_section`, `search_policy`, `tool_search`) frozen at token 0. Rank deferred `store_ops_mcp` schemas deterministically in `tool_registry.py` (`tool_search_top_k=3`, synonym expansion + namespace aliases) and append discovered schemas only inside tail `tool` results.
- **Bounded self-recovery & short-horizon context:** Convert MCP argument/execution errors into structured `TOOL_EXECUTION_ERROR` payloads, fail closed at `max_unresolved_loops=2`, `max_tool_steps=8`, or `rag_max_retrieval_hops=3`, and keep `messages` strictly append-only (no rolling summarization, retroactive pruning, or cross-session semantic chat memory that could contradict live `store.db`).

### Consequences
- **Positive:** Single debuggable state graph; byte-identical token-0 prefixes for KV-cache hits; zero stale-memory contradictions; guaranteed turn-1 human handoff.
- **Negative:** Adds one meta-tool indirection hop (`call_discovered_tool`) and manual synonym/alias maintenance; threads exceeding ~16 turns are not auto-compacted in v1.
- **v2 Upgrade Path:** Split specialist sub-agents only if catalog size exceeds ~35–40 tools and evals show selection degradation.

---

## ADR-003: LangGraph with `AsyncSqliteSaver` & Physical Guest/Auth Graph Split

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
The system needs cyclic tool loops, crash-resilient persistence across multi-hour Manager HITL pauses, strict serialization safety, and hard capability separation between Guest and Authenticated sessions while preserving thread continuity across login.

### Considered Options
1. **LangGraph + `AsyncSqliteSaver` (`LANGGRAPH_STRICT_MSGPACK=true`) with direct Python nodes and two compiled graphs (`guest_graph`, `auth_graph`) sharing `checkpoints.db`.**
2. **Single shared compiled graph** relying solely on runtime `if customer_id is None:` checks.
3. **LangChain agent runtime or hand-rolled Python `while` loop.**

### Decision
Adopt **Option 1**:
- Compile `guest_graph` (`store_ops_client=None`) and `auth_graph` (`store_ops_client=store_ops_client`) separately in `worker.py` over the same `checkpoints.db`, while retaining runtime `GUEST_TOOL_ISOLATION` checks as defense-in-depth.
- Store only plain JSON/msgpack primitives in `SupportAgentState` (no SDK or LangChain message objects), persist discovered tools via append-only `_merge_active_tools`, and reset turn-scoped loop counters on each new `CHAT_TURN`.

### Consequences
- **Positive:** Structural physical unbinding of `store_ops_mcp` for Guests alongside seamless Guest-to-Logged-In checkpoint continuity; native `interrupt()` / `Command(resume=...)` durability.
- **Negative:** Slight worker startup overhead compiling two graphs; `AsyncSqliteSaver` targets single-node v1 workloads.
- **v2 Upgrade Path:** Swap `AsyncSqliteSaver` for `AsyncPostgresSaver` without rewriting graph nodes.

---

## ADR-004: Long-Lived Local MCP Servers (`fastmcp` over `stdio`) & Server-Side Isolation

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
Tool isolation requires clean schema boundaries between read-only policies and account-scoped store operations without paying repeated subprocess/ONNX cold-start costs, leaking API keys to tool subprocesses, or allowing LLM parameter tampering / indirect prompt injection from DB text.

### Considered Options
1. **Two long-lived `fastmcp` stdio servers (`policy_mcp` and `store_ops_mcp`)** with least-privilege env forwarding, 9 stripped server-injected parameters, cross-subprocess `as_of_utc`, and source-level text sanitization.
2. **In-process Python functions** or per-call subprocess spawning inheriting full `os.environ`.

### Decision
Adopt **Option 1**:
- Maintain one persistent `StdioPolicyMCPClient` and one `StdioStoreOpsMCPClient` per worker with `show_banner=False`, forwarding only DB/RAG/policy settings—never `GEMINI_API_KEY` or `AUTH_TOKEN_SECRET`.
- Strip 9 `SERVER_INJECTED_PARAMS` (`customer_id`, `as_of_utc`, `idempotency_key`, `approved_by`, `thread_id`, `actor_type`, `actor_id`, `rule_applied`, `override_amount_cents`) from LLM-facing schemas and untrusted `arguments`, flagging forged overrides (`security.idor_param_override_attempt=True`).
- Enforce `WHERE ... AND customer_id = ?` in SQL returning uniform `NOT_FOUND` (no foreign `order_id` existence leak), compute return-window/velocity checks from injected `as_of_utc`, and strip control/role/breakout tags before wrapping untrusted DB text (`orders.gift_note`) in `<untrusted_order_data>` inside `store_ops_server.py`.

### Consequences
- **Positive:** Eliminates per-call ONNX cold starts; enforces strict least privilege and 3-layer IDOR/injection defense; keeps `FakeClock` deterministic across subprocess boundaries.
- **Negative:** Keeps ~150–300 MB ONNX RAM resident while `worker.py` runs; requires explicit env/arg plumbing across stdio.
- **v2 Upgrade Path:** Switch `fastmcp` transport from `stdio` to Streamable HTTP inside Docker containers.

---

## ADR-005: Unified SQLite WAL Persistence, Raw `aiosqlite` & Deterministic Primitives

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
Development runs on a 16 GB RAM Windows laptop (~6 GB free) with two concurrent processes (`api.py` + `worker.py`) requiring zero-Docker local execution, exact financial/date boundary math, and race-free concurrent writes.

### Considered Options
1. **Raw parameterized `aiosqlite` over SQLite WAL (`store.db` + `checkpoints.db`)** with `open_connection()`, explicit `BEGIN IMMEDIATE` writes, integer cents, and an injectable `Clock` Protocol.
2. **Docker Compose (PostgreSQL + Redis)** or **SQLAlchemy ORM** with implicit `BEGIN DEFERRED` transactions and float currency.

### Decision
Adopt **Option 1**:
- Route all DB access through `open_connection()` (`isolation_level=None`, `journal_mode=WAL`, `foreign_keys=ON`, `synchronous=NORMAL`, `busy_timeout=5000`), wrapping every write in explicit `BEGIN IMMEDIATE ... COMMIT / ROLLBACK` to avoid `SQLITE_BUSY` lock-upgrade failures.
- Store all money as `INTEGER` cents (`*_cents`), model fulfillment/delivery at the line-item level (`order_items`), inject `Clock` (`SystemClock` / `FakeClock`), format timestamps with fixed-width `format_utc()` (`%Y-%m-%dT%H:%M:%S.%fZ`) for exact SQLite lexicographical ordering, and share `seed_database()` across live and eval environments.

### Consequences
- **Positive:** Zero container RAM overhead; exact lock and financial semantics; deterministic millisecond boundary evals (`E01`, `E13`); zero dual-write drift between storefront data and job queue.
- **Negative:** Single-writer SQLite ceiling and no automated schema migrations in v1.
- **v2 Upgrade Path:** Swap repository adapters to PostgreSQL (`pgvector`) + Redis/ARQ behind the same interfaces.

---

## ADR-006: Two-Process Async Worker Topology, SSE & Login Continuity

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
Multi-step agent turns must not block FastAPI request handlers, Guest threads must seamlessly resume saved requests upon login without cross-account hijacking, and worker leases must outlast slow thinking turns.

### Considered Options
1. **Separate `api.py` + `worker.py` processes** using SQLite `UPDATE ... RETURNING *` job claiming, SQLite-backed SSE (`job_events`), checkpoint `pending_intent` login resume, and `job_lease_seconds=180`.
2. **Single-process FastAPI background tasks** or WebSockets with a duplicated `pending_intent` table in `store.db`.

### Decision
Adopt **Option 1**:
- `POST /api/chat` enqueues immediately and streams `job_events` over one-way SSE (`GET /api/jobs/{job_id}/stream`) with a terminal-status tail flush; `worker.py` claims jobs atomically (`ORDER BY created_at ASC, rowid ASC`) and reclaims stale leases at `job_lease_seconds=180` (`> llm_timeout_seconds=90.0`).
- `POST /api/auth/login` enforces `_enforce_thread_ownership()` (`403` on foreign customer or Guest reuse of a bound thread), reads `pending_intent` read-only from `checkpoints.db`, auto-enqueues a `resume_pending_intent=True` turn, and clears `pending_intent=None` on consumption while appending `[Session date: YYYY-MM-DD]` only at the tail of authenticated user turns.

### Consequences
- **Positive:** True process isolation with crash recovery; zero-repeat Guest-to-Logged-In continuity without dual-source-of-truth drift or prefix-cache invalidation.
- **Negative:** Requires two local terminals, ~150–200 ms polling granularity, and a read-only `checkpoints.db` dependency in `api.py` (unified in Postgres in v2).

---

## ADR-007: Local Hybrid Policy RAG (FTS5 + `sqlite-vec`) & Calibrated `0.71` Fail-Closed Floor

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
Policy Q&A must handle exact terms (percentages, day windows) and paraphrases across 24 store policies without spending cloud embedding quota, holding SQLite write locks during inference, or fabricating answers when no policy covers a topic.

### Considered Options
1. **Heading-scoped SQLite FTS5 (BM25, 3× `section_title` boost) + `sqlite-vec` (`BAAI/bge-small-en-v1.5` via `fastembed`) + RRF** gated by an empirical `0.71` absolute cosine similarity floor.
2. **Cloud embedding API** or **RRF-only fail-closed gating** with fixed-window chunking.

### Decision
Adopt **Option 1**:
- Chunk 24 Markdown policy docs into 48 `##` heading-scoped chunks keyed by `(doc_id, section_title)` with SHA-256 skip-on-unchanged indexing; sync external-content FTS5 (`porter unicode61`) atomically and query with stopword-filtered `OR` tokens weighted `bm25(policy_chunks_fts, 3.0, 1.0)`.
- Compute asymmetric BGE embeddings via `asyncio.to_thread()` *outside* `BEGIN IMMEDIATE` write locks; load `sqlite-vec` only when `open_connection(..., load_vec=True)` is requested and immediately disable extension loading afterward.
- Fail closed (`INSUFFICIENT_POLICY_COVERAGE`) when `top_cosine_similarity < 0.71` (calibrated empirically between highest out-of-corpus `0.6721` and lowest in-domain `0.7441`).

### Consequences
- **Positive:** 100% local CPU retrieval (~150–300 MB RAM, <1 MB index), sub-20 ms SQLite writes, `Hit@4 = 1.0` / `MRR = 1.0` on evals, and verified separation against out-of-corpus queries.
- **Negative:** 2–3s worker cold-start load; the `0.71` floor is model-specific and must be recalibrated if `embedding_model` changes.

---

## ADR-008: Local OTel-Aligned Telemetry, PII Chokepoint & Per-Span Shadow Cost

- **Status:** Accepted
- **Date:** 2026-12-08 (Amended 2026-12-24)

### Context
Debugging multi-step trajectories, verifying KV-cache hygiene, benchmarking free-tier token economics, and proving financial governance require structured observability without Docker/Langfuse RAM overhead or any risk of unredacted PII hitting disk.

### Considered Options
1. **Local SQLite (`traces`, `spans`, `audit_log`) + JSONL behind a `Tracer` Protocol**, with automatic Luhn/regex PII redaction inside `LocalTracer.record_trace()` and SSOT per-span shadow cost pricing.
2. **Self-hosted Langfuse (Docker Compose)** or caller-managed PII redaction.

### Decision
Adopt **Option 1**:
- Route all telemetry writes through `LocalTracer.record_trace()`, which recursively scrubs Luhn-validated cards, secrets, SSNs, and emails (preserving carrier tracking numbers) before atomic SQLite insert and JSONL append.
- Separate rotatable debug telemetry (`traces`, `spans`) from the immutable `audit_log` ledger; derive `traces.model_primary` truthfully from the last `llm.agent` span; compute `shadow_cost_usd` **per `llm.*` span** from `Settings.model_pricing_per_1m` (including `gemini-3.8-flash` fallbacks); stamp eval telemetry with real `SystemClock()` wall time while keeping `FakeClock()` for business logic.
- Expose read-only `/api/traces`, `/api/manager/telemetry/summary` (token rollups, overall & multi-turn KV-cache hit ratios, retries/fallbacks), and `/api/manager/audit-log` strictly behind `require_manager`.

### Consequences
- **Positive:** Zero external RAM cost; structural guarantee that raw PII never reaches disk (`E02`); accurate multi-model shadow-cost benchmarking; clean separation of runtime vs. `env="eval"` traces.
- **v2 Upgrade Path:** Swap `LocalTracer` for `LangfuseTracer` or an OTLP exporter behind the same `Tracer` Protocol.

---

## ADR-009: Single Source of Truth Configuration (`Settings`) & Ports-and-Adapters DI

- **Status:** Accepted
- **Date:** 2026-12-17 (Amended 2026-12-24)

### Context
Duplicating thresholds (`0.71` RAG floor, `$50` refund cap, timeouts, pricing tables, auth TTL) across module constructors and tests creates silent configuration drift, while ad-hoc `venv`/`requirements.txt` setups drift on Windows Python 3.12 with SQLite extensions.

### Considered Options
1. **Centralized `pydantic-settings` (`Settings` + `SecretStr` + `get_settings()`) with `.from_settings()` DI + `Protocol` ports**, managed by `uv` (`src/` layout), `ruff`, and `pytest`.
2. **Hardcoded module defaults + `os.getenv()` globals** with manual `venv`/`requirements.txt`.

### Decision
Adopt **Option 1**:
- Keep every tunable policy limit, model name, timeout/retry knob, pricing rate, and auth setting exclusively in `Settings` (`src/support_agent/config.py`), resolved via `get_settings()` (never import-time globals) and injected via `.from_settings()`.
- Isolate external dependencies behind `Protocol` ports (`Clock`, `Tracer`, `LLMGateway`, `JudgeGateway`, `PolicyToolClient`, `StoreOpsToolClient`).
- Standardize tooling on Python 3.12 via `uv` (`pyproject.toml` exposing `support_agent` and `evals`, `link-mode = "copy"` for cross-drive Windows installs), `ruff` (line length 100), and `pytest` + `pytest-asyncio`.

### Consequences
- **Positive:** Zero configuration drift across API, worker, MCP subprocesses, and evals; trivial offline test doubles; masked `SecretStr` credentials.
- **Negative:** Slightly more explicit factory wiring at composition roots; strict `mypy` deferred past v1.

---

## ADR-010: Idempotency-First Transactional Writes & Truthful Post-Action Verification

- **Status:** Accepted
- **Date:** 2026-12-24

### Context
Mutating store tools (`cancel_order_items`, `issue_refund`) face retries, double-clicks, parameter tampering, and TOCTOU races (e.g., an item shipping between confirmation prompt and `"yes"` reply). Checking item status before idempotency breaks legitimate retries, while running post-action verification on expected business refusals triggers false escalations.

### Considered Options
1. **Idempotency-first `BEGIN IMMEDIATE` writes + immutable `orders.total_cents` & `PARTIAL` rollups + 3-way `commit_action` outcome split (`OK` / `EXPECTED_REFUSAL` / `EXECUTION_ERROR`) + `post_action_verifier`.**
2. **Status-first write checks** or unconditional post-action verification / trusting tool return JSON without re-reading SQLite.

### Decision
Adopt **Option 1**:
- Inside `BEGIN IMMEDIATE`, both mutating tools check `idempotency_keys` *first* using a canonical SHA-256 `request_hash` (replay -> cached `result_json` with `idempotent_replay=True`; hash mismatch -> `IDEMPOTENCY_CONFLICT`), then re-verify ownership, live status, all-or-nothing cancel atomicity, server-side `order_items.unit_price_cents` pricing, and `AUTO_POLICY` caps inside the write lock.
- Keep `orders.total_cents` immutable; derive parent `orders.status` by mapping `REFUNDED -> DELIVERED` and resolving any heterogeneous item set to `PARTIAL`.
- Split `route_after_commit` three ways: `OK` -> `post_action_verifier` (re-reads live `order_items`, `refunds`, and `idempotency_keys.status == 'COMPLETED'`; mismatch escalates `POST_ACTION_VERIFICATION_FAILED`); `EXPECTED_REFUSAL` (`BLOCKED`/`NOT_FOUND`/`IDEMPOTENCY_CONFLICT`) -> log `COMMIT_REFUSED` and reply truthfully without escalating; `EXECUTION_ERROR` -> `escalation_node`.

### Consequences
- **Positive:** Guarantees zero duplicate refunds/cancellations (`E18`), blocks fabricated success confirmations (`E20`), eliminates false escalations on TOCTOU state changes, and preserves historical order totals.
- **Negative:** Duplicates cap checks across `policy_gate.py` and `store_ops_server.py` (intentional defense-in-depth) and adds one SQLite read per verified mutation.

---

## ADR-011: Policy Gate Precedence, Strict Yes/No Confirmation & Replay-Safe HITL

- **Status:** Accepted
- **Date:** 2026-12-24

### Context
Confirm-Before-Commit and Manager HITL pauses must prevent unauthorized mutations, eliminate parameter drift or smuggled instructions on confirmation turns, avoid duplicate DB records when LangGraph `Command(resume=...)` replays `hitl_pause`, and handle combined autonomous + HITL multi-intent requests (`E17`) without deadlocking.

### Considered Options
1. **`BLOCK -> PAUSE_HITL -> REQUIRE_CONFIRM` precedence + 0-LLM strict single-token yes/no confirmation + deterministic `packet_id` replay-safe `interrupt()` + confirm-first `E17` sequencing + `409 Conflict` thread locking.**
2. **LLM-parsed `CONFIRMATION_REPLY` intent**, random UUID handoff IDs inside `hitl_pause`, or immediate `interrupt()` before collecting confirmation on multi-intent turns.

### Decision
Adopt **Option 1**:
- `policy_and_risk_gate` re-reads live `store.db` and evaluates strictly `BLOCK -> PAUSE_HITL` (`> $50`, Day 15+, 90-day velocity cap, `PARTIAL`/damaged, or `injection_suspected`) `-> REQUIRE_CONFIRM` (locks `idempotency_key` + exact DB price in `pending_confirmation`).
- While `pending_confirmation` is active, `input_guard` routes directly to 0-LLM `confirmation_handler` (suppressing human-escalation detours). `parse_strict_confirmation()` accepts exact `yes`/`no` plus an allowlist of unambiguous non-word typos (`yse`, `eys`, `yess`, `yees`; `noo`, `nno`), rejects real words (`yet`, `on`, `so`) and compounded text, and drops the draft after `confirmation_max_reprompts=1` with zero DB writes.
- `hitl_pause` writes deterministic `ho_hitl_<sha256[:12]>` rows via idempotent `create_or_get_handoff_packet()` before calling `interrupt()` so `Command(resume=...)` replays create zero duplicate packets or spans (`0` LLM calls on resume).
- Combined turns (`E17`) collect strict yes/no first, preserve `pending_hitl` across turns, and transition to `hitl_pause` even after `NO`/`DROPPED`/`COMMIT_REFUSED`. `api.py` enforces `409 Conflict` while a thread is `PAUSED_HITL` and atomically updates `handoff_packets` (`WHERE status = 'PENDING'`), validates live `PARTIAL` bounds (`0 < override_amount_cents <= unit_price_cents`), and enqueues `RESUME_HITL` in one `BEGIN IMMEDIATE` transaction.

### Consequences
- **Positive:** Zero LLM spend or prompt-injection surface on confirmations and HITL resumes; replay-safe interrupts; race-free Manager approvals and multi-intent execution.
- **Negative:** Stricter conversational UX (`"yes please"` triggers one reprompt) and paused threads stay read-only until Manager resolution.

---

## ADR-012: Stateless HMAC-SHA256 Bearer RBAC & Dedicated `/manager` Portal

- **Status:** Accepted
- **Date:** 2026-12-24

### Context
Manager approvals, redacted traces, and the immutable audit ledger require vertical access control (`401`/`403`) alongside horizontal customer ownership checks, while allowing side-by-side Customer and Store Manager local browser testing without cookies clobbering sessions or adding heavy auth dependencies in v1.

### Considered Options
1. **Stdlib HMAC-SHA256 Bearer tokens (`auth.py`) + strict endpoint enforcement + dedicated `/manager` HTML portal (`manager.html`) with tab-scoped `sessionStorage`.**
2. **Shared browser cookies / `localStorage`** with an unauthenticated traces tab in `index.html` or a third-party JWT/password-DB stack.

### Decision
Adopt **Option 1**:
- Issue compact `Clock`-aware HMAC-SHA256 Bearer tokens (`role`, `actor_id`, `exp`) signed with `Settings.auth_token_secret` (warning on startup if using the local-dev default); seed `mgr_01` in `SEEDED_MANAGERS`.
- Enforce Bearer authentication strictly across all privileged endpoints:
  - `POST /api/chat`: allows unauthenticated `role="guest"` only; requires customer Bearer token (`401` if absent, `403` on `customer_id` mismatch or manager role).
  - `GET /api/threads/{thread_id}/latest-resume`: requires authenticated customer or manager Bearer token (`401`/`403`; spoofable query params removed).
  - `GET /api/traces` and all `/api/manager/*` endpoints (`handoffs`, `decision`, `telemetry/summary`, `audit-log`): gated behind `require_manager` (`401`/`403`), deriving `audit_log.actor_id` strictly from the verified token.
- Remove the unauthenticated traces tab from customer-facing `index.html` and consolidate **Handoffs & HITL**, **Telemetry & Traces**, and **Audit Ledger** inside `/manager` using separate tab-scoped `sessionStorage` keys.

### Consequences
- **Positive:** Eliminates customer impersonation and cross-customer trace leakage by construction; zero external auth dependencies; clean side-by-side Customer and Manager browser tabs.
- **Negative:** `GET /api/jobs/{job_id}/stream` remains headerless due to browser `EventSource` limitations (scoped by unguessable `job_id` in v1); simulated login switcher must be replaced with real IdP/OAuth in production.

---

## ADR-013: Offline-First Evaluation Harness & Calibrated Binary LLM-as-a-Judge

- **Status:** Accepted
- **Date:** 2026-12-24

### Context
Free-tier RPD limits forbid running live LLMs on every `pytest` or regression check, yet mutating workflows (`E01`–`E20`) require reliable `pass^3` verification against real SQLite WAL, strict-msgpack checkpoints, and local MCP servers—plus trustworthy subjective grading calibrated against human ground truth.

### Considered Options
1. **Offline-first `pytest` (`@pytest.mark.live_llm` opt-in) + unified `python -m evals.run` CLI (`--mode offline|live`, `--trials`, `--judge --judge-limit`, `--calibrate --rubric`) with strict binary `PASS`/`FAIL` judges and checkpoint evidence extraction.**
2. **Live-LLM default `pytest`**, 1–5 Likert judge scales, or mocking SQLite/MCP alongside the LLM.

### Decision
Adopt **Option 1**:
- Skip `@pytest.mark.live_llm` by default in `tests/conftest.py` (0 live quota); mock only `LLMGateway` in offline runs while exercising real SQLite WAL, `AsyncSqliteSaver`, FastAPI, `policy_mcp` (shared FTS5 + `sqlite-vec` index), and `store_ops_mcp`.
- Run isolated per-trial DB resets tagged `env="eval"`, writing `logs/eval_report.json` and `logs/eval_traces.jsonl` by default (with opt-in `--persist-traces` to copy traces into `data/store.db`). Keep Layer 1 deterministic checks + Hard Release Gates as the default exit-code gate (`--strict-judge` opt-in).
- Restrict Layer 2 judges strictly to binary `PASS`/`FAIL` across `groundedness`, `handoff_usefulness`, and `refusal_and_tone_clarity` (`MockJudgeGateway` offline; `gemini-3.5-flash-lite` + `gemini-3.8-flash` fallback live). Extract PII-redacted `tool_observations` and `verified_mutations` from `checkpoints.db` so `groundedness` receives full factual evidence without bloating production `spans`. Calibrate judges on an 18-sample balanced dataset tracking separate **TPR**, **TNR**, and Rogan-Gladen bias adjustment.

### Consequences
- **Positive:** Fast 0-quota CI/local regression across all 20 scenarios and `critical pass^3`; real RAG `Hit@4`/`MRR`/floor metrics offline; caught and eliminated a real `groundedness` evidence-pipeline false-negative bug during live calibration (`33.3% -> 100.0%` TPR).
- **Negative:** Offline scripted runs verify orchestration/gates/MCP but require periodic `--mode live` smokes to verify live prompt-following; judge calibration set (6 per rubric) should grow as real production traces accumulate.