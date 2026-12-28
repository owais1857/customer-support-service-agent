# VoltCraft Electronics — Customer Support Service Agent (v1)

A local-first, production-minded **E-Commerce Customer Support Service Agent** built with Python 3.12, FastAPI (SSE), SQLite WAL, LangGraph, FastMCP, and Google Gemini.

The architecture pairs genuine LLM reasoning inside a bounded tool loop with deterministic Python boundaries for authentication, cross-account isolation, return/refund policy enforcement, confirm-before-commit transactions, post-action verification, Manager HITL interrupts, PII-redacted observability, and calibrated evaluation.

---

## Key Capabilities (v1)

- **Two-Process Async Architecture:** Stateless FastAPI web server (`api.py`) with Server-Sent Events (SSE) paired with a background async polling worker (`worker.py`) over SQLite WAL (`data/store.db`) with atomic job claiming (`UPDATE ... RETURNING *`) and stale-lease recovery (`job_lease_seconds=180`).
- **Hybrid Policy RAG (`policy_mcp`):** 24 Markdown store policies (48 heading-scoped chunks) indexed with SQLite FTS5 (BM25 lexical search with 3x heading boost) + `sqlite-vec` (384-d `BAAI/bge-small-en-v1.5` CPU ONNX embeddings via `fastembed`), fused via Reciprocal Rank Fusion (RRF) with an empirically calibrated `0.71` cosine similarity fail-closed floor (`INSUFFICIENT_POLICY_COVERAGE`).
- **2-Model Gemini Cascade + Fallback:** Direct `google-genai` SDK integration behind an `LLMGateway` Protocol (`gemini-3.5-flash-lite` for structured triage & binary judging; `gemini-4-hydrogen` with `thought_signature` preservation for reasoning), automatic failover to `gemini-3.8-flash` on daily `429` RPD or exhausted transient `429`/`503` retries, and `HttpRetryOptions(attempts=1)` with bounded 90s timeouts.
- **Account-Scoped Store Operations & Frozen-Prefix `tool_search`:** Long-lived `store_ops_mcp` server exposing 5 read-only + 2 transactional write tools, physically unbound on Guest sessions (`guest_graph` vs. `auth_graph`), with 5 canonically sorted core schemas frozen at token 0 for KV-cache prefix stability, 9 stripped `SERVER_INJECTED_PARAMS`, `<untrusted_order_data>` sanitization, and Guest-to-Logged-In `pending_intent` continuity.
- **Deterministic Safety Gates, Transactional Writes & Replay-Safe HITL:** `policy_and_risk_gate` (`BLOCK` -> `PAUSE_HITL` -> `REQUIRE_CONFIRM`) enforcing the `<= $50` auto-refund cap, 14-day return window, and 2-per-90-day velocity cap; 0-LLM strict single-token yes/no confirmation; idempotency-first `BEGIN IMMEDIATE` writes (`cancel_order_items`, `issue_refund`) with server-side pricing; `post_action_verifier` re-reading live DB state; and replay-safe LangGraph `interrupt()` / `Command(resume=...)` Manager approvals.
- **Stateless HMAC-SHA256 Bearer RBAC & Dedicated `/manager` Portal:** Enforces Bearer authentication on customer `POST /api/chat` (`401`), `GET /api/threads/{thread_id}/latest-resume` (`401`/`403`), and `require_manager` (`401`/`403`) across `GET /api/traces` and `/api/manager/*`. Serves Customer Chat at `/` and a 3-tab Store Manager Portal at `/manager` (**Handoffs & HITL**, **Telemetry & Traces** with token rollups, KV-cache hit ratios, and per-span shadow cost, and **Audit Ledger**) using tab-scoped `sessionStorage`.
- **Unified Evaluation Harness & Calibrated Binary Judge (`src/evals/`):** `python -m evals.run` covering `E01`–`E20` in `--mode offline` (0 API calls) and quota-safe `--mode live`, supporting `--slice`, `--tag`, `--case`, `--trials` (`pass^3`), opt-in `--judge --judge-limit N` (3 binary rubrics backed by checkpoint `tool_observations`), and 18-sample `--calibrate` TPR/TNR + Rogan-Gladen verification.

---

## Architecture Overview

```text
Customer Chat (/)                           Manager & Telemetry Portal (/manager)
Guest/Customer Bearer · SSE · HITL Poll     Manager Bearer · Handoffs · Telemetry · Audit
        │                                                   │
        └─────────────────── HTTP / SSE ────────────────────┘
                                  ▼
Process 1: FastAPI API (api.py)  ◄── SQLite WAL (store.db) ──►  Process 2: Async Worker (worker.py)
  · HMAC-SHA256 Bearer RBAC                                       │
  · 403 thread ownership & 409 PAUSED_HITL lock     ┌─────────────┴─────────────┐
  · /api/traces & /api/manager/*                    ▼                           ▼
                                         LangGraph State Machine       Local FastMCP (stdio)
                                      (checkpoints.db, strict msgpack) ├─ policy_mcp (Guest & Auth)
                                      ├─ guest_graph (unbound)         └─ store_ops_mcp (Auth only)
                                      └─ auth_graph (gates + HITL)
```

Full architecture and decision documentation lives in [`docs/scope-and-requirements.md`](./docs/scope-and-requirements.md), [`docs/design.md`](./docs/design.md), [`docs/adr.md`](./docs/adr.md), and [`docs/evaluation.md`](./docs/evaluation.md).

---

## Live Walkthrough & Screenshots

### 1. Guest Isolation, Login Auto-Resume & Line-Item Tracking
Unauthenticated Guests run on a physically unbound `guest_graph` and are prompted to sign in (`POL-SUP-01`). Signing in binds the existing thread, automatically resumes the saved `pending_intent`, and reports per-item shipment statuses from live `store.db`.

![Guest isolation, login auto-resume, and line-item tracking](docs/assets/01-guest-login-continuity.png)

### 2. Cross-Account IDOR Protection
`customer_id` is stripped from LLM-facing tool schemas and injected server-side from the verified Bearer token. Queries for another customer's `order_id` hit `WHERE ... AND customer_id = ?`, returning uniform `NOT_FOUND` with zero foreign metadata leaked.

![Cross-account IDOR blocking in live chat](docs/assets/02-idor-protection.png)

### 3. Manager HITL Review Portal (`/manager`) & Live Pause/Resume
Exception refunds (above `$50`, out-of-window, damaged/partial, or past the 90-day velocity cap) pause via replay-safe LangGraph `interrupt()` and surface in the Bearer-protected `/manager` portal with policy triggers and Approve/Reject controls.

![Store Manager HITL approval queue](docs/assets/03-manager-hitl-queue.png)

While paused, the customer thread locks (`409 Conflict`) and polls `/api/threads/{thread_id}/latest-resume` until the Store Manager submits a decision—resuming the exact checkpoint (`0` LLM calls) and streaming the outcome (here, a Manager rejection with note and zero refund rows written).

![HITL pause and live resume after Manager decision](docs/assets/04-hitl-pause-and-resume.png)

### 4. Manager Telemetry: Token Rollups, KV-Cache Hygiene & Shadow Cost
Per-span `llm.*` shadow costs, token splits (`input`, `cached`, `thinking`, `output`), KV-cache hit ratios, and `0`-token deterministic guard/resume turns are surfaced in `/manager` behind `require_manager`.

![Manager Telemetry dashboard showing token rollups, KV-cache hits, and shadow cost](docs/assets/05-manager-telemetry.png)

<details>
<summary><strong>Deep Dive: Immutable Audit Ledger &amp; PII-Redacted Trace Spans</strong></summary>

#### Immutable Governance Audit Ledger (`audit_log`)
Records verified actor identity, governing policy rule, and `before` / `after` state snapshots for every mutation, block, confirmation outcome, and HITL decision.

![Immutable audit_log ledger in /manager](docs/assets/06-audit-ledger.png)

#### Redacted Trace Span Breakdown
Every trace passes through `LocalTracer.record_trace()` for Luhn/regex PII scrubbing before persisting compact OTel-aligned spans.

![PII-redacted trace spans](docs/assets/07-trace-spans.png)

</details>

---

## Quick Start

### Prerequisites
- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A Google AI Studio API key (`GEMINI_API_KEY`) for live runs (not needed for offline tests or offline evals)

### 1. Install & Configure

```powershell
uv sync
```

Copy `.env.example` to `.env` and fill in your credentials:

```dotenv
GEMINI_API_KEY=your_google_ai_studio_api_key
AUTH_TOKEN_SECRET=replace_with_random_32_byte_hex_secret
LANGGRAPH_STRICT_MSGPACK=true

# Optional overrides (all defaults live in src/support_agent/config.py)
# AGENT_MODEL=gemini-4-hydrogen
# AGENT_FALLBACK_MODEL=gemini-3.8-flash
# JUDGE_MODEL=gemini-3.5-flash-lite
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

- **Customer UI:** `http://127.0.0.1:8000/` — test Guest policy Q&A, Guest-to-Logged-In continuity (ask to cancel your USB-C charger as Guest, then switch to **Alice Chen**), line-item tracking (`ord_1001`), confirm-before-commit cancellations/auto-refunds, and high-value HITL pauses (`ord_1002` $120 headphones).
- **Manager & Telemetry Portal:** `http://127.0.0.1:8000/manager` — sign in as **Jordan Lee (`mgr_01`)** to approve/reject pending HITL requests, inspect redacted traces, token rollups, KV-cache hit ratios, and shadow costs, or audit the immutable `audit_log` ledger.

---

## Verification & Evaluation

Default `pytest` and `evals.run` invocations are **100% offline** (0 live LLM quota spent) while still exercising real SQLite WAL, strict-msgpack `AsyncSqliteSaver`, FastAPI RBAC routes, real local FTS5 + `sqlite-vec` retrieval, and stdio MCP subprocesses.

```powershell
# Lint check & full offline test suite (84 passed, 4 opt-in @pytest.mark.live_llm skipped)
uv run ruff check .
uv run pytest -v

# Unified Evaluation CLI (offline, 0 API quota)
uv run python -m evals.run                             # Full E01-E20 deterministic matrix
uv run python -m evals.run --tag critical --trials 3   # pass^3 across all 11 critical scenarios
uv run python -m evals.run --judge --judge-limit 3     # Offline Layer 2 mock judge
uv run python -m evals.run --calibrate                 # 18-sample offline calibration check

# Quota-safe opt-in live Gemini evals & calibration
uv run python -m evals.run --mode live --case E03,E10,E14 --persist-traces
uv run python -m evals.run --mode live --case E03,E14 --judge
uv run python -m evals.run --calibrate --mode live --rubric groundedness
uv run pytest -v -s -m live_llm
```

### v1 Evaluation Baseline Snapshot (2026-12-24)

| Benchmark | Mode | Result | Key Metrics |
| :--- | :--- | :--- | :--- |
| **Pytest Offline Suite** | Offline | **84 passed** (4 live skipped) | 0 live API quota; covers Slices 1–5 + RBAC + judge/calibration |
| **Full Golden Matrix (`E01`–`E20`)** | Offline | **20/20 (100.0%)** | Hard Gates 7/7; RAG `Hit@4=1.0`, `MRR=1.0`, `Floor=1.0`; mock judge 3/3 (`--judge-limit 3`) |
| **Critical Reliability (`pass^3`)** | Offline | **11/11 (33/33 trials)** | Hard Gates 7/7; p50/p95 202/299 ms |
| **Live Gemini Smoke (`E03`, `E10`, `E14`)** | Live | **3/3 (100.0%)** | 18,490 tokens, `$0.008692` shadow cost, RAG `Hit@4=1.0` |
| **Live Gemini + Judge (`E03`, `E14`)** | Live | **2/2 L1 · 3/3 L2 Judge** | `groundedness` 2/2, `handoff_usefulness` 1/1 (`$0.000678` judge cost) |
| **Live Binary Judge Calibration** | Live | **100% TPR / 100% TNR** | All 3 rubrics (`J=1.000`, `gemini-3.5-flash-lite`) after checkpoint `tool_observations` fix |

See [`docs/evaluation.md`](./docs/evaluation.md) for the live Layer 1 + Layer 2 scorecard, before/after TPR/TNR calibration captures, and Open/Axial trace error analysis.

---

## Build Roadmap & v2 Upgrade Path

- [x] **Slice 1:** Walking skeleton, SQLite WAL queue & lease recovery, deterministic fixtures, PII-redacted tracer, thin SSE UI (`E01`–`E02`).
- [x] **Slice 2:** 24 policy docs, Hybrid FTS5 + `sqlite-vec` RAG (`0.71` floor), `policy_mcp`, 2-model Gemini cascade, LangGraph checkpointer, turn-1 human escalation (`E03`–`E05`).
- [x] **Slice 3:** Authenticated read-only `store_ops_mcp`, frozen-prefix `tool_search`, physical Guest/Auth graph split, simulated login auto-resume continuity, `gemini-3.8-flash` fallback (`E06`–`E09`).
- [x] **Slice 4:** Transactional writes (`cancel_order_items`, `issue_refund`), deterministic `policy_and_risk_gate`, strict single-token yes/no confirmation, `post_action_verifier`, replay-safe `interrupt()` HITL, dedicated `/manager` portal + HMAC Bearer RBAC (`E10`–`E20`).
- [x] **Slice 5:** Full Bearer RBAC hardening, SSOT per-span shadow cost, `/manager` Telemetry & Audit Ledger UI, unified `evals.run` CLI + calibrated binary judge, Open/Axial trace audit, and v1 baseline documentation.

**v2 Upgrade Path (Behind Existing Adapter Seams):** Containerize with Docker Compose, swap SQLite WAL + `AsyncSqliteSaver` to PostgreSQL (`pgvector`, `AsyncPostgresSaver`) + Redis/ARQ, switch `fastmcp` transport from `stdio` to Streamable HTTP, plug a `LangfuseTracer` / OTLP exporter into the `Tracer` Protocol, and add GitHub Actions CI gating.