# Architecture Decision Records (ADRs)

| Field | Value |
| :--- | :--- |
| **Format** | MADR-style (Context · Considered Options · Decision · Consequences) |
| **Related Docs** | [System Design Document](./design.md) · [Requirements & Scope](./scope-and-requirements.md) · [Evaluation Plan](./evaluation.md) |

## Decision Index

| ID | Title | Status |
| :--- | :--- | :--- |
| [ADR-001](#adr-001-two-model-free-tier-cascade) | Two-Model Free-Tier Cascade (`gemini-3.5-flash-lite` + `gemini-4-hydrogen`) | Accepted |
| [ADR-002](#adr-002-single-stateful-agent-with-tool_search-and-deterministic-policy-gate) | Single Stateful Agent with `tool_search` & Deterministic Policy Gate | Accepted |
| [ADR-003](#adr-003-langgraph-with-asyncsqlitesaver-for-orchestration) | LangGraph with `AsyncSqliteSaver` for Orchestration & HITL Checkpointing | Accepted |
| [ADR-004](#adr-004-local-mcp-servers-fastmcp-over-stdio) | Local MCP Servers (`fastmcp`) over `stdio` for Tool Isolation | Accepted |
| [ADR-005](#adr-005-unified-sqlite-wal-persistence-and-queue-for-v1-no-docker) | Unified SQLite WAL Persistence & Job Queue for v1 (No Docker) | Accepted |
| [ADR-006](#adr-006-two-process-async-worker-topology) | Two-Process Async Worker Topology (`api.py` + `worker.py`) | Accepted |
| [ADR-007](#adr-007-local-cpu-embeddings-with-sqlite-fts5--sqlite-vec-hybrid-rag) | Local CPU Embeddings with SQLite FTS5 + `sqlite-vec` Hybrid RAG | Accepted |
| [ADR-008](#adr-008-local-jsonl--sqlite-traces-spans-and-audit-log-behind-a-tracer-interface) | Local JSONL & SQLite Traces, Spans, and Audit Log Behind a `Tracer` Interface | Accepted |

---

## ADR-001: Two-Model Free-Tier Cascade

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
The system must run entirely on free-tier cloud LLMs without hitting rate limits during multi-turn chats and evaluation suites, while still supporting reliable multi-step function calling and configurable reasoning depth.

### Considered Options
1. **Two-Model Cascade (`gemini-3.5-flash-lite` + `gemini-4-hydrogen`)** behind a unified model gateway.
2. **Single Frontier Free Model** (`gemini-4-hydrogen` for every turn, including simple FAQs and triage).
3. **Alternative Free Tiers** (Groq or OpenRouter free models).

### Decision
Use a **two-model cascade** assigning `gemini-3.5-flash-lite` to `triage_model` (intent classification and simple policy Q&A) and `gemini-4-hydrogen` to `agent_model` (multi-intent planning, tool calling, and synthesis).

### Consequences
- **Positive:** Preserves `gemini-4-hydrogen`'s tighter free-tier rate limits for complex turns; leverages implicit durable context caching ($\ge 4,096$-token prefixes) on `gemini-4-hydrogen`; avoids Groq's tight 8K TPM ceiling and OpenRouter's 50 RPD uncredited cap.
- **Negative:** Requires maintaining two model prompts and implementing exponential backoff for free-tier `429`/`503` spikes.
- **v2 Upgrade Path:** Evaluate swapping the `triage_model` slot to a dedicated non-autoregressive decision model (such as `Gemini Decision 1`) or adding local/paid fallbacks behind the same gateway.

---

## ADR-002: Single Stateful Agent with `tool_search` and Deterministic Policy Gate

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
E-commerce support messages frequently combine multiple intents (e.g., returning a damaged item from Order A while canceling an unshipped item from Order B) and require strict safety guarantees. The architecture must maximize agentic learning value without introducing unnecessary multi-agent debugging complexity or burning free-tier RPM budgets.

### Considered Options
1. **Single Stateful Agent + Curated Registry (`tool_search`) + Deterministic Policy Gate.**
2. **Multi-Agent Orchestrator + Specialist Sub-Agents** (e.g., Policy Specialist + Order Ops Specialist).
3. **Two-Agent Plan-and-Execute** (one Planner LLM emits a step-by-step plan upfront; a second Executor agent blindly executes the steps).

### Decision
Adopt **Option 1: Single Stateful Agent with `tool_search` and a deterministic `policy_and_risk_gate`**.

### Consequences
- **Positive:** Exercises core production agentic patterns—dynamic planning, parallel tool calling, progressive tool disclosure (`tool_search`), KV-cache prefix hygiene, and HITL interrupts—with a single clean state graph and minimal LLM round-trips per turn.
- **Why Not Multi-Agent Orchestrator (Option 2):** Adds inter-agent context-sharing bugs, delegation prompt drift, and extra LLM calls per turn on a free-tier quota before tool count (~15–20 tools) or domain complexity justifies the split.
- **Why Not Plan-and-Execute with a Blind Executor (Option 3):**
  - *State is unknown before execution:* In e-commerce support, valid next steps depend on live observations (whether an item already shipped, exact delivery date, item category, and 90-day refund history). A static plan made before querying the database goes stale immediately on step 1.
  - *Fragile error recovery:* A blind executor cannot adapt safely when a tool returns a partial shipment, a missing policy clause, or an out-of-window date—risking invalid downstream mutations unless a replanner loop is added, which collapses back into a slower, higher-RPM version of a single stateful loop.
  - *Security belongs in deterministic code, not blind delegation:* While separating a planner from an executor can limit some indirect prompt-injection paths, a blind executor still performs harmful mutations if the planner is hijacked. Enforcing ownership, price caps, status checks, and HITL in `policy_and_risk_gate` provides stronger deterministic safety directly.
- **Negative:** If the store catalog later expands past ~35–40 tools across unrelated departments, a single agent prompt may lose routing accuracy.
- **v2 Upgrade Path:** Split Policy RAG and Order Operations into sub-agents only if offline evals show single-agent tool-selection degradation.

---

## ADR-003: LangGraph with `AsyncSqliteSaver` for Orchestration

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
The system requires cyclic tool-calling loops, hard step/loop budgets, crash-resilient state persistence, and multi-hour pause/resume flows waiting for Manager approval.

### Considered Options
1. **LangGraph + `AsyncSqliteSaver`** (with native `interrupt()` / resume).
2. **Custom Python `while` loop** with hand-rolled SQLite state serialization.

### Decision
Use **LangGraph** with **`AsyncSqliteSaver`** (configured with `LANGGRAPH_STRICT_MSGPACK=true`) while keeping prompts, tool schemas, state schemas, and policy gates explicitly owned in Python code.

### Consequences
- **Positive:** Industry-standard orchestration framework; durable pause/resume interrupts work out of the box without building custom serialization plumbing.
- **Negative:** Adds framework abstractions to inspect during debugging; `AsyncSqliteSaver` is intended for local/lightweight workloads rather than high-concurrency multi-node deployments.
- **v2 Upgrade Path:** Swap `AsyncSqliteSaver` for `AsyncPostgresSaver` with minimal graph code changes.

---

## ADR-004: Local MCP Servers (`fastmcp`) over `stdio`

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
The agent must enforce strict capability separation between unauthenticated Guest sessions (read-only policy access) and Authenticated sessions (account-scoped order/refund tools) while practicing industry-standard tool integration.

### Considered Options
1. **Local MCP Servers (`fastmcp`, `stdio` transport)** split into `policy_mcp` and `store_ops_mcp`.
2. **Direct in-process Python tool functions.**

### Decision
Expose store capabilities via **two local `fastmcp` servers** (`policy_mcp` and `store_ops_mcp`) over `stdio`.

### Consequences
- **Positive:** High industry signal; physically isolates read-only policy tools from authenticated mutating store operations; clean schema contract boundary.
- **Negative:** Slight subprocess startup and IPC overhead compared to native Python function calls.
- **v2 Upgrade Path:** Switch transport from `stdio` to Streamable HTTP when packaging services in Docker containers.

---

## ADR-005: Unified SQLite WAL Persistence and Queue for v1 (No Docker)

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
Development runs on a 16 GB RAM Windows machine with ~6.3 GB available physical memory. Running Docker Desktop (WSL2 VM) alongside PostgreSQL, Redis, and a 6-container self-hosted Langfuse stack would induce heavy disk paging and slow iteration.

### Considered Options
1. **Native Python + SQLite (WAL mode)** behind clean repository/queue interfaces (`store.db` + `checkpoints.db`).
2. **Docker Compose** running PostgreSQL (`pgvector`) + Redis + ARQ + Langfuse.

### Decision
Use **SQLite in WAL mode** for v1 business data, transactional idempotency keys, hybrid policy vectors, audit logs, and the async job queue.

### Consequences
- **Positive:** Zero container RAM overhead; eliminates dual-write inconsistencies between the business DB and job queue; instant local reset for deterministic evals.
- **Negative:** Single-writer concurrency ceiling on SQLite; requires `busy_timeout`, short write transactions, and polling instead of Redis pub/sub push.
- **v2 Upgrade Path:** Too complex and RAM-heavy for v1; once v1 passes evals, containerize with Docker Compose and swap storage/queue adapters to PostgreSQL (`pgvector`) + Redis + ARQ without rewriting LangGraph or MCP logic.

---

## ADR-006: Two-Process Async Worker Topology

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
Live chat must remain non-blocking while multi-step LLM and tool workflows execute, and the architecture should mirror horizontally scalable worker systems.

### Considered Options
1. **Two Python Processes (`api.py` + `worker.py`)** communicating through SQLite WAL `jobs` and `job_events` tables.
2. **Single Python Process** running FastAPI with in-process `asyncio` background tasks.

### Decision
Run **two separate processes** (`api.py` for HTTP/SSE and `worker.py` for LangGraph execution).

### Consequences
- **Positive:** True process isolation; teaches durable job claiming, stale-lease crash recovery, and stateless HTTP serving directly transferable to multi-replica deployments.
- **Negative:** Requires starting two local terminals and introduces ~100–250 ms SQLite polling latency.

---

## ADR-007: Local CPU Embeddings with SQLite FTS5 + `sqlite-vec` Hybrid RAG

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
Free-tier cloud LLMs perform better and stay within rate limits when context windows remain compact. Policy lookup must handle both exact terms (restocking percentages, day windows) and paraphrased customer questions across 20–30 Markdown files.

### Considered Options
1. **SQLite FTS5 (BM25) + `sqlite-vec` (384-d cosine) + RRF** using a lightweight local CPU/ONNX embedder (`fastembed` / `bge-small-en-v1.5`).
2. **Cloud Embedding API** with `sqlite-vec`.
3. **Wiki-Index (`index.md` + full policy file reads).**

### Decision
Implement **local hybrid search (FTS5 + `sqlite-vec` + RRF)** using a lightweight local CPU embedder.

### Consequences
- **Positive:** Uses ~150–300 MB RAM and <1 MB index storage; preserves 100% of free-tier cloud API quota for reasoning; returns compact top-4 chunks instead of whole files.
- **Negative:** Adds ~2–3 seconds of cold-start load time when `worker.py` boots.

---

## ADR-008: Local JSONL & SQLite Traces, Spans, and Audit Log Behind a `Tracer` Interface

- **Status:** Accepted
- **Date:** 2026-12-08

### Context
Debugging agent trajectories, validating KV-cache hits, tracking token efficiency, and proving financial governance require deep visibility without paying Docker RAM costs in v1.

### Considered Options
1. **Local SQLite (`traces`, `spans`, `audit_log`) + `logs/runtime.jsonl`** behind a `Tracer` Python protocol, viewable in a minimal `/traces` web tab.
2. **Self-hosted Langfuse** via Docker Compose.
3. **Langfuse Cloud Hobby** directly in v1.

### Decision
Build **local SQLite + JSONL observability** aligned to OpenTelemetry GenAI span and token naming conventions behind a swappable `Tracer` protocol.

### Consequences
- **Positive:** Zero external dependencies or Docker RAM cost; 100% private local inspection; clean separation between rotatable debug telemetry (`traces`/`spans`) and immutable governance records (`audit_log`).
- **Negative:** No pre-built cloud charts or hosted prompt-experiment UI in v1.
- **v2 Upgrade Path:** Plug a `LangfuseTracer` or OTLP exporter into the same `Tracer` interface without modifying agent nodes.