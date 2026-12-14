-- =========================================================================
-- 1. Storefront Domain Tables (Electronics & Accessories Store)
--    Money is stored as INTEGER cents to avoid floating-point rounding bugs.
-- =========================================================================

CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL,               -- PENDING, PARTIAL, SHIPPED, DELIVERED, CANCELLED
    total_cents INTEGER NOT NULL,
    gift_note TEXT,                     -- Untrusted user text (used in prompt-injection eval E19)
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id, created_at DESC);

CREATE TABLE IF NOT EXISTS order_items (
    id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(id),
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,             -- audio, accessories, peripherals, laptops
    unit_price_cents INTEGER NOT NULL,
    status TEXT NOT NULL,               -- PENDING, SHIPPED, DELIVERED, CANCELLED, REFUNDED
    delivered_at TEXT,
    refunded_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_id);

CREATE TABLE IF NOT EXISTS shipments (
    id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(id),
    item_id TEXT NOT NULL REFERENCES order_items(id),
    carrier TEXT NOT NULL,
    tracking_number TEXT NOT NULL,
    status TEXT NOT NULL,               -- LABEL_CREATED, IN_TRANSIT, DELAYED, DELIVERED
    estimated_delivery TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refunds (
    id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(id),
    item_id TEXT NOT NULL REFERENCES order_items(id),
    customer_id TEXT NOT NULL REFERENCES customers(id),
    amount_cents INTEGER NOT NULL,
    refund_type TEXT NOT NULL,          -- FULL, PARTIAL
    approved_by TEXT NOT NULL,          -- AUTO_POLICY, MANAGER
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Supports fast 90-day repeat-refund velocity checks per customer
CREATE INDEX IF NOT EXISTS idx_refunds_customer_date
    ON refunds(customer_id, created_at DESC);

-- =========================================================================
-- 2. Async Job Queue & SSE Event Stream (Replaces Redis/ARQ in v1)
-- =========================================================================

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    job_type TEXT NOT NULL,             -- CHAT_TURN, RESUME_HITL
    status TEXT NOT NULL,               -- QUEUED, RUNNING, PAUSED_HITL, DONE, FAILED
    customer_id TEXT,                   -- NULL for Guest sessions
    role TEXT NOT NULL,                 -- guest, customer, manager
    payload_json TEXT NOT NULL,
    result_json TEXT,
    error_text TEXT,
    worker_id TEXT,
    claimed_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at ASC);

CREATE TABLE IF NOT EXISTS job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    event_type TEXT NOT NULL,           -- status, token, final, error
    data_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_job_events_job ON job_events(job_id, id ASC);

-- =========================================================================
-- 3. Integrity, Audit & Human-in-the-Loop Control Tables
-- =========================================================================

CREATE TABLE IF NOT EXISTS idempotency_keys (
    key TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,          -- CANCEL_ITEM, ISSUE_REFUND
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL,               -- COMPLETED, REJECTED
    result_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    actor_type TEXT NOT NULL,           -- agent, customer, manager, system
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    rule_applied TEXT NOT NULL,
    before_state_json TEXT,
    after_state_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS handoff_packets (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    packet_type TEXT NOT NULL,          -- HITL_APPROVAL, ESCALATION
    status TEXT NOT NULL,               -- PENDING, APPROVED, REJECTED, RESOLVED
    customer_id TEXT,
    summary_json TEXT NOT NULL,
    manager_note TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

-- =========================================================================
-- 4. Lightweight Local Observability (OTel-Shaped Traces & Spans)
-- =========================================================================

CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    job_id TEXT,
    env TEXT NOT NULL DEFAULT 'runtime',
    status TEXT NOT NULL,
    model_primary TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    thinking_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    shadow_cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL REFERENCES traces(trace_id),
    parent_span_id TEXT,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    attributes_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id, created_at ASC);

-- =========================================================================
-- 5. Hybrid Policy RAG Tables (FTS5 BM25 + sqlite-vec 384-d Cosine)
--    All three tables share the exact same integer rowid (policy_chunks.id).
-- =========================================================================

CREATE TABLE IF NOT EXISTS policy_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,               -- e.g. POL-RET-02
    source_file TEXT NOT NULL,          -- e.g. POL-RET-02_open_box_restocking_fees.md
    section_title TEXT NOT NULL,        -- Exact heading for citations
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,         -- SHA-256 of normalized section text
    UNIQUE(doc_id, section_title)
);

CREATE VIRTUAL TABLE IF NOT EXISTS policy_chunks_fts USING fts5(
    section_title,
    content,
    content='policy_chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS policy_chunks_vec USING vec0(
    embedding float[384] distance_metric=cosine
);