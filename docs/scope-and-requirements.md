# Project Scope & Requirements Specification: E-Commerce Customer Support Service Agent

| Field | Value |
| :--- | :--- |
| **Status** | Draft — Ready for Technical Review |
| **Version** | 1.0 |
| **Domain** | Electronics & Accessories E-Commerce Support |
| **Related Docs** | [System Design Document](./design.md) · [Architecture Decision Records](./adr.md) · [Evaluation Plan](./evaluation.md) |

---

## 1. Domain

This system provides an embedded customer support agent for an **electronics and accessories e-commerce storefront** capable of resolving routine inquiries end-to-end against live store data and official policies, while deterministically gating risky or high-value actions for human review.

---

## 2. User Roles & Access Model

The support chat is embedded directly inside the e-commerce website and operates across three roles:

| Role | Authentication State | Permitted Capabilities |
| :--- | :--- | :--- |
| **Guest Customer** | Unauthenticated | Ask general store policy and pre-purchase policy questions only. Zero access to order, account, or personal data. |
| **Authenticated Customer** | Logged into storefront account | All guest capabilities plus order tracking, unshipped order/item cancellations, and return/refund requests strictly scoped to their own account. |
| **Store Manager (Human Reviewer)** | Authenticated internal view | Review paused approval requests and escalated tickets, inspect structured handoff summaries, and approve or reject pending actions. |

- **Session-Derived Identity:** Account identity must always be supplied by the storefront's authenticated session context—never accepted or overridden from user-typed text in chat (e.g., typing another customer's email or order ID must never unlock their records).

- **Guest-to-Logged-In Continuity:** If an unauthenticated guest requests an account-specific action (e.g., "Cancel my charger"), the agent must prompt them to log in via the storefront and resume the request seamlessly without forcing them to re-explain the issue once authenticated.

---

## 3. Functional Requirements

### 3.1 General Policy & Store Q&A (Guest & Authenticated)

- Answer store policy questions (returns, warranties, shipping windows, restocking fees, damaged-item rules) strictly grounded in official store policy documents.
- Cite the governing policy rule or document section behind eligibility decisions.
- Refuse to fabricate policy terms; fail closed and clarify or escalate when policy documentation is missing or ambiguous.

### 3.2 Order Tracking ("Where Is My Order?")

- Retrieve live order status, shipment carrier updates, and delivery timelines for the authenticated customer's orders.
- Support line-item granularity for multi-item orders where items ship separately or hold different fulfillment statuses.
- Clearly surface delivery delays, partial shipments, or fulfillment exceptions.

### 3.3 Order & Item Cancellation

- Validate current fulfillment status against live order records before acting.
- Automatically cancel eligible unshipped (`PENDING` / pre-fulfillment) orders or individual unshipped line items after explicit customer confirmation.
- Block cancellation if an item has already shipped, and redirect the customer to the return workflow once delivered.

### 3.4 Returns & Refunds

- Validate return eligibility deterministically using live order data (purchase/delivery date, item category, order status, and prior refund history) paired with current store policies.
- Handle multi-intent messages cleanly (e.g., returning a damaged item from Order A while canceling an unshipped item from Order B in the same conversation).
- **Autonomous execution:** Automatically process policy-eligible full refunds up to and including **$50** after explicit customer confirmation.
- **Manager approval pause (HITL):** Pause execution and route to the Store Manager queue for:
  - Any refund exceeding **$50**.
  - Any partial refund request.
  - Damaged-item policy exceptions or out-of-window return claims.
  - Customers exceeding a repeat-refund frequency cap within a rolling time window (e.g., more than 2 auto-approved refunds in 90 days).
- Resume the workflow cleanly once the Store Manager approves or rejects the request, executing the approved action (if applicable) and notifying the customer of the final outcome without restarting the conversation.

### 3.5 Escalation & Warm Human Handoff

- **Deterministic Escalation Triggers:** Immediately transfer to a human reviewer (enforced in application rules, not solely via model discretion) when:
  1. The customer explicitly asks for a human agent (must succeed on the first request).
  2. The agent fails to resolve the issue or encounters repeated tool/policy failures after **2 unresolved loops**.
  3. Required policy or order data is missing, conflicting, or unverified (fail closed).
  4. A hard safety/policy gate rejects an attempted action or flags an exception.
- **Structured Handoff Packet:** Every escalation or approval pause must attach a structured summary for the human reviewer containing: customer ID, referenced order/item IDs, verified order facts, exact policy rule or trigger hit, actions already attempted, and the proposed next step—preventing customers from repeating themselves.

### 3.6 Minimal Web Interfaces

- **Storefront Customer Chat UI:** Minimal web interface supporting Guest mode, simulated Login/Logout into customer accounts, real-time multi-turn chat, and clear status updates when a request is awaiting manager approval.
- **Manager Review View:** Minimal web page displaying pending HITL approvals and escalated tickets with their structured handoff packets and simple **Approve / Reject (with note)** controls.

---

## 4. Guardrails, Integrity & Safety Requirements

- **Deterministic Rule Enforcement:** All financial thresholds ($50 cap), order ownership checks, status preconditions (`status == PENDING`), and refund-frequency caps must be enforced in deterministic code outside the LLM prompt.
- **Confirm-Before-Commit:** Before executing any state-mutating write action (cancellation or auto-approved refund), the agent must present the exact order ID, item name(s), and dollar amount and obtain explicit confirmation from the customer.
- **Idempotency (No Double Actions):** Every mutating operation (refund or cancellation) must be idempotent so retries, double-clicks, or network timeouts can never issue a duplicate refund or duplicate cancellation.
- **Truthful Post-Action Verification:** The agent must never claim a cancellation or refund succeeded merely because an action was requested; it must verify the authoritative system-of-record result before confirming to the customer.
- **Authoritative Live State:** Transactional facts (shipment status, refund balances, order totals) must always be read from live store records rather than trusted from older chat turns.
- **Prompt-Injection Resistance:** Untrusted text in customer messages or order metadata (such as gift notes or delivery instructions) must never override system rules, unlock unauthorized actions, or leak cross-customer data.
- **PII Redaction:** Sensitive personally identifiable information (credit card numbers, passwords, government IDs, raw contact secrets) pasted by users must be redacted before writing to logs, traces, or persistent analytics.

---

## 5. Non-Functional Requirements

- **Responsive Async Execution:** Customer live chat must remain non-blocking under concurrent users by delegating agent execution and long-running workflows to asynchronous background workers rather than blocking web requests.
- **Durable Pause & Resume:** Conversation history and paused HITL approval workflows must survive process restarts and multi-hour delays waiting for manager decisions without losing state.
- **Full Auditability:** Every state-changing action (refunds, cancellations, manager approvals/rejections) and every escalation must record an immutable audit trail capturing who triggered it, what rule authorized it, and the verified outcome.
- **Resolution-Centric Observability:** Track verifiable task resolution rate, escalation rate, policy/guardrail block count, latency, and token/cost usage per resolved ticket—measuring actual problem resolution rather than mere chat deflection.
- **Local & Zero-Cost Operation:** The entire simulated storefront, agent backend, async processing, and evaluation harness must run locally without paid production dependencies or real financial transactions.

---

## 6. Explicit Non-Goals (Out of Scope)

- **Order edits beyond cancellation:** Address modifications, item exchanges, subscription management, and promo/coupon disputes are out of scope.
- **Voice, email, SMS, or WhatsApp channels:** Interaction is limited to the minimal web UI.
- **Multilingual support & image/photo damage inspection:** Interactions are text-based in English (damaged-item claims follow text workflow and manager review rather than computer-vision photo verification).
- **Production-grade user authentication infrastructure:** Login is a clean simulated storefront session switch sufficient to enforce strict session-level authorization boundaries.

---

## 7. Key Engineering Differentiators

- **Line-Item Granularity:** Real orders often mix shipped and unshipped items; supporting per-item actions avoids breaking on the first realistic multi-item test case.
- **Warm Human Handoff Packet:** Turns escalation from a dead end ("please contact support") into an operational workflow where the manager immediately sees verified facts and proposed actions.
- **Repeat-Refund Velocity Cap:** A simple deterministic counter (e.g., max 2 auto-refunds per 90 days) that closes an obvious loophole where an attacker drains small ≤ $50 auto-refunds repeatedly.