import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from support_agent.agent.graph import get_thread_pending_intent
from support_agent.auth import (
    SEEDED_MANAGERS,
    AuthSession,
    extract_bearer_token,
    issue_access_token,
    verify_access_token,
)
from support_agent.clock import Clock, SystemClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import format_utc, init_db, open_connection
from support_agent.db.queue import JobQueueRepository, UserRole

logger = logging.getLogger("support_agent.api")

WEB_INDEX_PATH = Path(__file__).parent / "web" / "index.html"
WEB_MANAGER_PATH = Path(__file__).parent / "web" / "manager.html"
TERMINAL_JOB_STATUSES = {"DONE", "PAUSED_HITL", "FAILED"}
_DEFAULT_DEV_AUTH_SECRET = (
    Settings.model_fields["auth_token_secret"].default.get_secret_value()
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None
    role: UserRole = "guest"
    customer_id: str | None = None


class ChatResponse(BaseModel):
    job_id: str
    thread_id: str
    status: str


class LoginRequest(BaseModel):
    role: str = "customer"
    customer_id: str | None = Field(default=None, max_length=128)
    manager_id: str | None = Field(default=None, max_length=128)
    thread_id: str | None = None


class LoginResponse(BaseModel):
    authenticated: bool
    role: UserRole
    actor_id: str
    display_name: str
    access_token: str
    token_type: str = "bearer"
    customer_id: str | None = None
    customer_name: str | None = None
    thread_id: str | None = None
    resumed: bool = False
    job_id: str | None = None
    pending_intent: str | None = None


class ManagerDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    manager_note: str | None = Field(default=None, max_length=2000)
    override_amount_cents: int | None = None


class ManagerDecisionResponse(BaseModel):
    handoff_packet_id: str
    thread_id: str
    status: Literal["APPROVED", "REJECTED"]
    manager_id: str
    manager_note: str | None = None
    override_amount_cents: int | None = None
    resume_job_id: str


def _safe_json_loads(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


async def _enforce_thread_ownership(
    conn: Any,
    *,
    thread_id: str,
    role: UserRole,
    customer_id: str | None,
) -> None:
    """Block cross-account or Guest reuse of a thread already bound to another customer."""
    if role == "manager":
        return

    async with conn.execute(
        """
        SELECT DISTINCT customer_id
        FROM jobs
        WHERE thread_id = ? AND customer_id IS NOT NULL
        """,
        (thread_id,),
    ) as cur:
        bound_ids = [row["customer_id"] for row in await cur.fetchall()]

    if not bound_ids:
        return
    if role == "guest" or customer_id not in bound_ids:
        raise HTTPException(
            status_code=403,
            detail="Thread is already bound to another customer account.",
        )


async def _ensure_thread_not_paused_hitl(conn: Any, *, thread_id: str) -> None:
    """Block inbound chat turns while a thread is suspended at interrupt() or resuming HITL."""
    async with conn.execute(
        """
        SELECT id
        FROM handoff_packets
        WHERE thread_id = ?
          AND packet_type = 'HITL_APPROVAL'
          AND status = 'PENDING'
        LIMIT 1
        """,
        (thread_id,),
    ) as cur:
        pending_pkt = await cur.fetchone()
    if pending_pkt is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Thread is paused awaiting Store Manager approval "
                f"(ticket {pending_pkt['id']})."
            ),
        )

    async with conn.execute(
        """
        SELECT id
        FROM jobs
        WHERE thread_id = ?
          AND job_type = 'RESUME_HITL'
          AND status IN ('QUEUED', 'RUNNING')
        LIMIT 1
        """,
        (thread_id,),
    ) as cur:
        resuming_job = await cur.fetchone()
    if resuming_job is not None:
        raise HTTPException(
            status_code=409,
            detail="Thread is currently applying a Store Manager decision. Please wait.",
        )


def create_app(
    settings: Settings | None = None,
    clock: Clock | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    active_clock = clock or SystemClock()
    queue = JobQueueRepository(
        db_path=active_settings.store_db_path,
        clock=active_clock,
        busy_timeout_ms=active_settings.sqlite_busy_timeout_ms,
    )

    def _clock_ts() -> int:
        return int(active_clock.now().timestamp())

    async def get_optional_session(
        authorization: str | None = Header(default=None),
    ) -> AuthSession | None:
        if authorization is None:
            return None
        token = extract_bearer_token(authorization)
        if not token:
            raise HTTPException(
                status_code=401,
                detail="Invalid Authorization header.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        session = verify_access_token(active_settings, token, now_ts=_clock_ts())
        if session is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired session token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return session

    async def require_authenticated(
        session: AuthSession | None = Depends(get_optional_session),
    ) -> AuthSession:
        """Require a valid Customer or Store Manager Bearer token (401 if absent)."""
        if session is None:
            raise HTTPException(
                status_code=401,
                detail="Bearer authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return session

    async def require_manager(
        session: AuthSession | None = Depends(get_optional_session),
    ) -> AuthSession:
        """Vertical RBAC gate for all /api/manager/* and /api/traces routes."""
        if session is None:
            raise HTTPException(
                status_code=401,
                detail="Manager authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if session.role != "manager" or session.actor_id not in SEEDED_MANAGERS:
            raise HTTPException(
                status_code=403,
                detail="Store Manager role required for this endpoint.",
            )
        return session

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if (
            active_settings.auth_token_secret.get_secret_value()
            == _DEFAULT_DEV_AUTH_SECRET
        ):
            logger.warning(
                "AUTH_TOKEN_SECRET is using the local-dev fallback default. "
                "Set a random 32-byte hex secret in .env."
            )
        await init_db(
            active_settings.store_db_path,
            busy_timeout_ms=active_settings.sqlite_busy_timeout_ms,
        )
        yield

    app = FastAPI(title="Customer Support Service Agent", lifespan=lifespan)

    @app.get("/")
    async def serve_ui() -> FileResponse:
        return FileResponse(WEB_INDEX_PATH)

    @app.get("/manager")
    async def serve_manager_ui() -> FileResponse:
        return FileResponse(WEB_MANAGER_PATH)

    @app.get("/api/customers")
    async def list_customers() -> list[dict[str, Any]]:
        """Return seeded customers to populate the simulated storefront login switcher."""
        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(
                "SELECT id, name, email FROM customers ORDER BY id ASC"
            ) as cur:
                rows = await cur.fetchall()
        return [dict(row) for row in rows]

    @app.get("/api/managers")
    async def list_managers() -> list[dict[str, str]]:
        """Return seeded Store Manager identities for the simulated /manager login switcher."""
        return [dict(m) for m in SEEDED_MANAGERS.values()]

    @app.post("/api/auth/login", response_model=LoginResponse)
    async def simulated_login(req: LoginRequest) -> LoginResponse:
        """Issue signed RBAC token for Customer or Manager, auto-resuming Guest pending_intent."""
        normalized_role = req.role.strip().lower()
        if normalized_role not in {"customer", "manager"}:
            raise HTTPException(
                status_code=400,
                detail="role must be 'customer' or 'manager'.",
            )

        if normalized_role == "manager":
            manager_id = (req.manager_id or req.customer_id or "").strip()
            manager = SEEDED_MANAGERS.get(manager_id)
            if manager is None:
                raise HTTPException(status_code=404, detail="Unknown manager_id")
            token = issue_access_token(
                active_settings,
                role="manager",
                actor_id=manager["id"],
                display_name=manager["name"],
                now_ts=_clock_ts(),
            )
            return LoginResponse(
                authenticated=True,
                role="manager",
                actor_id=manager["id"],
                display_name=manager["name"],
                access_token=token,
            )

        customer_id = (req.customer_id or "").strip()
        if not customer_id:
            raise HTTPException(status_code=400, detail="customer_id required for customer login")

        thread_id = req.thread_id or f"th_{uuid4().hex[:10]}"

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(
                "SELECT id, name FROM customers WHERE id = ?",
                (customer_id,),
            ) as cur:
                customer_row = await cur.fetchone()
            if customer_row is None:
                raise HTTPException(status_code=404, detail="Unknown customer_id")

            if req.thread_id:
                await _enforce_thread_ownership(
                    conn,
                    thread_id=thread_id,
                    role="customer",
                    customer_id=customer_id,
                )

        customer_name = str(customer_row["name"])
        token = issue_access_token(
            active_settings,
            role="customer",
            actor_id=customer_id,
            display_name=customer_name,
            now_ts=_clock_ts(),
        )

        pending_intent = (
            await get_thread_pending_intent(active_settings, thread_id)
            if req.thread_id
            else None
        )

        if pending_intent:
            job = await queue.enqueue_job(
                thread_id=thread_id,
                job_type="CHAT_TURN",
                role="customer",
                customer_id=customer_id,
                payload={
                    "message": pending_intent,
                    "resume_pending_intent": True,
                },
            )
            await queue.append_event(
                job.id,
                "status",
                {
                    "status": "QUEUED",
                    "message": "Signed in. Resuming your saved request...",
                },
            )
            return LoginResponse(
                authenticated=True,
                role="customer",
                actor_id=customer_id,
                display_name=customer_name,
                access_token=token,
                customer_id=customer_id,
                customer_name=customer_name,
                thread_id=thread_id,
                resumed=True,
                job_id=job.id,
                pending_intent=pending_intent,
            )

        return LoginResponse(
            authenticated=True,
            role="customer",
            actor_id=customer_id,
            display_name=customer_name,
            access_token=token,
            customer_id=customer_id,
            customer_name=customer_name,
            thread_id=thread_id,
            resumed=False,
        )

    @app.post("/api/chat", response_model=ChatResponse)
    async def submit_chat_turn(
        req: ChatRequest,
        session: AuthSession | None = Depends(get_optional_session),
    ) -> ChatResponse:
        """Enqueue a chat turn into SQLite; require Bearer auth for customer sessions."""
        thread_id = req.thread_id or f"th_{uuid4().hex[:10]}"

        if session is not None:
            if session.role == "manager":
                raise HTTPException(
                    status_code=403,
                    detail="Manager sessions must use /api/manager/* endpoints.",
                )
            effective_role: UserRole = session.role
            customer_id: str | None = (
                session.actor_id if session.role == "customer" else None
            )
            if (
                session.role == "customer"
                and req.customer_id is not None
                and req.customer_id != session.actor_id
            ):
                raise HTTPException(
                    status_code=403,
                    detail="Authenticated session does not match requested customer_id.",
                )
        else:
            if req.role == "manager":
                raise HTTPException(
                    status_code=403,
                    detail="Manager role requires authenticated /api/manager/* endpoints.",
                )
            if req.role == "customer":
                raise HTTPException(
                    status_code=401,
                    detail="Customer Bearer authentication required for customer chat turns.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            effective_role = "guest"
            customer_id = None

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            if effective_role == "customer":
                if not customer_id:
                    raise HTTPException(
                        status_code=400, detail="customer_id required for customer"
                    )
                async with conn.execute(
                    "SELECT id FROM customers WHERE id = ?",
                    (customer_id,),
                ) as cur:
                    if await cur.fetchone() is None:
                        raise HTTPException(status_code=404, detail="Unknown customer_id")

            if req.thread_id:
                await _enforce_thread_ownership(
                    conn,
                    thread_id=thread_id,
                    role=effective_role,
                    customer_id=customer_id,
                )
                await _ensure_thread_not_paused_hitl(conn, thread_id=thread_id)

        job = await queue.enqueue_job(
            thread_id=thread_id,
            job_type="CHAT_TURN",
            role=effective_role,
            customer_id=customer_id,
            payload={"message": req.message},
        )
        await queue.append_event(
            job.id,
            "status",
            {"status": "QUEUED", "message": "Queued for background worker..."},
        )
        return ChatResponse(job_id=job.id, thread_id=thread_id, status=job.status)

    @app.get("/api/threads/{thread_id}/latest-resume")
    async def get_latest_resume(
        thread_id: str,
        session: AuthSession = Depends(require_authenticated),
    ) -> dict[str, Any]:
        """Return latest RESUME_HITL job for a thread (Bearer required, 403 ownership)."""
        effective_customer_id = session.actor_id if session.role == "customer" else None

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            await _enforce_thread_ownership(
                conn,
                thread_id=thread_id,
                role=session.role,
                customer_id=effective_customer_id,
            )
            async with conn.execute(
                """
                SELECT id, status, result_json, error_text, created_at, updated_at
                FROM jobs
                WHERE thread_id = ? AND job_type = 'RESUME_HITL'
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (thread_id,),
            ) as cur:
                row = await cur.fetchone()

        if row is None:
            return {"has_resume": False, "thread_id": thread_id}

        return {
            "has_resume": True,
            "thread_id": thread_id,
            "job_id": row["id"],
            "status": row["status"],
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error_text": row["error_text"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @app.get("/api/manager/handoffs")
    async def list_manager_handoffs(
        status: str | None = Query(default=None),
        _manager: AuthSession = Depends(require_manager),
    ) -> list[dict[str, Any]]:
        """List handoff packets (HITL_APPROVAL & ESCALATION) for Store Manager review."""
        normalized_status = status.strip().upper() if status and status.strip() else None
        if normalized_status == "ALL":
            normalized_status = None

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            if normalized_status:
                sql = """
                    SELECT hp.*, c.name AS customer_name, c.email AS customer_email
                    FROM handoff_packets hp
                    LEFT JOIN customers c ON c.id = hp.customer_id
                    WHERE hp.status = ?
                    ORDER BY hp.created_at DESC
                """
                params: tuple[Any, ...] = (normalized_status,)
            else:
                sql = """
                    SELECT hp.*, c.name AS customer_name, c.email AS customer_email
                    FROM handoff_packets hp
                    LEFT JOIN customers c ON c.id = hp.customer_id
                    ORDER BY hp.created_at DESC
                """
                params = ()
            async with conn.execute(sql, params) as cur:
                rows = await cur.fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "id": r["id"],
                    "thread_id": r["thread_id"],
                    "job_id": r["job_id"],
                    "packet_type": r["packet_type"],
                    "status": r["status"],
                    "customer_id": r["customer_id"],
                    "customer_name": r["customer_name"],
                    "customer_email": r["customer_email"],
                    "summary": json.loads(r["summary_json"]),
                    "manager_note": r["manager_note"],
                    "created_at": r["created_at"],
                    "resolved_at": r["resolved_at"],
                }
            )
        return results

    @app.post(
        "/api/manager/handoffs/{handoff_id}/decision",
        response_model=ManagerDecisionResponse,
    )
    async def submit_manager_decision(
        handoff_id: str,
        req: ManagerDecisionRequest,
        manager: AuthSession = Depends(require_manager),
    ) -> ManagerDecisionResponse:
        """Atomically record Manager Approve/Reject decision and enqueue RESUME_HITL job."""
        now_str = format_utc(active_clock.now())
        resume_job_id = f"job_{uuid4().hex[:12]}"
        clean_note = req.manager_note.strip() if req.manager_note else None

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            committed = False
            try:
                async with conn.execute(
                    "SELECT * FROM handoff_packets WHERE id = ?",
                    (handoff_id,),
                ) as cur:
                    pkt = await cur.fetchone()

                if pkt is None:
                    raise HTTPException(status_code=404, detail="Handoff packet not found.")
                if pkt["packet_type"] != "HITL_APPROVAL":
                    raise HTTPException(
                        status_code=400,
                        detail="Only HITL_APPROVAL packets accept approve/reject decisions.",
                    )
                if pkt["status"] != "PENDING":
                    raise HTTPException(
                        status_code=409,
                        detail=f"Handoff packet is already resolved ({pkt['status']}).",
                    )

                summary = json.loads(pkt["summary_json"])
                proposal = summary.get("proposal") or {}
                validated_override: int | None = None

                if (
                    req.decision == "APPROVED"
                    and proposal.get("action_type") == "ISSUE_REFUND"
                ):
                    order_id = str(proposal.get("order_id") or "")
                    item_id = str(proposal.get("item_id") or "")
                    refund_type = str(proposal.get("refund_type") or "FULL").upper()

                    async with conn.execute(
                        """
                        SELECT oi.unit_price_cents, oi.status
                        FROM order_items oi
                        JOIN orders o ON o.id = oi.order_id
                        WHERE oi.id = ? AND oi.order_id = ? AND o.customer_id = ?
                        """,
                        (item_id, order_id, pkt["customer_id"]),
                    ) as item_cur:
                        item_row = await item_cur.fetchone()

                    if item_row is None:
                        raise HTTPException(
                            status_code=400,
                            detail="Referenced order item no longer exists for this customer.",
                        )
                    live_unit_price_cents = int(item_row["unit_price_cents"])

                    if refund_type == "PARTIAL":
                        if (
                            isinstance(req.override_amount_cents, bool)
                            or req.override_amount_cents is None
                            or req.override_amount_cents <= 0
                            or req.override_amount_cents > live_unit_price_cents
                        ):
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    "Approving a PARTIAL refund requires "
                                    f"0 < override_amount_cents <= {live_unit_price_cents}."
                                ),
                            )
                        validated_override = int(req.override_amount_cents)
                    elif req.override_amount_cents is not None:
                        if (
                            isinstance(req.override_amount_cents, bool)
                            or req.override_amount_cents != live_unit_price_cents
                        ):
                            raise HTTPException(
                                status_code=400,
                                detail=(
                                    "FULL refund approval cannot use a conflicting "
                                    "override_amount_cents."
                                ),
                            )
                        validated_override = None

                upd_cur = await conn.execute(
                    """
                    UPDATE handoff_packets
                    SET status = ?, manager_note = ?, resolved_at = ?
                    WHERE id = ? AND status = 'PENDING'
                    """,
                    (req.decision, clean_note, now_str, handoff_id),
                )
                if upd_cur.rowcount != 1:
                    raise HTTPException(
                        status_code=409,
                        detail="Handoff packet was already resolved concurrently.",
                    )

                resume_payload = {
                    "handoff_packet_id": handoff_id,
                    "decision": req.decision,
                    "manager_id": manager.actor_id,
                    "manager_note": clean_note,
                    "override_amount_cents": validated_override,
                }
                await conn.execute(
                    """
                    INSERT INTO jobs (
                        id, thread_id, job_type, status, customer_id, role,
                        payload_json, created_at, updated_at
                    ) VALUES (?, ?, 'RESUME_HITL', 'QUEUED', ?, 'manager', ?, ?, ?)
                    """,
                    (
                        resume_job_id,
                        pkt["thread_id"],
                        pkt["customer_id"],
                        json.dumps(resume_payload),
                        now_str,
                        now_str,
                    ),
                )
                await conn.execute(
                    """
                    INSERT INTO job_events (job_id, event_type, data_json, created_at)
                    VALUES (?, 'status', ?, ?)
                    """,
                    (
                        resume_job_id,
                        json.dumps(
                            {
                                "status": "QUEUED",
                                "message": f"Manager decision ({req.decision}) queued...",
                            }
                        ),
                        now_str,
                    ),
                )
                await conn.execute("COMMIT")
                committed = True
            finally:
                if not committed and getattr(conn, "in_transaction", True):
                    await conn.execute("ROLLBACK")

        return ManagerDecisionResponse(
            handoff_packet_id=handoff_id,
            thread_id=str(pkt["thread_id"]),
            status=req.decision,
            manager_id=manager.actor_id,
            manager_note=clean_note,
            override_amount_cents=validated_override,
            resume_job_id=resume_job_id,
        )

    @app.get("/api/manager/audit-log")
    async def list_audit_log(
        thread_id: str | None = Query(default=None),
        action: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        _manager: AuthSession = Depends(require_manager),
    ) -> list[dict[str, Any]]:
        """Read-only view of the immutable governance audit_log ledger (Manager RBAC)."""
        clauses: list[str] = []
        params: list[Any] = []
        if thread_id and thread_id.strip():
            clauses.append("thread_id = ?")
            params.append(thread_id.strip())
        if action and action.strip():
            clauses.append("action = ?")
            params.append(action.strip().upper())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT id, thread_id, actor_type, actor_id, action, rule_applied, "
            "before_state_json, after_state_json, created_at "
            f"FROM audit_log {where_sql} "
            "ORDER BY id DESC LIMIT ?"
        )
        params.append(limit)

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(sql, tuple(params)) as cur:
                rows = await cur.fetchall()

        return [
            {
                "id": int(r["id"]),
                "thread_id": r["thread_id"],
                "actor_type": r["actor_type"],
                "actor_id": r["actor_id"],
                "action": r["action"],
                "rule_applied": r["rule_applied"],
                "before_state": _safe_json_loads(r["before_state_json"]),
                "after_state": _safe_json_loads(r["after_state_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    @app.get("/api/manager/telemetry/summary")
    async def get_telemetry_summary(
        env: Literal["runtime", "eval", "all"] = Query(default="all"),
        _manager: AuthSession = Depends(require_manager),
    ) -> dict[str, Any]:
        """Aggregate token rollups, KV-cache hit ratios, shadow cost, and retries."""
        where_trace = "" if env == "all" else "WHERE env = ?"
        trace_params: tuple[Any, ...] = () if env == "all" else (env,)

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(
                f"""
                SELECT thread_id, status, model_primary,
                       input_tokens, cached_input_tokens, thinking_tokens,
                       output_tokens, shadow_cost_usd, latency_ms
                FROM traces
                {where_trace}
                ORDER BY created_at ASC, rowid ASC
                """,
                trace_params,
            ) as cur:
                trace_rows = await cur.fetchall()

            span_sql = (
                """
                SELECT s.attributes_json
                FROM spans s
                JOIN traces t ON t.trace_id = s.trace_id
                WHERE s.name LIKE 'llm.%'
                """
                if env == "all"
                else """
                SELECT s.attributes_json
                FROM spans s
                JOIN traces t ON t.trace_id = s.trace_id
                WHERE s.name LIKE 'llm.%' AND t.env = ?
                """
            )
            async with conn.execute(span_sql, trace_params) as span_cur:
                llm_span_rows = await span_cur.fetchall()

        trace_count = len(trace_rows)
        status_counts: dict[str, int] = {}
        by_model: dict[str, dict[str, Any]] = {}
        seen_threads: set[str] = set()

        total_input = 0
        total_cached = 0
        total_thinking = 0
        total_output = 0
        total_cost = 0.0
        total_latency = 0
        multi_turn_trace_count = 0
        multi_turn_input = 0
        multi_turn_cached = 0

        for r in trace_rows:
            status = str(r["status"])
            status_counts[status] = status_counts.get(status, 0) + 1

            in_tok = int(r["input_tokens"] or 0)
            cached_tok = int(r["cached_input_tokens"] or 0)
            think_tok = int(r["thinking_tokens"] or 0)
            out_tok = int(r["output_tokens"] or 0)
            cost = float(r["shadow_cost_usd"] or 0.0)
            lat = int(r["latency_ms"] or 0)

            total_input += in_tok
            total_cached += cached_tok
            total_thinking += think_tok
            total_output += out_tok
            total_cost += cost
            total_latency += lat

            tid = str(r["thread_id"])
            if tid in seen_threads:
                multi_turn_trace_count += 1
                multi_turn_input += in_tok
                multi_turn_cached += cached_tok
            else:
                seen_threads.add(tid)

            model_key = str(r["model_primary"] or "unknown")
            bucket = by_model.setdefault(
                model_key,
                {
                    "traces": 0,
                    "input_tokens": 0,
                    "cached_input_tokens": 0,
                    "thinking_tokens": 0,
                    "output_tokens": 0,
                    "shadow_cost_usd": 0.0,
                },
            )
            bucket["traces"] += 1
            bucket["input_tokens"] += in_tok
            bucket["cached_input_tokens"] += cached_tok
            bucket["thinking_tokens"] += think_tok
            bucket["output_tokens"] += out_tok
            bucket["shadow_cost_usd"] = round(bucket["shadow_cost_usd"] + cost, 6)

        total_llm_retries = 0
        fallback_calls = 0
        for sr in llm_span_rows:
            attrs = _safe_json_loads(sr["attributes_json"])
            if isinstance(attrs, dict):
                total_llm_retries += int(attrs.get("retry_count") or 0)
                if attrs.get("fallback_used"):
                    fallback_calls += 1

        return {
            "env": env,
            "trace_count": trace_count,
            "status_counts": status_counts,
            "total_input_tokens": total_input,
            "total_cached_input_tokens": total_cached,
            "total_thinking_tokens": total_thinking,
            "total_output_tokens": total_output,
            "total_tokens": total_input + total_thinking + total_output,
            "overall_cache_hit_ratio": (
                round(total_cached / total_input, 4) if total_input > 0 else 0.0
            ),
            "multi_turn_trace_count": multi_turn_trace_count,
            "multi_turn_cache_hit_ratio": (
                round(multi_turn_cached / multi_turn_input, 4)
                if multi_turn_input > 0
                else 0.0
            ),
            "total_shadow_cost_usd": round(total_cost, 6),
            "avg_latency_ms": (
                round(total_latency / trace_count, 1) if trace_count > 0 else 0.0
            ),
            "total_llm_retries": total_llm_retries,
            "fallback_calls": fallback_calls,
            "by_model": by_model,
        }

    @app.get("/api/jobs/{job_id}/stream")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        """Stream job progress and final output to the browser via Server-Sent Events."""
        job = await queue.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")

        async def event_generator() -> AsyncIterator[str]:
            last_id = 0
            while True:
                events = await queue.get_events_after(job_id, last_event_id=last_id)
                for ev in events:
                    last_id = ev.id
                    payload = json.dumps(ev.data)
                    yield f"id: {ev.id}\nevent: {ev.event_type}\ndata: {payload}\n\n"

                current = await queue.get_job(job_id)
                if current is None or current.status in TERMINAL_JOB_STATUSES:
                    tail_events = await queue.get_events_after(job_id, last_event_id=last_id)
                    for ev in tail_events:
                        last_id = ev.id
                        payload = json.dumps(ev.data)
                        yield f"id: {ev.id}\nevent: {ev.event_type}\ndata: {payload}\n\n"
                    break

                await asyncio.sleep(0.15)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.get("/api/traces")
    async def list_traces(
        env: Literal["runtime", "eval", "all"] = Query(default="all"),
        limit: int = Query(default=20, ge=1, le=200),
        _manager: AuthSession = Depends(require_manager),
    ) -> list[dict[str, Any]]:
        """Expose recent redacted traces and their spans for Manager telemetry inspection."""
        where_sql = "" if env == "all" else "WHERE env = ?"
        params: tuple[Any, ...] = (limit,) if env == "all" else (env, limit)

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(
                f"""
                SELECT trace_id, thread_id, job_id, env, status, model_primary,
                       input_tokens, cached_input_tokens, thinking_tokens,
                       output_tokens, shadow_cost_usd, latency_ms, created_at
                FROM traces
                {where_sql}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                params,
            ) as cur:
                traces = [dict(row) for row in await cur.fetchall()]

            for tr in traces:
                in_tok = int(tr["input_tokens"] or 0)
                cached_tok = int(tr["cached_input_tokens"] or 0)
                tr["cache_hit_ratio"] = (
                    round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0
                )
                async with conn.execute(
                    """
                    SELECT name, status, latency_ms, attributes_json
                    FROM spans
                    WHERE trace_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (tr["trace_id"],),
                ) as span_cur:
                    tr["spans"] = [
                        {
                            "name": s["name"],
                            "status": s["status"],
                            "latency_ms": s["latency_ms"],
                            "attributes": json.loads(s["attributes_json"]),
                        }
                        for s in await span_cur.fetchall()
                    ]
        return traces

    return app


app = create_app()