import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from support_agent.agent.graph import get_thread_pending_intent
from support_agent.clock import SystemClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import init_db, open_connection
from support_agent.db.queue import JobQueueRepository, UserRole

WEB_INDEX_PATH = Path(__file__).parent / "web" / "index.html"
TERMINAL_JOB_STATUSES = {"DONE", "PAUSED_HITL", "FAILED"}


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
    customer_id: str = Field(min_length=1, max_length=128)
    thread_id: str | None = None


class LoginResponse(BaseModel):
    authenticated: bool
    role: UserRole
    customer_id: str
    customer_name: str
    thread_id: str
    resumed: bool
    job_id: str | None = None
    pending_intent: str | None = None


async def _enforce_thread_ownership(
    conn: Any,
    *,
    thread_id: str,
    role: UserRole,
    customer_id: str | None,
) -> None:
    """Block cross-account or Guest reuse of a thread already bound to another customer."""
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


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    clock = SystemClock()
    queue = JobQueueRepository(
        db_path=active_settings.store_db_path,
        clock=clock,
        busy_timeout_ms=active_settings.sqlite_busy_timeout_ms,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await init_db(
            active_settings.store_db_path,
            busy_timeout_ms=active_settings.sqlite_busy_timeout_ms,
        )
        yield

    app = FastAPI(title="Customer Support Service Agent", lifespan=lifespan)

    @app.get("/")
    async def serve_ui() -> FileResponse:
        return FileResponse(WEB_INDEX_PATH)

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

    @app.post("/api/auth/login", response_model=LoginResponse)
    async def simulated_login(req: LoginRequest) -> LoginResponse:
        """Bind a verified customer_id to thread_id and auto-resume any saved pending_intent."""
        thread_id = req.thread_id or f"th_{uuid4().hex[:10]}"

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(
                "SELECT id, name FROM customers WHERE id = ?",
                (req.customer_id,),
            ) as cur:
                customer_row = await cur.fetchone()
            if customer_row is None:
                raise HTTPException(status_code=404, detail="Unknown customer_id")

            if req.thread_id:
                await _enforce_thread_ownership(
                    conn,
                    thread_id=thread_id,
                    role="customer",
                    customer_id=req.customer_id,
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
                customer_id=req.customer_id,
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
                customer_id=str(customer_row["id"]),
                customer_name=str(customer_row["name"]),
                thread_id=thread_id,
                resumed=True,
                job_id=job.id,
                pending_intent=pending_intent,
            )

        return LoginResponse(
            authenticated=True,
            role="customer",
            customer_id=str(customer_row["id"]),
            customer_name=str(customer_row["name"]),
            thread_id=thread_id,
            resumed=False,
            job_id=None,
            pending_intent=None,
        )

    @app.post("/api/chat", response_model=ChatResponse)
    async def submit_chat_turn(req: ChatRequest) -> ChatResponse:
        """Enqueue a chat turn into SQLite and return immediately without blocking HTTP."""
        thread_id = req.thread_id or f"th_{uuid4().hex[:10]}"
        customer_id: str | None = None

        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            if req.role == "customer":
                if not req.customer_id:
                    raise HTTPException(
                        status_code=400, detail="customer_id required for customer"
                    )
                async with conn.execute(
                    "SELECT id FROM customers WHERE id = ?",
                    (req.customer_id,),
                ) as cur:
                    if await cur.fetchone() is None:
                        raise HTTPException(status_code=404, detail="Unknown customer_id")
                customer_id = req.customer_id

            if req.thread_id:
                await _enforce_thread_ownership(
                    conn,
                    thread_id=thread_id,
                    role=req.role,
                    customer_id=customer_id,
                )

        job = await queue.enqueue_job(
            thread_id=thread_id,
            job_type="CHAT_TURN",
            role=req.role,
            customer_id=customer_id,
            payload={"message": req.message},
        )
        await queue.append_event(
            job.id,
            "status",
            {"status": "QUEUED", "message": "Queued for background worker..."},
        )
        return ChatResponse(job_id=job.id, thread_id=thread_id, status=job.status)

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
                    # Flush any final event written right before status transitioned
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
    async def list_traces() -> list[dict[str, Any]]:
        """Expose recent redacted traces and their spans for the local Traces UI tab."""
        async with open_connection(
            active_settings.store_db_path,
            active_settings.sqlite_busy_timeout_ms,
        ) as conn:
            async with conn.execute(
                """
                SELECT trace_id, thread_id, job_id, status, model_primary,
                       input_tokens, cached_input_tokens, thinking_tokens,
                       output_tokens, shadow_cost_usd, latency_ms, created_at
                FROM traces
                ORDER BY created_at DESC
                LIMIT 20
                """
            ) as cur:
                traces = [dict(row) for row in await cur.fetchall()]

            for tr in traces:
                async with conn.execute(
                    """
                    SELECT name, status, latency_ms, attributes_json
                    FROM spans
                    WHERE trace_id = ?
                    ORDER BY created_at ASC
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