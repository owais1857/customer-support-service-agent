import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from support_agent.clock import Clock
from support_agent.db.connection import format_utc, open_connection

JobType = Literal["CHAT_TURN", "RESUME_HITL"]
JobStatus = Literal["QUEUED", "RUNNING", "PAUSED_HITL", "DONE", "FAILED"]
UserRole = Literal["guest", "customer", "manager"]


class Job(BaseModel):
    id: str
    thread_id: str
    job_type: JobType
    status: JobStatus
    customer_id: str | None = None
    role: UserRole
    payload: dict[str, Any]
    result: dict[str, Any] | None = None
    error_text: str | None = None
    worker_id: str | None = None
    claimed_at: str | None = None
    created_at: str
    updated_at: str


class JobEvent(BaseModel):
    id: int
    job_id: str
    event_type: str
    data: dict[str, Any]
    created_at: str


def _row_to_job(row: Any) -> Job:
    return Job(
        id=row["id"],
        thread_id=row["thread_id"],
        job_type=row["job_type"],
        status=row["status"],
        customer_id=row["customer_id"],
        role=row["role"],
        payload=json.loads(row["payload_json"]),
        result=json.loads(row["result_json"]) if row["result_json"] else None,
        error_text=row["error_text"],
        worker_id=row["worker_id"],
        claimed_at=row["claimed_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class JobQueueRepository:
    """SQLite-backed async job queue with atomic claiming and stale-lease recovery."""

    def __init__(
        self,
        db_path: Path,
        clock: Clock,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self.db_path = db_path
        self.clock = clock
        self.busy_timeout_ms = busy_timeout_ms

    async def enqueue_job(
        self,
        *,
        thread_id: str,
        job_type: JobType,
        role: UserRole,
        payload: dict[str, Any],
        customer_id: str | None = None,
    ) -> Job:
        job_id = f"job_{uuid4().hex[:12]}"
        now_str = format_utc(self.clock.now())
        payload_json = json.dumps(payload)

        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    INSERT INTO jobs (
                        id, thread_id, job_type, status, customer_id, role,
                        payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        thread_id,
                        job_type,
                        customer_id,
                        role,
                        payload_json,
                        now_str,
                        now_str,
                    ),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

        return Job(
            id=job_id,
            thread_id=thread_id,
            job_type=job_type,
            status="QUEUED",
            customer_id=customer_id,
            role=role,
            payload=payload,
            created_at=now_str,
            updated_at=now_str,
        )

    async def claim_next_job(self, worker_id: str) -> Job | None:
        """Atomically claim the oldest QUEUED job so concurrent workers never double-pick."""
        now_str = format_utc(self.clock.now())
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'RUNNING',
                        worker_id = ?,
                        claimed_at = ?,
                        updated_at = ?
                    WHERE id = (
                        SELECT id FROM jobs
                        WHERE status = 'QUEUED'
                        ORDER BY created_at ASC, rowid ASC
                        LIMIT 1
                    )
                    RETURNING *
                    """,
                    (worker_id, now_str, now_str),
                ) as cursor:
                    row = await cursor.fetchone()
                await conn.execute("COMMIT")
                return _row_to_job(row) if row else None
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def reclaim_stale_jobs(self, lease_seconds: int) -> int:
        """Re-queue RUNNING jobs whose worker lease expired (e.g., after a crash)."""
        now_dt = self.clock.now()
        now_str = format_utc(now_dt)
        cutoff_str = format_utc(now_dt - timedelta(seconds=lease_seconds))

        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'QUEUED',
                        worker_id = NULL,
                        claimed_at = NULL,
                        updated_at = ?
                    WHERE status = 'RUNNING'
                      AND claimed_at IS NOT NULL
                      AND claimed_at <= ?
                    """,
                    (now_str, cutoff_str),
                ) as cursor:
                    reclaimed = cursor.rowcount
                await conn.execute("COMMIT")
                return reclaimed
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def append_event(
        self,
        job_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> int:
        """Append a progress or final SSE event for a running job."""
        now_str = format_utc(self.clock.now())
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    """
                    INSERT INTO job_events (job_id, event_type, data_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (job_id, event_type, json.dumps(data), now_str),
                ) as cursor:
                    event_id = cursor.lastrowid
                await conn.execute("COMMIT")
                return int(event_id or 0)
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_events_after(self, job_id: str, last_event_id: int = 0) -> list[JobEvent]:
        """Fetch unseen SSE events for a job in strict insertion order."""
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            async with conn.execute(
                """
                SELECT id, job_id, event_type, data_json, created_at
                FROM job_events
                WHERE job_id = ? AND id > ?
                ORDER BY id ASC
                """,
                (job_id, last_event_id),
            ) as cursor:
                rows = await cursor.fetchall()

        return [
            JobEvent(
                id=row["id"],
                job_id=row["job_id"],
                event_type=row["event_type"],
                data=json.loads(row["data_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def complete_job(
        self,
        job_id: str,
        result: dict[str, Any],
        final_status: Literal["DONE", "PAUSED_HITL"] = "DONE",
    ) -> None:
        now_str = format_utc(self.clock.now())
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, result_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (final_status, json.dumps(result), now_str, job_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def fail_job(self, job_id: str, error_text: str) -> None:
        now_str = format_utc(self.clock.now())
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                await conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'FAILED', error_text = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (error_text, now_str, job_id),
                )
                await conn.execute("COMMIT")
            except Exception:
                await conn.execute("ROLLBACK")
                raise

    async def get_job(self, job_id: str) -> Job | None:
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            async with conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)) as cursor:
                row = await cursor.fetchone()
        return _row_to_job(row) if row else None
