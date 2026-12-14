import asyncio
import logging
import time
from uuid import uuid4

from support_agent.clock import Clock, SystemClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import init_db
from support_agent.db.queue import Job, JobQueueRepository
from support_agent.observability.tracer import LocalTracer, SpanRecord, TraceRecord

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("support_agent.worker")


async def execute_stub_turn(
    job: Job,
    queue: JobQueueRepository,
    tracer: LocalTracer,
) -> dict[str, str]:
    """Slice 1 stub handler proving async job execution, SSE streaming, and tracing."""
    started = time.perf_counter()
    user_message = str(job.payload.get("message", ""))

    await queue.append_event(
        job.id,
        "status",
        {"status": "RUNNING", "message": "Worker claimed job and started processing..."},
    )
    # Brief pause so you can visually observe non-blocking SSE status updates in the UI
    await asyncio.sleep(0.35)

    identity = f"customer={job.customer_id}" if job.customer_id else "Guest (unauthenticated)"
    reply = (
        f"[Slice 1 Stub Reply] Processed asynchronously by {job.worker_id}. "
        f"Session: {identity} | Thread: {job.thread_id}. "
        f"You said: '{user_message}'"
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    trace = TraceRecord(
        thread_id=job.thread_id,
        job_id=job.id,
        env="runtime",
        status="OK",
        model_primary="stub-slice-1",
        latency_ms=elapsed_ms,
        spans=[
            SpanRecord(
                name="worker.stub_turn",
                status="OK",
                latency_ms=elapsed_ms,
                attributes={
                    "role": job.role,
                    "customer_id": job.customer_id,
                    "user_message": user_message,
                    "reply_preview": reply[:120],
                },
            )
        ],
    )
    redactions = await tracer.record_trace(trace)

    result = {
        "reply": reply,
        "trace_id": trace.trace_id,
        "pii_redactions": str(redactions),
    }
    await queue.append_event(job.id, "final", result)
    await queue.complete_job(job.id, result=result, final_status="DONE")
    return result


async def run_worker_forever(
    settings: Settings,
    clock: Clock | None = None,
    worker_id: str | None = None,
) -> None:
    """Poll SQLite WAL queue, reclaim expired leases, and process jobs continuously."""
    active_clock = clock or SystemClock()
    active_worker_id = worker_id or f"worker-{uuid4().hex[:6]}"
    await init_db(settings.store_db_path, settings.sqlite_busy_timeout_ms)

    queue = JobQueueRepository(
        db_path=settings.store_db_path,
        clock=active_clock,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    tracer = LocalTracer(
        db_path=settings.store_db_path,
        jsonl_path=settings.runtime_log_path,
        clock=active_clock,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )

    poll_seconds = settings.worker_poll_interval_ms / 1000.0
    logger.info("Starting %s polling %s", active_worker_id, settings.store_db_path)

    while True:
        reclaimed = await queue.reclaim_stale_jobs(settings.job_lease_seconds)
        if reclaimed:
            logger.warning("Reclaimed %d stale RUNNING job(s)", reclaimed)

        job = await queue.claim_next_job(active_worker_id)
        if job is None:
            await asyncio.sleep(poll_seconds)
            continue

        logger.info("Claimed job %s (thread=%s, role=%s)", job.id, job.thread_id, job.role)
        try:
            await execute_stub_turn(job, queue, tracer)
            logger.info("Completed job %s", job.id)
        except Exception as exc:
            logger.exception("Job %s failed", job.id)
            await queue.append_event(job.id, "error", {"error": str(exc)})
            await queue.fail_job(job.id, str(exc))


if __name__ == "__main__":
    try:
        asyncio.run(run_worker_forever(get_settings()))
    except KeyboardInterrupt:
        logger.info("Worker stopped cleanly.")