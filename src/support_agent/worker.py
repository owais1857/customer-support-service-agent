import asyncio
import logging
from uuid import uuid4

from support_agent.agent.graph import (
    build_support_graph,
    execute_agent_turn,
    open_checkpointer,
)
from support_agent.clock import Clock, SystemClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import init_db
from support_agent.db.queue import JobQueueRepository
from support_agent.llm.gateway import GeminiGateway
from support_agent.mcp.policy_client import StdioPolicyMCPClient
from support_agent.observability.tracer import LocalTracer
from support_agent.rag.embedder import get_embedder
from support_agent.rag.indexer import index_policies

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("support_agent.worker")


async def run_worker_forever(
    settings: Settings,
    clock: Clock | None = None,
    worker_id: str | None = None,
) -> None:
    """Poll SQLite WAL queue, reclaim expired leases, and run LangGraph turns."""
    active_clock = clock or SystemClock()
    active_worker_id = worker_id or f"worker-{uuid4().hex[:6]}"
    await init_db(settings.store_db_path, settings.sqlite_busy_timeout_ms)

    # Ensure hybrid policy index is up to date (fast SHA-256 skip if unchanged)
    if settings.policies_dir.exists():
        index_stats = await index_policies(
            db_path=settings.store_db_path,
            policies_dir=settings.policies_dir,
            embedder=get_embedder(settings.embedding_model),
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
        )
        logger.info("Policy index verified: %s", index_stats)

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
    gateway = GeminiGateway.from_settings(settings)
    poll_seconds = settings.worker_poll_interval_ms / 1000.0

    async with (
        StdioPolicyMCPClient(settings) as policy_client,
        open_checkpointer(settings) as checkpointer,
    ):
        policy_schemas = await policy_client.list_tool_schemas()
        graph = build_support_graph(
            settings=settings,
            gateway=gateway,
            policy_client=policy_client,
            core_tool_schemas=policy_schemas,
            clock=active_clock,
            checkpointer=checkpointer,
        )
        logger.info(
            "Starting %s (store=%s, checkpoints=%s, tools=%s)",
            active_worker_id,
            settings.store_db_path,
            settings.checkpoints_db_path,
            [s["name"] for s in policy_schemas],
        )

        while True:
            reclaimed = await queue.reclaim_stale_jobs(settings.job_lease_seconds)
            if reclaimed:
                logger.warning("Reclaimed %d stale RUNNING job(s)", reclaimed)

            job = await queue.claim_next_job(active_worker_id)
            if job is None:
                await asyncio.sleep(poll_seconds)
                continue

            logger.info(
                "Claimed job %s (thread=%s, role=%s)",
                job.id,
                job.thread_id,
                job.role,
            )
            try:
                await execute_agent_turn(
                    job=job,
                    queue=queue,
                    tracer=tracer,
                    graph=graph,
                    settings=settings,
                    env="runtime",
                )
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