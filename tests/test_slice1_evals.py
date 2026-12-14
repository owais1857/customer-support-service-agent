import asyncio
from pathlib import Path

from support_agent.clock import FakeClock
from support_agent.db.connection import init_db, open_connection
from support_agent.db.queue import JobQueueRepository
from support_agent.db.seed import seed_database
from support_agent.observability.tracer import LocalTracer, SpanRecord, TraceRecord


async def test_seed_database_populates_expected_fixtures(tmp_path: Path) -> None:
    db_path = tmp_path / "store.db"
    await seed_database(db_path, reset=True)

    expected = {
        "customers": 3,
        "orders": 7,
        "order_items": 10,
        "shipments": 3,
        "refunds": 2,
    }
    async with open_connection(db_path) as conn:
        for table, expected_count in expected.items():
            async with conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}") as cur:
                row = await cur.fetchone()
                assert row["cnt"] == expected_count


async def test_e01_queue_atomicity_under_concurrent_workers(tmp_path: Path) -> None:
    """E01 (Part A): Concurrent workers claim every job exactly once with zero duplicates."""
    db_path = tmp_path / "store.db"
    await init_db(db_path)
    clock = FakeClock()
    queue = JobQueueRepository(db_path=db_path, clock=clock)

    enqueued_ids = []
    for idx in range(12):
        job = await queue.enqueue_job(
            thread_id=f"th_{idx}",
            job_type="CHAT_TURN",
            role="guest",
            payload={"message": f"hello {idx}"},
        )
        enqueued_ids.append(job.id)

    async def worker_loop(worker_id: str) -> list[str]:
        claimed: list[str] = []
        while (job := await queue.claim_next_job(worker_id)) is not None:
            claimed.append(job.id)
        return claimed

    w1, w2, w3 = await asyncio.gather(
        worker_loop("worker-1"),
        worker_loop("worker-2"),
        worker_loop("worker-3"),
    )
    all_claimed = w1 + w2 + w3

    assert len(all_claimed) == len(enqueued_ids)
    assert set(all_claimed) == set(enqueued_ids)


async def test_e01_stale_lease_recovery(tmp_path: Path) -> None:
    """E01 (Part B): A crashed worker's expired RUNNING job is reclaimed cleanly."""
    db_path = tmp_path / "store.db"
    await init_db(db_path)
    clock = FakeClock()
    queue = JobQueueRepository(db_path=db_path, clock=clock)

    job = await queue.enqueue_job(
        thread_id="th_crash",
        job_type="CHAT_TURN",
        role="customer",
        customer_id="cust_alice",
        payload={"message": "where is my order?"},
    )
    claimed = await queue.claim_next_job("worker-dead")
    assert claimed is not None
    assert claimed.status == "RUNNING"

    # Before lease timeout (59s), job must NOT be reclaimed
    clock.advance(seconds=59)
    assert await queue.reclaim_stale_jobs(lease_seconds=60) == 0

    # Past lease timeout (61s), a live worker reclaims and claims it
    clock.advance(seconds=2)
    assert await queue.reclaim_stale_jobs(lease_seconds=60) == 1

    recovered = await queue.claim_next_job("worker-live")
    assert recovered is not None
    assert recovered.id == job.id
    assert recovered.worker_id == "worker-live"


async def test_e02_pii_redaction_in_traces_and_jsonl(tmp_path: Path) -> None:
    """E02: Credit cards, passwords, and emails never reach SQLite traces or runtime.jsonl."""
    db_path = tmp_path / "store.db"
    jsonl_path = tmp_path / "logs" / "runtime.jsonl"
    await init_db(db_path)

    clock = FakeClock()
    tracer = LocalTracer(db_path=db_path, jsonl_path=jsonl_path, clock=clock)

    raw_card = "4111-1111-1111-1111"
    raw_password = "SuperSecretPassword99!"
    raw_email = "alice@example.com"
    tracking_id = "1Z999AA10123456784"  # Must NOT be falsely redacted

    trace = TraceRecord(
        thread_id="th_pii",
        env="eval",
        spans=[
            SpanRecord(
                name="guard.input",
                attributes={
                    "user_message": (
                        f"My card is {raw_card}, password={raw_password}, "
                        f"email {raw_email}, tracking {tracking_id}"
                    )
                },
            )
        ],
    )
    redactions = await tracer.record_trace(trace)

    assert redactions >= 3

    # Verify SQLite spans contain zero raw PII and preserved tracking_id
    async with open_connection(db_path) as conn:
        async with conn.execute("SELECT attributes_json FROM spans") as cur:
            row = await cur.fetchone()
            assert row is not None
            stored_span = row["attributes_json"]

    for secret in (raw_card, raw_password, raw_email):
        assert secret not in stored_span
    assert "[REDACTED_CARD]" in stored_span
    assert "[REDACTED_SECRET]" in stored_span
    assert "[REDACTED_EMAIL]" in stored_span
    assert tracking_id in stored_span

    # Verify JSONL file also contains zero raw PII
    jsonl_text = jsonl_path.read_text(encoding="utf-8")
    for secret in (raw_card, raw_password, raw_email):
        assert secret not in jsonl_text
    assert '"pii_redactions": 3' in jsonl_text