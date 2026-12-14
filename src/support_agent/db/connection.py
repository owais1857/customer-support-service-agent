from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def format_utc(dt: datetime) -> str:
    """Format a datetime as a fixed-width UTC ISO-8601 string for safe SQLite sorting."""
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@asynccontextmanager
async def open_connection(
    db_path: Path,
    busy_timeout_ms: int = 5000,
) -> AsyncIterator[aiosqlite.Connection]:
    """Open an aiosqlite connection with WAL mode, foreign keys, and explicit transactions."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None disables implicit Python transactions so we control BEGIN IMMEDIATE
    conn = await aiosqlite.connect(db_path, isolation_level=None)
    conn.row_factory = aiosqlite.Row
    try:
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA synchronous = NORMAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)};")
        yield conn
    finally:
        await conn.close()


async def init_db(db_path: Path, busy_timeout_ms: int = 5000) -> None:
    """Initialize all SQLite tables and indexes idempotently."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    async with open_connection(db_path, busy_timeout_ms=busy_timeout_ms) as conn:
        await conn.executescript(schema_sql)
