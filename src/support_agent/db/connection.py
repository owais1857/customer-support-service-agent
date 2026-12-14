from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import sqlite_vec

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def format_utc(dt: datetime) -> str:
    """Format a datetime as fixed-width UTC ISO-8601 for safe SQLite string sorting."""
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@asynccontextmanager
async def open_connection(
    db_path: Path,
    busy_timeout_ms: int = 5000,
    *,
    load_vec: bool = False,
) -> AsyncIterator[aiosqlite.Connection]:
    """Open an async SQLite connection with WAL, FKs, and optional sqlite-vec."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(db_path, isolation_level=None)
    try:
        conn.row_factory = aiosqlite.Row
        await conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)};")
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        if load_vec:
            # aiosqlite methods are async, so load via loadable_path() instead of sqlite_vec.load()
            await conn.enable_load_extension(True)
            await conn.load_extension(sqlite_vec.loadable_path())
            await conn.enable_load_extension(False)
        yield conn
    finally:
        await conn.close()


async def init_db(db_path: Path, busy_timeout_ms: int = 5000) -> None:
    """Create all storefront, queue, telemetry, and hybrid RAG tables idempotently."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    async with open_connection(db_path, busy_timeout_ms, load_vec=True) as conn:
        await conn.executescript(schema_sql)