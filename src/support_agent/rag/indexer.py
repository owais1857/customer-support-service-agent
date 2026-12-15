import asyncio
from pathlib import Path

from sqlite_vec import serialize_float32

from support_agent.config import get_settings
from support_agent.db.connection import init_db, open_connection
from support_agent.rag.chunker import load_policy_chunks
from support_agent.rag.embedder import LocalEmbedder, get_embedder


async def index_policies(
    *,
    db_path: Path,
    policies_dir: Path,
    embedder: LocalEmbedder,
    busy_timeout_ms: int = 5000,
    force: bool = False,
) -> dict[str, int | bool]:
    """Index Markdown policies into SQLite policy_chunks, FTS5, and sqlite-vec."""
    await init_db(db_path, busy_timeout_ms)
    chunks = load_policy_chunks(policies_dir)
    if not chunks:
        raise FileNotFoundError(f"No Markdown policy files found in {policies_dir}")

    desired_signatures = sorted(
        (c.doc_id, c.section_title, c.content_hash) for c in chunks
    )

    # Fast-path idempotency check: skip ONNX re-embedding if corpus is unchanged
    if not force:
        async with open_connection(db_path, busy_timeout_ms, load_vec=True) as conn:
            rows = await (
                await conn.execute(
                    "SELECT doc_id, section_title, content_hash FROM policy_chunks"
                )
            ).fetchall()
            vec_count_row = await (
                await conn.execute("SELECT COUNT(*) AS cnt FROM policy_chunks_vec")
            ).fetchone()
            existing_signatures = sorted(
                (r["doc_id"], r["section_title"], r["content_hash"]) for r in rows
            )
            if (
                existing_signatures == desired_signatures
                and vec_count_row is not None
                and int(vec_count_row["cnt"]) == len(chunks)
            ):
                return {"chunks_indexed": len(chunks), "rebuilt": False}

    # Compute embeddings outside the SQLite write transaction to keep locks tiny
    embeddings = await embedder.embed_passages([c.embedding_text for c in chunks])

    async with open_connection(db_path, busy_timeout_ms, load_vec=True) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        try:
            # Clear external-content FTS5 via special command, then vec0 + base table
            await conn.execute(
                "INSERT INTO policy_chunks_fts(policy_chunks_fts) VALUES ('delete-all')"
            )
            await conn.execute("DELETE FROM policy_chunks_vec")
            await conn.execute("DELETE FROM policy_chunks")

            for chunk, vector in zip(chunks, embeddings, strict=True):
                cursor = await conn.execute(
                    """
                    INSERT INTO policy_chunks (
                        doc_id, source_file, section_title, content, content_hash
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.doc_id,
                        chunk.source_file,
                        chunk.section_title,
                        chunk.content,
                        chunk.content_hash,
                    ),
                )
                row_id = cursor.lastrowid
                await conn.execute(
                    "INSERT INTO policy_chunks_vec (rowid, embedding) VALUES (?, ?)",
                    (row_id, serialize_float32(vector)),
                )

            # Rebuild external-content FTS5 index from policy_chunks in one pass
            await conn.execute(
                "INSERT INTO policy_chunks_fts(policy_chunks_fts) VALUES ('rebuild')"
            )
            await conn.execute("COMMIT")
        except Exception:
            await conn.execute("ROLLBACK")
            raise

    return {"chunks_indexed": len(chunks), "rebuilt": True}


async def _main() -> None:
    settings = get_settings()
    embedder = get_embedder(settings.embedding_model)
    stats = await index_policies(
        db_path=settings.store_db_path,
        policies_dir=settings.policies_dir,
        embedder=embedder,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    print(f"Policy index ready: {stats}")


if __name__ == "__main__":
    asyncio.run(_main())