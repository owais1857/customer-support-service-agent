import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field
from sqlite_vec import serialize_float32

from support_agent.config import Settings
from support_agent.db.connection import open_connection
from support_agent.rag.embedder import LocalEmbedder

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "be",
        "can",
        "do",
        "does",
        "for",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "policy",
        "tell",
        "the",
        "to",
        "what",
        "when",
        "where",
        "with",
        "you",
        "your",
    }
)


def build_fts_query(raw_query: str) -> str:
    """Convert natural language into a safe, high-recall FTS5 OR query."""
    tokens = [
        tok for tok in _TOKEN_RE.findall(raw_query.lower()) if tok not in _STOP_WORDS
    ]
    if not tokens:
        tokens = _TOKEN_RE.findall(raw_query.lower())
    # Deduplicate while preserving order; quote each token to prevent FTS5 syntax errors
    unique_tokens = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{tok}"' for tok in unique_tokens)


class RetrievedPolicyChunk(BaseModel):
    chunk_id: int
    doc_id: str
    section_title: str
    source_file: str
    content: str
    rrf_score: float
    cosine_similarity: float | None = None
    bm25_rank: int | None = None
    vec_rank: int | None = None


class PolicySearchResult(BaseModel):
    status: Literal["OK", "INSUFFICIENT_POLICY_COVERAGE"]
    query: str
    chunks: list[RetrievedPolicyChunk] = Field(default_factory=list)
    top_cosine_similarity: float = 0.0
    bm25_hit_count: int = 0
    vec_hit_count: int = 0
    message: str | None = None


class PolicyRetriever:
    """Hybrid FTS5 (BM25) + sqlite-vec (cosine) retriever fused via RRF."""

    def __init__(
        self,
        *,
        db_path: Path,
        embedder: LocalEmbedder,
        min_cosine_sim: float,
        default_top_k: int = 4,
        busy_timeout_ms: int = 5000,
        rrf_k: int = 60,
        candidate_pool: int = 12,
    ) -> None:
        self.db_path = db_path
        self.embedder = embedder
        self.min_cosine_sim = min_cosine_sim
        self.default_top_k = default_top_k
        self.busy_timeout_ms = busy_timeout_ms
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: LocalEmbedder,
        db_path: Path | None = None,
    ) -> Self:
        """Build a PolicyRetriever wired directly from central Settings (SSOT)."""
        return cls(
            db_path=db_path or settings.store_db_path,
            embedder=embedder,
            min_cosine_sim=settings.rag_min_cosine_sim,
            default_top_k=settings.rag_top_k,
            busy_timeout_ms=settings.sqlite_busy_timeout_ms,
        )

    async def search_policy(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> PolicySearchResult:
        """Run hybrid search and fail closed when below the relevance floor."""
        effective_top_k = top_k if top_k is not None else self.default_top_k
        cleaned = query.strip()
        if not cleaned:
            return PolicySearchResult(
                status="INSUFFICIENT_POLICY_COVERAGE",
                query=query,
                message="Empty policy query.",
            )

        query_vec = await self.embedder.embed_query(cleaned)
        fts_query = build_fts_query(cleaned)

        async with open_connection(
            self.db_path, self.busy_timeout_ms, load_vec=True
        ) as conn:
            # 1. Vector KNN search via sqlite-vec (cosine distance in [0, 2]; sim = 1 - dist)
            vec_rows = await (
                await conn.execute(
                    """
                    SELECT rowid AS chunk_id, distance
                    FROM policy_chunks_vec
                    WHERE embedding MATCH ? AND k = ?
                    ORDER BY distance ASC
                    """,
                    (serialize_float32(query_vec), self.candidate_pool),
                )
            ).fetchall()

            # 2. Lexical BM25 search via FTS5 (3x boost on section_title over body content)
            bm25_rows = []
            if fts_query:
                bm25_rows = await (
                    await conn.execute(
                        """
                        SELECT rowid AS chunk_id, bm25(policy_chunks_fts, 3.0, 1.0) AS score
                        FROM policy_chunks_fts
                        WHERE policy_chunks_fts MATCH ?
                        ORDER BY score ASC
                        LIMIT ?
                        """,
                        (fts_query, self.candidate_pool),
                    )
                ).fetchall()

            vec_ranks: dict[int, int] = {}
            cosine_sims: dict[int, float] = {}
            for rank, row in enumerate(vec_rows, start=1):
                cid = int(row["chunk_id"])
                vec_ranks[cid] = rank
                cosine_sims[cid] = round(1.0 - float(row["distance"]), 4)

            bm25_ranks: dict[int, int] = {}
            for rank, row in enumerate(bm25_rows, start=1):
                bm25_ranks[int(row["chunk_id"])] = rank

            candidate_ids = set(vec_ranks) | set(bm25_ranks)
            if not candidate_ids:
                return PolicySearchResult(
                    status="INSUFFICIENT_POLICY_COVERAGE",
                    query=cleaned,
                    message="No policy sections matched this query.",
                )

            # 3. Reciprocal Rank Fusion (RRF)
            rrf_scores: dict[int, float] = {}
            for cid in candidate_ids:
                score = 0.0
                if cid in vec_ranks:
                    score += 1.0 / (self.rrf_k + vec_ranks[cid])
                if cid in bm25_ranks:
                    score += 1.0 / (self.rrf_k + bm25_ranks[cid])
                rrf_scores[cid] = round(score, 6)

            top_cosine = max(cosine_sims.values(), default=0.0)

            # 4. Fail-closed relevance floor (absolute semantic signal, not just RRF rank)
            if top_cosine < self.min_cosine_sim:
                return PolicySearchResult(
                    status="INSUFFICIENT_POLICY_COVERAGE",
                    query=cleaned,
                    top_cosine_similarity=top_cosine,
                    bm25_hit_count=len(bm25_ranks),
                    vec_hit_count=len(vec_ranks),
                    message=(
                        "Store policies do not cover this topic with sufficient confidence. "
                        "Do not fabricate terms; clarify with the customer or escalate."
                    ),
                )

            ranked_ids = sorted(
                candidate_ids,
                key=lambda cid: (rrf_scores[cid], cosine_sims.get(cid, 0.0)),
                reverse=True,
            )[:effective_top_k]

            placeholders = ", ".join("?" for _ in ranked_ids)
            chunk_rows = await (
                await conn.execute(
                    f"""
                    SELECT id, doc_id, section_title, source_file, content
                    FROM policy_chunks
                    WHERE id IN ({placeholders})
                    """,
                    ranked_ids,
                )
            ).fetchall()
            row_by_id = {int(r["id"]): r for r in chunk_rows}

        chunks = [
            RetrievedPolicyChunk(
                chunk_id=cid,
                doc_id=row_by_id[cid]["doc_id"],
                section_title=row_by_id[cid]["section_title"],
                source_file=row_by_id[cid]["source_file"],
                content=row_by_id[cid]["content"],
                rrf_score=rrf_scores[cid],
                cosine_similarity=cosine_sims.get(cid),
                bm25_rank=bm25_ranks.get(cid),
                vec_rank=vec_ranks.get(cid),
            )
            for cid in ranked_ids
            if cid in row_by_id
        ]
        return PolicySearchResult(
            status="OK",
            query=cleaned,
            chunks=chunks,
            top_cosine_similarity=top_cosine,
            bm25_hit_count=len(bm25_ranks),
            vec_hit_count=len(vec_ranks),
        )

    async def get_policy_section(
        self,
        doc_id: str,
        section_title: str | None = None,
    ) -> list[dict[str, str]]:
        """Fetch exact policy section(s) by doc_id and optional section_title."""
        async with open_connection(self.db_path, self.busy_timeout_ms) as conn:
            if section_title:
                rows = await (
                    await conn.execute(
                        """
                        SELECT doc_id, section_title, source_file, content
                        FROM policy_chunks
                        WHERE UPPER(doc_id) = UPPER(?)
                          AND LOWER(section_title) = LOWER(?)
                        ORDER BY id ASC
                        """,
                        (doc_id.strip(), section_title.strip()),
                    )
                ).fetchall()
            else:
                rows = await (
                    await conn.execute(
                        """
                        SELECT doc_id, section_title, source_file, content
                        FROM policy_chunks
                        WHERE UPPER(doc_id) = UPPER(?)
                        ORDER BY id ASC
                        """,
                        (doc_id.strip(),),
                    )
                ).fetchall()

        return [
            {
                "doc_id": r["doc_id"],
                "section_title": r["section_title"],
                "source_file": r["source_file"],
                "content": r["content"],
            }
            for r in rows
        ]