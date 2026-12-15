from pathlib import Path

import pytest

from support_agent.config import Settings
from support_agent.rag.embedder import get_embedder
from support_agent.rag.indexer import index_policies
from support_agent.rag.retriever import PolicyRetriever
from support_agent.rag.seed_policies import write_policy_corpus


@pytest.mark.asyncio
async def test_hybrid_policy_rag_hit_at_4_and_fail_closed(tmp_path: Path) -> None:
    settings = Settings(
        store_db_path=tmp_path / "store.db",
        policies_dir=tmp_path / "policies",
    )

    file_count = write_policy_corpus(settings.policies_dir)
    assert file_count == 24

    embedder = get_embedder(settings.embedding_model)
    first_build = await index_policies(
        db_path=settings.store_db_path,
        policies_dir=settings.policies_dir,
        embedder=embedder,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    assert first_build["rebuilt"] is True
    assert first_build["chunks_indexed"] == 48

    second_build = await index_policies(
        db_path=settings.store_db_path,
        policies_dir=settings.policies_dir,
        embedder=embedder,
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )
    assert second_build["rebuilt"] is False

    retriever = PolicyRetriever.from_settings(settings, embedder=embedder)

    in_domain_cases = [
        ("What is the open-box restocking fee for returned headphones?", {"POL-RET-02"}),
        ("How long is the warranty on headphones and audio devices?", {"POL-WAR-01"}),
        ("What is the dollar cap for automated refunds?", {"POL-RET-04"}),
        ("Can I cancel an item after it already shipped?", {"POL-ORD-01"}),
        ("How many days do I have to return an order after delivery?", {"POL-RET-01"}),
        ("What should I do if a package arrives damaged on arrival?", {"POL-WAR-04"}),
    ]
    for query, expected_docs in in_domain_cases:
        res = await retriever.search_policy(query)
        returned_docs = {c.doc_id for c in res.chunks}
        assert (
            res.status == "OK"
        ), f"Unexpected fail-closed on: {query} (sim={res.top_cosine_similarity})"
        assert expected_docs & returned_docs, f"Expected {expected_docs}, got {returned_docs}"

    out_of_corpus_queries = [
        "Do you accept Bitcoin or Ethereum cryptocurrency at checkout?",
        "Will you reimburse European Union customs duties and VAT fees?",
        "Do you have a trade-in buyback program for old smartphones?",
    ]
    for query in out_of_corpus_queries:
        res = await retriever.search_policy(query)
        assert res.status == "INSUFFICIENT_POLICY_COVERAGE", (
            f"Expected fail-closed for '{query}', got top_sim={res.top_cosine_similarity}"
        )
        assert res.chunks == []

    sections = await retriever.get_policy_section(
        "POL-RET-02", "Standard 15% Open-Box Restocking Fee"
    )
    assert len(sections) == 1
    assert "15%" in sections[0]["content"]