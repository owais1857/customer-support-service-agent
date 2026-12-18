"""Pytest configuration separating offline tests (default) from opt-in live Gemini tests."""

import os

import pytest


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    markexpr = (config.option.markexpr or "").strip()
    run_live = os.getenv("RUN_LIVE_LLM", "").strip().lower() in {"1", "true", "yes"}
    explicitly_selected = "live_llm" in markexpr and "not live_llm" not in markexpr
    if run_live or explicitly_selected:
        return

    skip_live = pytest.mark.skip(
        reason="Skipped by default to preserve free-tier RPD (use -m live_llm or RUN_LIVE_LLM=1)"
    )
    for item in items:
        if "live_llm" in item.keywords:
            item.add_marker(skip_live)