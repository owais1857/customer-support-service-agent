import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from support_agent.clock import FakeClock
from support_agent.config import Settings, get_settings
from support_agent.db.connection import init_db, open_connection
from support_agent.llm.gateway import (
    ChatMessage,
    GeminiGateway,
    ToolCall,
    ToolResult,
    _to_genai_contents,
)
from support_agent.mcp.policy_client import StdioPolicyMCPClient
from support_agent.observability.tracer import LocalTracer, SpanRecord, TraceRecord
from support_agent.rag.embedder import get_embedder
from support_agent.rag.indexer import index_policies
from support_agent.rag.seed_policies import write_policy_corpus


def _make_text_response(text: str) -> Any:
    part = SimpleNamespace(
        thought=False,
        function_call=None,
        thought_signature=None,
        text=text,
    )
    cand = SimpleNamespace(
        finish_reason="STOP",
        content=SimpleNamespace(parts=[part]),
    )
    usage = SimpleNamespace(
        prompt_token_count=40,
        cached_content_token_count=0,
        thoughts_token_count=5,
        candidates_token_count=10,
    )
    return SimpleNamespace(candidates=[cand], usage_metadata=usage)


@pytest.mark.asyncio
async def test_policy_mcp_stdio_roundtrip(tmp_path: Path) -> None:
    """Launch real policy_server.py over stdio and verify read-only policy tools."""
    settings = Settings(
        store_db_path=tmp_path / "store.db",
        policies_dir=tmp_path / "policies",
    )
    write_policy_corpus(settings.policies_dir)
    await index_policies(
        db_path=settings.store_db_path,
        policies_dir=settings.policies_dir,
        embedder=get_embedder(settings.embedding_model),
        busy_timeout_ms=settings.sqlite_busy_timeout_ms,
    )

    async with StdioPolicyMCPClient(settings) as client:
        schemas = await client.list_tool_schemas()
        tool_names = [s["name"] for s in schemas]
        assert tool_names == ["get_policy_section", "search_policy"]

        ok_res = await client.search_policy("open-box restocking fee for headphones")
        assert ok_res["status"] == "OK"
        assert any(c["doc_id"] == "POL-RET-02" for c in ok_res["chunks"])

        miss_res = await client.search_policy("Do you accept Bitcoin payments?")
        assert miss_res["status"] == "INSUFFICIENT_POLICY_COVERAGE"
        assert miss_res["chunks"] == []

        sec_res = await client.get_policy_section("POL-WAR-01")
        assert sec_res["status"] == "OK"
        assert len(sec_res["sections"]) == 2


@pytest.mark.asyncio
async def test_gemini_gateway_backoff_signatures_and_hygiene() -> None:
    """Verify 429 retry, omitted sampling params, and thought_signature preservation."""
    captured_configs: list[Any] = []
    attempts = 0
    fake_sig = b"sig-bytes-123"

    class _FakeModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> Any:
            nonlocal attempts
            attempts += 1
            captured_configs.append((model, contents, config))
            if attempts == 1:
                raise genai_errors.APIError(
                    code=429, response_json={"error": {"message": "rate limited"}}
                )
            fc = SimpleNamespace(
                id="call_1", name="search_policy", args={"query": "warranty"}
            )
            part = SimpleNamespace(
                thought=False,
                function_call=fc,
                thought_signature=fake_sig,
                text=None,
            )
            cand = SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(parts=[part]),
            )
            usage = SimpleNamespace(
                prompt_token_count=120,
                cached_content_token_count=80,
                thoughts_token_count=25,
                candidates_token_count=15,
            )
            return SimpleNamespace(candidates=[cand], usage_metadata=usage)

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))
    gateway = GeminiGateway(
        api_key="unused",
        triage_model="gemini-3.5-flash-lite",
        agent_model="gemini-4-hydrogen",
        base_backoff_seconds=0.01,
        client=fake_client,
    )

    schema = [
        {
            "name": "search_policy",
            "description": "Search policies",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]
    res = await gateway.generate_agent_turn(
        system_prompt="Frozen policy assistant prefix.",
        messages=[ChatMessage(role="user", text="What is the headphone warranty?")],
        tool_schemas=schema,
        thinking_level="LOW",
    )

    assert attempts == 2
    assert res.retry_count == 1
    assert res.fallback_used is False
    assert res.usage.input_tokens == 120
    assert res.usage.cached_input_tokens == 80
    assert res.usage.thinking_tokens == 25
    assert res.usage.output_tokens == 15
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].thought_signature_b64 == base64.b64encode(fake_sig).decode()

    # Confirm Gemini 4 sampling parameters are omitted
    _, _, cfg = captured_configs[-1]
    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None

    # Confirm thought_signature round-trips back to bytes on follow-up history
    roundtrip = _to_genai_contents(
        [
            ChatMessage(role="user", text="What is the headphone warranty?"),
            ChatMessage(
                role="model",
                tool_calls=[
                    ToolCall(
                        call_id="call_1",
                        name="search_policy",
                        arguments={"query": "warranty"},
                        thought_signature_b64=res.tool_calls[0].thought_signature_b64,
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                tool_results=[
                    ToolResult(
                        call_id="call_1",
                        name="search_policy",
                        response={"status": "OK"},
                    )
                ],
            ),
        ]
    )
    assert roundtrip[1].parts[0].thought_signature == fake_sig


@pytest.mark.asyncio
async def test_gemini_gateway_timeout_and_504_fail_fast_by_default() -> None:
    """Verify timeout_max_retries=0 fails fast in 1 attempt with zero fallback burn."""
    called_models: list[str] = []

    class _DeadlineModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> Any:
            called_models.append(model)
            raise genai_errors.APIError(
                code=504, response_json={"error": {"message": "Deadline expired"}}
            )

    gateway = GeminiGateway(
        api_key="unused",
        triage_model="gemini-3.5-flash-lite",
        agent_model="gemini-4-hydrogen",
        agent_fallback_model="gemini-3.8-flash",
        timeout_max_retries=0,
        max_retries=3,
        base_backoff_seconds=0.01,
        client=SimpleNamespace(aio=SimpleNamespace(models=_DeadlineModels())),
    )

    with pytest.raises(genai_errors.APIError):
        await gateway.generate_agent_turn(
            system_prompt="Frozen prefix.",
            messages=[ChatMessage(role="user", text="Hello")],
            tool_schemas=[],
            thinking_level="LOW",
        )
    assert called_models == ["gemini-4-hydrogen"]

    # Opting into timeout_max_retries=1 retries a client TimeoutError cleanly
    attempts = 0

    class _SlowThenOkModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.sleep(0.2)
            return _make_text_response("Recovered after timeout.")

    retry_gateway = GeminiGateway(
        api_key="unused",
        triage_model="gemini-3.5-flash-lite",
        agent_model="gemini-4-hydrogen",
        timeout_seconds=0.05,
        timeout_max_retries=1,
        base_backoff_seconds=0.01,
        client=SimpleNamespace(aio=SimpleNamespace(models=_SlowThenOkModels())),
    )
    res = await retry_gateway.generate_agent_turn(
        system_prompt="Frozen prefix.",
        messages=[ChatMessage(role="user", text="Hello")],
        tool_schemas=[],
        thinking_level="LOW",
    )
    assert attempts == 2
    assert res.retry_count == 1
    assert res.text == "Recovered after timeout."


@pytest.mark.asyncio
async def test_gemini_gateway_daily_quota_fails_fast_and_counts_failover_retries() -> None:
    """Verify PerDay 429 skips retries and transient failover sums retries across both models."""
    called_models: list[str] = []

    class _QuotaThenFallbackModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> Any:
            called_models.append(model)
            if model == "gemini-4-hydrogen":
                raise genai_errors.APIError(
                    code=429,
                    response_json={
                        "error": {
                            "code": 429,
                            "message": "Generate content requests per day limit exceeded.",
                            "details": [
                                {
                                    "violations": [
                                        {
                                            "quotaId": (
                                                "GenerateRequestsPerDayPerProjectPerModel"
                                                "-FreeTier"
                                            )
                                        }
                                    ]
                                }
                            ],
                        }
                    },
                )
            return _make_text_response("Served by fallback model.")

    gateway = GeminiGateway(
        api_key="unused",
        triage_model="gemini-3.5-flash-lite",
        agent_model="gemini-4-hydrogen",
        agent_fallback_model="gemini-3.8-flash",
        max_retries=3,
        base_backoff_seconds=0.01,
        client=SimpleNamespace(aio=SimpleNamespace(models=_QuotaThenFallbackModels())),
    )

    res = await gateway.generate_agent_turn(
        system_prompt="Frozen prefix.",
        messages=[ChatMessage(role="user", text="Check policy")],
        tool_schemas=[],
        thinking_level="LOW",
    )
    assert called_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert res.model == "gemini-3.8-flash"
    assert res.fallback_used is True
    assert res.retry_count == 0

    # Transient 503 on primary (2 retries) + transient 429 RPM on fallback (1 retry) -> total 3
    failover_calls: list[str] = []
    fallback_attempts = 0

    class _TransientFailoverModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> Any:
            nonlocal fallback_attempts
            failover_calls.append(model)
            if model == "gemini-4-hydrogen":
                raise genai_errors.APIError(
                    code=503, response_json={"error": {"message": "overloaded"}}
                )
            fallback_attempts += 1
            if fallback_attempts == 1:
                raise genai_errors.APIError(
                    code=429, response_json={"error": {"message": "RPM limit"}}
                )
            return _make_text_response("Recovered on fallback.")

    failover_gateway = GeminiGateway(
        api_key="unused",
        triage_model="gemini-3.5-flash-lite",
        agent_model="gemini-4-hydrogen",
        agent_fallback_model="gemini-3.8-flash",
        max_retries=2,
        base_backoff_seconds=0.01,
        client=SimpleNamespace(aio=SimpleNamespace(models=_TransientFailoverModels())),
    )
    res2 = await failover_gateway.generate_agent_turn(
        system_prompt="Frozen prefix.",
        messages=[ChatMessage(role="user", text="Check policy")],
        tool_schemas=[],
        thinking_level="LOW",
    )
    assert failover_calls == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
    ]
    assert res2.model == "gemini-3.8-flash"
    assert res2.fallback_used is True
    assert res2.retry_count == 3


@pytest.mark.live_llm
@pytest.mark.asyncio
async def test_live_gemini_cascade_and_tracer_smoke(tmp_path: Path) -> None:
    """Verify real 2-model Gemini calls + token breakdown logged via LocalTracer."""
    settings = get_settings()
    if settings.gemini_api_key is None:
        pytest.skip("GEMINI_API_KEY not configured in .env")

    db_path = tmp_path / "store.db"
    jsonl_path = tmp_path / "runtime.jsonl"
    await init_db(db_path, settings.sqlite_busy_timeout_ms)

    gateway = GeminiGateway.from_settings(settings)

    triage = await gateway.classify_triage(
        system_prompt=(
            "Classify customer support messages into GENERAL_POLICY_QA, "
            "ACCOUNT_ACTION_OR_MULTI_INTENT, or OUT_OF_SCOPE."
        ),
        user_message="What is your return window for headphones?",
        is_authenticated=False,
        thinking_level="MINIMAL",
    )
    assert triage.decision.intent == "GENERAL_POLICY_QA"
    assert triage.usage.input_tokens > 0

    agent_res = await gateway.generate_agent_turn(
        system_prompt=(
            "You are VoltCraft Electronics Support. Always call search_policy "
            "before answering store policy questions."
        ),
        messages=[ChatMessage(role="user", text="What is the open-box restocking fee?")],
        tool_schemas=[
            {
                "name": "search_policy",
                "description": "Search VoltCraft store policies.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ],
        thinking_level="LOW",
    )
    assert agent_res.usage.input_tokens > 0
    assert agent_res.tool_calls, "Expected agent_model to invoke search_policy"
    assert agent_res.tool_calls[0].name == "search_policy"

    tracer = LocalTracer(
        db_path=db_path,
        jsonl_path=jsonl_path,
        clock=FakeClock(),
    )
    trace = TraceRecord(
        thread_id="th_smoke_2c",
        env="eval",
        model_primary=agent_res.model,
        input_tokens=triage.usage.input_tokens + agent_res.usage.input_tokens,
        cached_input_tokens=(
            triage.usage.cached_input_tokens + agent_res.usage.cached_input_tokens
        ),
        thinking_tokens=triage.usage.thinking_tokens + agent_res.usage.thinking_tokens,
        output_tokens=triage.usage.output_tokens + agent_res.usage.output_tokens,
        latency_ms=triage.latency_ms + agent_res.latency_ms,
        spans=[
            SpanRecord(
                name="llm.triage",
                latency_ms=triage.latency_ms,
                attributes={"model": triage.model, "intent": triage.decision.intent},
            ),
            SpanRecord(
                name="llm.agent",
                latency_ms=agent_res.latency_ms,
                attributes={
                    "model": agent_res.model,
                    "fallback_used": agent_res.fallback_used,
                    "tool_calls": [tc.name for tc in agent_res.tool_calls],
                    "has_thought_signature": bool(
                        agent_res.tool_calls[0].thought_signature_b64
                    ),
                },
            ),
        ],
    )
    await tracer.record_trace(trace)

    async with open_connection(db_path) as conn:
        row = await (
            await conn.execute(
                "SELECT model_primary, input_tokens, thinking_tokens, output_tokens "
                "FROM traces WHERE trace_id = ?",
                (trace.trace_id,),
            )
        ).fetchone()
    assert row is not None
    allowed_models = {settings.agent_model, settings.agent_fallback_model}
    assert row["model_primary"] in allowed_models
    assert row["model_primary"] == agent_res.model
    assert row["input_tokens"] > 0
    print(
        f"\n[LIVE 2C] triage={triage.model} ({triage.usage.model_dump()}) | "
        f"agent={agent_res.model} (fallback={agent_res.fallback_used}, "
        f"{agent_res.usage.model_dump()}) | "
        f"tool_call={agent_res.tool_calls[0].name} "
        f"sig={bool(agent_res.tool_calls[0].thought_signature_b64)}"
    )