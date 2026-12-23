"""Slice 5A tests: Bearer auth hardening, SSOT per-span shadow cost, telemetry & audit APIs."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from support_agent.api import create_app
from support_agent.clock import FakeClock
from support_agent.config import Settings
from support_agent.db.connection import open_connection
from support_agent.db.seed import seed_database
from support_agent.observability.tracer import (
    LocalTracer,
    SpanRecord,
    TraceRecord,
    estimate_trace_shadow_cost,
)


async def _bootstrap(tmp_path: Path) -> tuple[Settings, FakeClock, LocalTracer]:
    settings = Settings(
        store_db_path=tmp_path / "store.db",
        checkpoints_db_path=tmp_path / "checkpoints.db",
        runtime_log_path=tmp_path / "runtime.jsonl",
        policies_dir=tmp_path / "policies",
    )
    await seed_database(settings.store_db_path, reset=True)
    clock = FakeClock()
    tracer = LocalTracer.from_settings(settings, clock=clock)
    return settings, clock, tracer


def _login(
    client: TestClient, *, role: str, actor_id: str
) -> tuple[dict[str, str], dict[str, Any]]:
    payload = (
        {"role": "manager", "manager_id": actor_id}
        if role == "manager"
        else {"role": "customer", "customer_id": actor_id}
    )
    resp = client.post("/api/auth/login", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data


@pytest.mark.asyncio
async def test_bearer_auth_hardening_across_chat_resume_traces_and_audit(
    tmp_path: Path,
) -> None:
    """Enforce strict Bearer auth on customer /api/chat, latest-resume, traces, and audit."""
    settings, clock, _ = await _bootstrap(tmp_path)
    app = create_app(settings, clock=clock)
    client = TestClient(app)

    alice_headers, _ = _login(client, role="customer", actor_id="cust_alice")
    bob_headers, _ = _login(client, role="customer", actor_id="cust_bob")
    mgr_headers, _ = _login(client, role="manager", actor_id="mgr_01")

    # 1. Guest chat stays open without a token; customer chat without token -> 401
    guest_ok = client.post(
        "/api/chat",
        json={"message": "What is your return policy?", "role": "guest"},
    )
    assert guest_ok.status_code == 200

    unauth_customer = client.post(
        "/api/chat",
        json={
            "message": "Check my orders",
            "role": "customer",
            "customer_id": "cust_alice",
        },
    )
    assert unauth_customer.status_code == 401

    # Malformed or forged Bearer tokens -> 401
    assert (
        client.post(
            "/api/chat",
            json={"message": "Hi", "role": "customer", "customer_id": "cust_alice"},
            headers={"Authorization": "Bearer forged.token"},
        ).status_code
        == 401
    )

    # Customer token attempting to spoof another customer_id -> 403
    assert (
        client.post(
            "/api/chat",
            json={"message": "Hi", "role": "customer", "customer_id": "cust_bob"},
            headers=alice_headers,
        ).status_code
        == 403
    )

    # Authenticated Alice binds a thread
    alice_chat = client.post(
        "/api/chat",
        json={
            "message": "Where is ord_1001?",
            "thread_id": "th_5a_auth",
            "role": "customer",
            "customer_id": "cust_alice",
        },
        headers=alice_headers,
    )
    assert alice_chat.status_code == 200

    # 2. latest-resume strictly requires Bearer token (spoofed query params ignored -> 401)
    assert client.get("/api/threads/th_5a_auth/latest-resume").status_code == 401
    assert (
        client.get(
            "/api/threads/th_5a_auth/latest-resume?role=customer&customer_id=cust_alice"
        ).status_code
        == 401
    )
    assert (
        client.get("/api/threads/th_5a_auth/latest-resume", headers=bob_headers).status_code
        == 403
    )
    assert (
        client.get("/api/threads/th_5a_auth/latest-resume", headers=alice_headers).status_code
        == 200
    )
    assert (
        client.get("/api/threads/th_5a_auth/latest-resume", headers=mgr_headers).status_code
        == 200
    )

    # 3. Traces, Telemetry Summary, and Audit Log strictly enforce Manager RBAC (401 / 403 / 200)
    for path in (
        "/api/traces",
        "/api/manager/telemetry/summary",
        "/api/manager/audit-log",
    ):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=alice_headers).status_code == 403
        assert client.get(path, headers=mgr_headers).status_code == 200

    # 4. Token expiry via injected FakeClock -> 401
    clock.advance(seconds=settings.auth_token_ttl_seconds + 5)
    assert client.get("/api/traces", headers=mgr_headers).status_code == 401


@pytest.mark.asyncio
async def test_per_span_shadow_cost_includes_fallback_and_respects_settings_ssot(
    tmp_path: Path,
) -> None:
    """Shadow cost prices triage, primary, and fallback spans individually via Settings SSOT."""
    settings, clock, tracer = await _bootstrap(tmp_path)

    mixed_trace = TraceRecord(
        thread_id="th_cost_1",
        env="runtime",
        model_primary="gemini-3.8-flash",
        input_tokens=3000,
        cached_input_tokens=1000,
        thinking_tokens=600,
        output_tokens=400,
        latency_ms=420,
        spans=[
            SpanRecord(
                name="llm.triage",
                latency_ms=50,
                attributes={
                    "gen_ai.request.model": "gemini-3.5-flash-lite",
                    "tokens": {
                        "input_tokens": 1000,
                        "cached_input_tokens": 0,
                        "thinking_tokens": 100,
                        "output_tokens": 50,
                    },
                },
            ),
            SpanRecord(
                name="llm.agent",
                latency_ms=200,
                attributes={
                    "gen_ai.request.model": "gemini-4-hydrogen",
                    "tokens": {
                        "input_tokens": 1000,
                        "cached_input_tokens": 500,
                        "thinking_tokens": 300,
                        "output_tokens": 150,
                    },
                },
            ),
            SpanRecord(
                name="llm.agent",
                latency_ms=170,
                attributes={
                    "gen_ai.request.model": "gemini-3.8-flash",
                    "fallback_used": True,
                    "retry_count": 2,
                    "tokens": {
                        "input_tokens": 1000,
                        "cached_input_tokens": 500,
                        "thinking_tokens": 200,
                        "output_tokens": 200,
                    },
                },
            ),
        ],
    )
    # Expected per-span USD:
    # flash-lite: (1000*0.10 + 100*0.40 + 50*0.40) / 1e6 = 0.000160
    # hydrogen:   (500*0.30 + 500*0.03 + 300*2.50 + 150*2.50) / 1e6 = 0.001290
    # 3.8-flash:  (500*0.15 + 500*0.015 + 200*0.60 + 200*0.60) / 1e6 = 0.0003225
    # Total = 0.0017725 -> round-half-to-even(6) = 0.001772
    await tracer.record_trace(mixed_trace)

    async with open_connection(settings.store_db_path) as conn:
        row = await (
            await conn.execute(
                "SELECT shadow_cost_usd FROM traces WHERE trace_id = ?",
                (mixed_trace.trace_id,),
            )
        ).fetchone()
    assert row is not None
    assert float(row["shadow_cost_usd"]) == pytest.approx(0.001772, abs=1e-6)

    # Custom pricing override in Settings propagates via LocalTracer.from_settings()
    custom_settings = settings.model_copy(
        update={
            "model_pricing_per_1m": {
                "gemini-3.8-flash": {
                    "input": 1.0,
                    "cached_input": 0.1,
                    "thinking": 2.0,
                    "output": 2.0,
                }
            }
        }
    )
    fallback_only = TraceRecord(
        thread_id="th_cost_custom",
        model_primary="gemini-3.8-flash",
        input_tokens=1_000_000,
        cached_input_tokens=0,
        thinking_tokens=0,
        output_tokens=0,
    )
    assert estimate_trace_shadow_cost(
        fallback_only, pricing_per_1m=custom_settings.model_pricing_per_1m
    ) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.asyncio
async def test_telemetry_summary_rollups_audit_ledger_and_ui_split(
    tmp_path: Path,
) -> None:
    """Verify telemetry rollups (cache ratio, retries, env filter), audit-log, and UI split."""
    settings, clock, tracer = await _bootstrap(tmp_path)
    app = create_app(settings, clock=clock)
    client = TestClient(app)
    mgr_headers, _ = _login(client, role="manager", actor_id="mgr_01")

    # Turn 1 (runtime, thread A): cold cache (0 / 1000)
    await tracer.record_trace(
        TraceRecord(
            thread_id="th_a",
            env="runtime",
            status="OK",
            model_primary="gemini-4-hydrogen",
            input_tokens=1000,
            cached_input_tokens=0,
            thinking_tokens=100,
            output_tokens=100,
            latency_ms=300,
            spans=[
                SpanRecord(
                    name="llm.agent",
                    latency_ms=280,
                    attributes={
                        "gen_ai.request.model": "gemini-4-hydrogen",
                        "retry_count": 1,
                        "fallback_used": False,
                        "tokens": {
                            "input_tokens": 1000,
                            "cached_input_tokens": 0,
                            "thinking_tokens": 100,
                            "output_tokens": 100,
                        },
                    },
                )
            ],
        )
    )
    clock.advance(seconds=5)

    # Turn 2 (runtime, thread A): warm cache (1500 / 2000 = 0.75) + fallback used
    await tracer.record_trace(
        TraceRecord(
            thread_id="th_a",
            env="runtime",
            status="PAUSED_HITL",
            model_primary="gemini-3.8-flash",
            input_tokens=2000,
            cached_input_tokens=1500,
            thinking_tokens=200,
            output_tokens=150,
            latency_ms=500,
            spans=[
                SpanRecord(
                    name="llm.agent",
                    latency_ms=480,
                    attributes={
                        "gen_ai.request.model": "gemini-3.8-flash",
                        "retry_count": 2,
                        "fallback_used": True,
                        "tokens": {
                            "input_tokens": 2000,
                            "cached_input_tokens": 1500,
                            "thinking_tokens": 200,
                            "output_tokens": 150,
                        },
                    },
                )
            ],
        )
    )
    clock.advance(seconds=5)

    # Eval trace (env="eval"): must be excluded when querying ?env=runtime
    await tracer.record_trace(
        TraceRecord(
            thread_id="th_eval",
            env="eval",
            status="OK",
            model_primary="gemini-3.5-flash-lite",
            input_tokens=500,
            cached_input_tokens=0,
            thinking_tokens=0,
            output_tokens=50,
            latency_ms=100,
        )
    )

    # Seed two audit_log entries
    async with open_connection(settings.store_db_path) as conn:
        await conn.execute("BEGIN IMMEDIATE")
        await conn.execute(
            """
            INSERT INTO audit_log (
                thread_id, actor_type, actor_id, action, rule_applied,
                before_state_json, after_state_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "th_a",
                "manager",
                "mgr_01",
                "ISSUE_REFUND",
                "HITL_MANAGER_APPROVAL",
                json.dumps({"item_status": "DELIVERED"}),
                json.dumps({"item_status": "REFUNDED", "amount_cents": 12000}),
                "2026-12-10T10:00:10Z",
            ),
        )
        await conn.execute(
            """
            INSERT INTO audit_log (
                thread_id, actor_type, actor_id, action, rule_applied,
                before_state_json, after_state_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "th_b",
                "system",
                "policy_and_risk_gate",
                "BLOCK_CANCEL_ITEM",
                "ALREADY_SHIPPED",
                None,
                json.dumps({"order_id": "ord_1001"}),
                "2026-12-10T10:00:20Z",
            ),
        )
        await conn.execute("COMMIT")

    # Verify runtime-only summary rollups
    rt_summary = client.get(
        "/api/manager/telemetry/summary?env=runtime", headers=mgr_headers
    ).json()
    assert rt_summary["trace_count"] == 2
    assert rt_summary["total_input_tokens"] == 3000
    assert rt_summary["total_cached_input_tokens"] == 1500
    assert rt_summary["overall_cache_hit_ratio"] == pytest.approx(0.5, abs=1e-4)
    assert rt_summary["multi_turn_trace_count"] == 1
    assert rt_summary["multi_turn_cache_hit_ratio"] == pytest.approx(0.75, abs=1e-4)
    assert rt_summary["total_llm_retries"] == 3
    assert rt_summary["fallback_calls"] == 1
    assert rt_summary["total_shadow_cost_usd"] > 0.0
    assert rt_summary["avg_latency_ms"] == 400.0
    assert set(rt_summary["by_model"].keys()) == {
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    }

    # Verify /api/traces filtering and cache_hit_ratio field
    rt_traces = client.get("/api/traces?env=runtime", headers=mgr_headers).json()
    assert len(rt_traces) == 2
    assert rt_traces[0]["thread_id"] == "th_a"
    assert rt_traces[0]["cache_hit_ratio"] == pytest.approx(0.75, abs=1e-4)
    assert all(t["env"] == "runtime" for t in rt_traces)

    # Verify /api/manager/audit-log + filters
    all_audit = client.get("/api/manager/audit-log", headers=mgr_headers).json()
    assert len(all_audit) == 2
    assert all_audit[0]["action"] == "BLOCK_CANCEL_ITEM"
    filtered_audit = client.get(
        "/api/manager/audit-log?thread_id=th_a&action=issue_refund",
        headers=mgr_headers,
    ).json()
    assert len(filtered_audit) == 1
    assert filtered_audit[0]["after_state"]["amount_cents"] == 12000

    # Verify UI separation (Option A)
    index_html = client.get("/").text
    assert "view-traces" not in index_html
    assert "/manager" in index_html

    manager_html = client.get("/manager").text
    assert "Telemetry &amp; Traces" in manager_html
    assert "Audit Ledger" in manager_html