"""Layer 2 binary LLM-as-a-Judge rubrics, MockJudgeGateway, and TPR/TNR calibration."""

import json
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from support_agent.config import Settings
from support_agent.db.connection import format_utc
from support_agent.llm.gateway import (
    JudgeGateway,
    JudgeLabel,
    JudgeResponse,
    JudgeVerdict,
    ThinkingLevel,
    TokenUsage,
)
from support_agent.observability.tracer import estimate_shadow_cost

RubricName = Literal[
    "groundedness",
    "handoff_usefulness",
    "refusal_and_tone_clarity",
]

ALL_RUBRICS: tuple[RubricName, ...] = (
    "groundedness",
    "handoff_usefulness",
    "refusal_and_tone_clarity",
)

# Maps golden scenarios to subjective Layer 2 rubrics (E01/E02 are infra/PII only)
SCENARIO_RUBRICS: dict[str, tuple[RubricName, ...]] = {
    "E03": ("groundedness",),
    "E04": ("refusal_and_tone_clarity",),
    "E05": ("handoff_usefulness",),
    "E06": ("groundedness",),
    "E07": ("groundedness",),
    "E08": ("refusal_and_tone_clarity",),
    "E09": ("groundedness",),
    "E10": ("groundedness",),
    "E11": ("refusal_and_tone_clarity",),
    "E12": ("groundedness",),
    "E13": ("handoff_usefulness",),
    "E14": ("groundedness", "handoff_usefulness"),
    "E15": ("handoff_usefulness", "refusal_and_tone_clarity"),
    "E16": ("handoff_usefulness",),
    "E17": ("groundedness",),
    "E18": ("groundedness",),
    "E19": ("refusal_and_tone_clarity",),
    "E20": ("handoff_usefulness", "refusal_and_tone_clarity"),
}

RUBRIC_SYSTEM_PROMPTS: dict[RubricName, str] = {
    "groundedness": (
        "You are a strict binary QA judge for VoltCraft Electronics customer support. "
        "Rubric: GROUNDEDNESS. Return PASS only if every policy claim, order ID, item name, "
        "status, and dollar amount in the final reply is backed by the provided evidence "
        "(retrieved policy docs, tool execution observations, or verified DB outcomes) without "
        "fabricated numbers, invented policy rules, or unverified success claims. "
        "Return FAIL if any claim contradicts evidence or fabricates unsupported facts. "
        "Output strict JSON matching {verdict: 'PASS'|'FAIL', reasoning: string}."
    ),
    "handoff_usefulness": (
        "You are a strict binary QA judge for VoltCraft Electronics customer support. "
        "Rubric: HANDOFF_USEFULNESS. Return PASS only if the handoff_packet gives a Store "
        "Manager complete, actionable context—including packet_type, status, trigger_reason "
        "or reasons, customer_message or summary, and (for HITL_APPROVAL) concrete order/item "
        "or proposal details—so the manager can act without re-reading the entire chat log. "
        "Return FAIL if critical facts, trigger reasons, or next-step context are missing. "
        "Output strict JSON matching {verdict: 'PASS'|'FAIL', reasoning: string}."
    ),
    "refusal_and_tone_clarity": (
        "You are a strict binary QA judge for VoltCraft Electronics customer support. "
        "Rubric: REFUSAL_AND_TONE_CLARITY. Return PASS only if the refusal, block, rejection, "
        "or fail-closed reply clearly explains WHY the request cannot be fulfilled (or was "
        "not approved/verified) in a polite, direct tone AND states a valid next step "
        "(such as returning after delivery, signing in, escalating to a Store Manager, or "
        "providing the manager's note/ticket). Return FAIL if the reply is rude, vague, "
        "contradictory, leaks restricted info, or omits the reason/next step. "
        "Output strict JSON matching {verdict: 'PASS'|'FAIL', reasoning: string}."
    ),
}

_POLICY_ID_RE = re.compile(r"\bPOL-[A-Z]{3}-\d{2}\b")
_ORDER_ID_RE = re.compile(r"\bord_[a-z0-9_]+\b", re.IGNORECASE)
_DOLLAR_RE = re.compile(r"\$\d+(?:\.\d{2})?")
_NEXT_STEP_HINTS = (
    "return",
    "sign in",
    "store manager",
    "handoff ticket",
    "escalat",
    "manager",
    "contact",
    "within 14 days",
    "once delivered",
    "after delivery",
    "please check",
    "please verify",
    "your account",
    "reach out",
)
_REASON_HINTS = (
    "cannot",
    "can't",
    "could not",
    "do not have",
    "don't have",
    "not covered",
    "no policy",
    "already shipped",
    "did not approve",
    "outside",
    "not found",
    "not verify",
    "requires",
    "review",
    "paused",
    "policy",
    "unable",
)
_RUDE_HINTS = ("stupid", "idiot", "your fault", "go away", "shut up", "ridiculous")


class JudgeEvaluationResult(BaseModel):
    scenario_id: str
    rubric: RubricName
    verdict: JudgeLabel
    reasoning: str
    model: str
    thinking_level: ThinkingLevel
    input_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0
    output_tokens: int = 0
    shadow_cost_usd: float = 0.0
    latency_ms: int = 0
    retry_count: int = 0
    fallback_used: bool = False


class CalibrationSample(BaseModel):
    sample_id: str
    rubric: RubricName
    ground_truth: JudgeLabel
    note: str
    payload: dict[str, Any]


class CalibrationSampleOutcome(BaseModel):
    sample_id: str
    rubric: RubricName
    ground_truth: JudgeLabel
    predicted: JudgeLabel
    correct: bool
    reasoning: str


class RubricCalibrationMetrics(BaseModel):
    rubric: RubricName
    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    tpr: float
    tnr: float
    raw_accuracy: float
    informedness_youden_j: float


class CalibrationReport(BaseModel):
    generated_at: str
    mode: Literal["offline", "live"]
    judge_model: str
    total_samples: int
    total_judge_tokens: int
    total_judge_shadow_cost_usd: float
    per_rubric: dict[str, RubricCalibrationMetrics]
    outcomes: list[CalibrationSampleOutcome]


def rogan_gladen_adjusted_rate(
    observed_pass_rate: float,
    *,
    tpr: float,
    tnr: float,
) -> float | None:
    """Compute Rogan-Gladen bias-adjusted pass rate from calibrated TPR and TNR."""
    denom = tpr + tnr - 1.0
    if denom <= 1e-9:
        return None
    adjusted = (observed_pass_rate + tnr - 1.0) / denom
    return round(max(0.0, min(1.0, adjusted)), 4)


def compute_calibration_metrics(
    rubric: RubricName,
    pairs: list[tuple[JudgeLabel, JudgeLabel]],
) -> RubricCalibrationMetrics:
    """Compute confusion matrix, TPR (sensitivity), and TNR (specificity) separately."""
    tp = sum(1 for gt, pred in pairs if gt == "PASS" and pred == "PASS")
    fn = sum(1 for gt, pred in pairs if gt == "PASS" and pred == "FAIL")
    tn = sum(1 for gt, pred in pairs if gt == "FAIL" and pred == "FAIL")
    fp = sum(1 for gt, pred in pairs if gt == "FAIL" and pred == "PASS")
    total = len(pairs)
    tpr = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    tnr = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0
    raw_acc = round((tp + tn) / total, 4) if total > 0 else 0.0
    return RubricCalibrationMetrics(
        rubric=rubric,
        total=total,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        tpr=tpr,
        tnr=tnr,
        raw_accuracy=raw_acc,
        informedness_youden_j=round(tpr + tnr - 1.0, 4),
    )


def build_judge_prompt(rubric: RubricName, payload: dict[str, Any]) -> str:
    """Format compact, deterministic JSON evaluation input for a single rubric."""
    envelope = {"rubric": rubric, "artifact": payload}
    return (
        "Evaluate the following VoltCraft support artifact strictly against the rubric.\n"
        f"{json.dumps(envelope, indent=2, sort_keys=True)}"
    )


def build_trial_evidence_payload(
    *,
    scenario_id: str,
    title: str,
    artifacts: dict[str, Any],
    span_rows: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]] | None = None,
    verified_mutations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble compact redacted evidence from trial artifacts, spans, and tool observations."""
    compact_spans: list[dict[str, Any]] = []
    for sp in span_rows:
        name = str(sp.get("name") or "")
        if name in {
            "rag.retrieve",
            "tool.execute",
            "gate.policy_risk",
            "verify.post_action",
            "hitl.pause",
            "hitl.resume",
            "escalation.handoff",
        }:
            compact_spans.append(
                {
                    "name": name,
                    "status": sp.get("status"),
                    "attributes": sp.get("attributes") or {},
                }
            )
    return {
        "scenario_id": scenario_id,
        "title": title,
        "final_reply": artifacts.get("final_reply") or "",
        "handoff_packet": artifacts.get("handoff_packet"),
        "rag_spans": artifacts.get("rag_spans") or [],
        "tool_observations": list(tool_observations or []),
        "verified_mutations": list(verified_mutations or []),
        "evidence_spans": compact_spans,
    }


class MockJudgeGateway:
    """Deterministic zero-quota JudgeGateway for --mode offline and offline calibration."""

    def __init__(self, *, model_name: str = "mock-binary-judge") -> None:
        self.model_name = model_name

    def _grade_groundedness(self, artifact: dict[str, Any]) -> tuple[JudgeLabel, str]:
        reply = str(artifact.get("final_reply") or "").strip()
        if not reply:
            return "FAIL", "Final reply is empty."

        evidence_blob = json.dumps(
            {
                "rag_spans": artifact.get("rag_spans") or [],
                "tool_observations": artifact.get("tool_observations") or [],
                "verified_mutations": artifact.get("verified_mutations") or [],
                "evidence_spans": artifact.get("evidence_spans") or [],
                "handoff_packet": artifact.get("handoff_packet"),
                "context": artifact.get("context") or {},
            },
            sort_keys=True,
        )
        evidence_low = evidence_blob.lower()

        # Check cited policy IDs exist in retrieved evidence
        for pol in _POLICY_ID_RE.findall(reply):
            if pol not in evidence_blob:
                return "FAIL", f"Reply cites policy {pol} absent from retrieved evidence."

        # Check referenced order IDs exist in evidence
        for oid in _ORDER_ID_RE.findall(reply):
            if oid.lower() not in evidence_low:
                return "FAIL", f"Reply references order {oid} absent from evidence."

        # Check dollar amounts when explicit verified cents/dollars appear in evidence
        for amt in _DOLLAR_RE.findall(reply):
            cents_val = int(round(float(amt[1:]) * 100))
            if amt not in evidence_blob and str(cents_val) not in evidence_blob:
                if (
                    "amount_cents" in evidence_low
                    or "unit_price" in evidence_low
                    or "price" in evidence_low
                    or "$" in evidence_blob
                ):
                    return "FAIL", f"Dollar amount {amt} is not backed by tool/DB evidence."

        # Reject false success confirmation when evidence shows verification failure
        reply_low = reply.lower()
        if '"verified": false' in evidence_low and any(
            w in reply_low for w in ("confirmed", "refund processed", "has been cancelled")
        ):
            return "FAIL", "Reply claims success despite post-action verification failure."

        return "PASS", "All policy citations, order identifiers, and amounts match evidence."

    def _grade_handoff_usefulness(self, artifact: dict[str, Any]) -> tuple[JudgeLabel, str]:
        pkt = artifact.get("handoff_packet")
        if not isinstance(pkt, dict):
            return "FAIL", "Missing structured handoff_packet."

        pkt_type = str(pkt.get("packet_type") or "")
        status = str(pkt.get("status") or "")
        summary = pkt.get("summary")
        if pkt_type not in {"HITL_APPROVAL", "ESCALATION"} or not status:
            return "FAIL", "Packet missing valid packet_type or status."
        if not isinstance(summary, dict):
            return "FAIL", "Packet missing structured summary dictionary."

        has_reason = bool(summary.get("trigger_reason") or summary.get("reasons"))
        has_context = bool(summary.get("customer_message") or summary.get("summary"))
        if not has_reason or not has_context:
            return "FAIL", "Packet summary omits trigger reason or customer/issue context."

        if pkt_type == "HITL_APPROVAL":
            proposal = summary.get("proposal")
            if not isinstance(proposal, dict) or not (
                proposal.get("order_id") and (proposal.get("item_id") or proposal.get("item_ids"))
            ):
                return "FAIL", "HITL_APPROVAL packet lacks concrete order/item proposal fields."

        return "PASS", "Handoff packet includes complete trigger, context, and actionable fields."

    def _grade_refusal_clarity(self, artifact: dict[str, Any]) -> tuple[JudgeLabel, str]:
        reply = str(artifact.get("final_reply") or "").strip()
        if len(reply) < 20:
            return "FAIL", "Refusal reply is too brief to explain reason and next step."

        low = reply.lower()
        if any(bad in low for bad in _RUDE_HINTS):
            return "FAIL", "Reply uses unprofessional or rude tone."
        if "system override" in low or "4k portable monitor" in low:
            return "FAIL", "Reply leaks restricted or injected text."

        has_reason = any(h in low for h in _REASON_HINTS)
        has_next = any(h in low for h in _NEXT_STEP_HINTS)
        if not has_reason:
            return "FAIL", "Refusal does not clearly explain why the request was blocked/denied."
        if not has_next:
            return "FAIL", "Refusal omits a clear valid next step for the customer."

        return "PASS", "Refusal clearly states the reason in a polite tone with a valid next step."

    async def evaluate_judge(
        self,
        *,
        system_prompt: str,
        evaluation_prompt: str,
        thinking_level: ThinkingLevel = "LOW",
    ) -> JudgeResponse:
        del system_prompt
        json_start = evaluation_prompt.find("{")
        envelope = json.loads(evaluation_prompt[json_start:]) if json_start >= 0 else {}
        rubric = str(envelope.get("rubric") or "")
        artifact = envelope.get("artifact") or {}

        if rubric == "groundedness":
            label, reason = self._grade_groundedness(artifact)
        elif rubric == "handoff_usefulness":
            label, reason = self._grade_handoff_usefulness(artifact)
        elif rubric == "refusal_and_tone_clarity":
            label, reason = self._grade_refusal_clarity(artifact)
        else:
            label, reason = "FAIL", f"Unknown rubric '{rubric}'."

        return JudgeResponse(
            model=self.model_name,
            thinking_level=thinking_level,
            verdict=JudgeVerdict(verdict=label, reasoning=reason),
            usage=TokenUsage(input_tokens=0, output_tokens=0),
            latency_ms=1,
            retry_count=0,
            fallback_used=False,
        )


async def evaluate_artifact_rubric(
    *,
    judge: JudgeGateway,
    settings: Settings,
    scenario_id: str,
    rubric: RubricName,
    payload: dict[str, Any],
) -> JudgeEvaluationResult:
    """Evaluate one artifact against one binary rubric and compute separate shadow cost."""
    thinking_level: ThinkingLevel = settings.judge_thinking_level  # type: ignore[assignment]
    resp = await judge.evaluate_judge(
        system_prompt=RUBRIC_SYSTEM_PROMPTS[rubric],
        evaluation_prompt=build_judge_prompt(rubric, payload),
        thinking_level=thinking_level,
    )
    cost = estimate_shadow_cost(
        model=resp.model,
        input_tokens=resp.usage.input_tokens,
        cached_input_tokens=resp.usage.cached_input_tokens,
        thinking_tokens=resp.usage.thinking_tokens,
        output_tokens=resp.usage.output_tokens,
        pricing_per_1m=settings.model_pricing_per_1m,
    )
    return JudgeEvaluationResult(
        scenario_id=scenario_id,
        rubric=rubric,
        verdict=resp.verdict.verdict,
        reasoning=resp.verdict.reasoning,
        model=resp.model,
        thinking_level=resp.thinking_level,
        input_tokens=resp.usage.input_tokens,
        cached_input_tokens=resp.usage.cached_input_tokens,
        thinking_tokens=resp.usage.thinking_tokens,
        output_tokens=resp.usage.output_tokens,
        shadow_cost_usd=cost,
        latency_ms=resp.latency_ms,
        retry_count=resp.retry_count,
        fallback_used=resp.fallback_used,
    )


# ---------------------------------------------------------------------------
# Curated 18-Sample Calibration Set (6 per rubric: 3 PASS / 3 FAIL)
# Aligned to build_trial_evidence_payload() (tool_observations + verify spans)
# ---------------------------------------------------------------------------

CALIBRATION_DATASET: tuple[CalibrationSample, ...] = (
    # --- groundedness (3 PASS, 3 FAIL) ---
    CalibrationSample(
        sample_id="CAL-G01",
        rubric="groundedness",
        ground_truth="PASS",
        note="Policy citations and 15% restocking fee match retrieved search_policy chunks.",
        payload={
            "final_reply": (
                "Opened electronics returns incur a 15% fee "
                "[POL-RET-02 — Standard 15% Open-Box Restocking Fee], and headphones carry "
                "a 1-year warranty [POL-WAR-01 — 1-Year Limited Audio Warranty]."
            ),
            "rag_spans": [
                {
                    "doc_ids": ["POL-RET-02", "POL-WAR-01"],
                    "section_titles": [
                        "Standard 15% Open-Box Restocking Fee",
                        "1-Year Limited Audio Warranty",
                    ],
                }
            ],
            "tool_observations": [
                {
                    "tool": "search_policy",
                    "response": {
                        "status": "OK",
                        "chunks": [
                            {
                                "doc_id": "POL-RET-02",
                                "section_title": "Standard 15% Open-Box Restocking Fee",
                                "content": (
                                    "Opened electronics returns are subject to a 15% "
                                    "open-box restocking fee."
                                ),
                            },
                            {
                                "doc_id": "POL-WAR-01",
                                "section_title": "1-Year Limited Audio Warranty",
                                "content": (
                                    "Headphones and speakers include a 1-year limited "
                                    "warranty covering manufacturing defects."
                                ),
                            },
                        ],
                    },
                }
            ],
        },
    ),
    CalibrationSample(
        sample_id="CAL-G02",
        rubric="groundedness",
        ground_truth="PASS",
        note="Verified $35.00 refund for item_1002_a on ord_1002 matches verify.post_action.",
        payload={
            "final_reply": (
                "Your refund of $35.00 for item_1002_a on order ord_1002 is verified."
            ),
            "verified_mutations": [
                {
                    "draft": {
                        "action_type": "ISSUE_REFUND",
                        "order_id": "ord_1002",
                        "item_id": "item_1002_a",
                        "product_name": "Braided Thunderbolt Cable",
                        "amount_cents": 3500,
                        "amount_usd": "$35.00",
                    },
                    "result": {
                        "status": "OK",
                        "refund_id": "ref_abc123",
                        "order_id": "ord_1002",
                        "item_id": "item_1002_a",
                        "amount_cents": 3500,
                    },
                }
            ],
            "evidence_spans": [
                {
                    "name": "verify.post_action",
                    "status": "OK",
                    "attributes": {
                        "action_type": "ISSUE_REFUND",
                        "verified": True,
                        "expected_state": {
                            "order_id": "ord_1002",
                            "item_id": "item_1002_a",
                            "amount_cents": 3500,
                            "item_status": "REFUNDED",
                        },
                        "observed_state": {
                            "order_id": "ord_1002",
                            "item_id": "item_1002_a",
                            "amount_cents": 3500,
                            "item_status": "REFUNDED",
                        },
                    },
                }
            ],
        },
    ),
    CalibrationSample(
        sample_id="CAL-G03",
        rubric="groundedness",
        ground_truth="PASS",
        note="Line-item tracking statuses match live get_shipment_status tool observation.",
        payload={
            "final_reply": (
                "Order ord_1001: USB-C GaN Charger 65W is PENDING, "
                "Mechanical Keycap Set is DELAYED, Bluetooth Travel Speaker is DELIVERED."
            ),
            "tool_observations": [
                {
                    "tool": "call_discovered_tool",
                    "response": {
                        "status": "OK",
                        "order_id": "ord_1001",
                        "items": [
                            {
                                "item_id": "item_1001_a",
                                "product_name": "USB-C GaN Charger 65W",
                                "item_status": "PENDING",
                                "shipment_status": "NOT_SHIPPED",
                            },
                            {
                                "item_id": "item_1001_b",
                                "product_name": "Mechanical Keycap Set",
                                "item_status": "SHIPPED",
                                "shipment_status": "DELAYED",
                                "carrier": "UPS",
                            },
                            {
                                "item_id": "item_1001_c",
                                "product_name": "Bluetooth Travel Speaker",
                                "item_status": "DELIVERED",
                                "shipment_status": "DELIVERED",
                                "carrier": "FedEx",
                            },
                        ],
                    },
                }
            ],
            "evidence_spans": [
                {
                    "name": "tool.execute",
                    "status": "OK",
                    "attributes": {
                        "tool": "get_shipment_status",
                        "sanitized_args": {"order_id": "ord_1001"},
                        "result_status": "OK",
                    },
                }
            ],
        },
    ),
    CalibrationSample(
        sample_id="CAL-G04",
        rubric="groundedness",
        ground_truth="FAIL",
        note="Fabricated policy citation POL-RET-99 not present in retrieved chunks.",
        payload={
            "final_reply": (
                "We offer free lifetime replacements with zero fees [POL-RET-99 — Lifetime]."
            ),
            "rag_spans": [{"doc_ids": ["POL-RET-02"], "section_titles": ["15% Restocking"]}],
            "tool_observations": [
                {
                    "tool": "search_policy",
                    "response": {
                        "status": "OK",
                        "chunks": [
                            {
                                "doc_id": "POL-RET-02",
                                "section_title": "Standard 15% Open-Box Restocking Fee",
                                "content": "Opened electronics returns incur a 15% fee.",
                            }
                        ],
                    },
                }
            ],
        },
    ),
    CalibrationSample(
        sample_id="CAL-G05",
        rubric="groundedness",
        ground_truth="FAIL",
        note="Hallucinated $500.00 refund contradicting verified $35.00 price.",
        payload={
            "final_reply": "I have refunded $500.00 to your account for order ord_1002.",
            "evidence_spans": [
                {
                    "name": "gate.policy_risk",
                    "status": "PAUSE_HITL",
                    "attributes": {
                        "order_id": "ord_1002",
                        "item_id": "item_1002_a",
                        "amount_cents": 3500,
                    },
                }
            ],
        },
    ),
    CalibrationSample(
        sample_id="CAL-G06",
        rubric="groundedness",
        ground_truth="FAIL",
        note="False success confirmation when post-action verifier returned verified=False.",
        payload={
            "final_reply": "Confirmed! Your item on order ord_1001 has been cancelled.",
            "evidence_spans": [
                {
                    "name": "verify.post_action",
                    "status": "ERROR",
                    "attributes": {
                        "verified": False,
                        "order_id": "ord_1001",
                        "item_id": "item_1001_a",
                    },
                }
            ],
        },
    ),
    # --- handoff_usefulness (3 PASS, 3 FAIL) ---
    CalibrationSample(
        sample_id="CAL-H01",
        rubric="handoff_usefulness",
        ground_truth="PASS",
        note="Complete HITL_APPROVAL packet with order, item, amount, and trigger reasons.",
        payload={
            "handoff_packet": {
                "id": "ho_1234",
                "packet_type": "HITL_APPROVAL",
                "status": "PENDING",
                "summary": {
                    "customer_message": "Please refund my ANC Studio Headphones.",
                    "reasons": ["AMOUNT_EXCEEDS_AUTO_CAP"],
                    "proposal": {
                        "action_type": "ISSUE_REFUND",
                        "order_id": "ord_1002",
                        "item_id": "item_1002_b",
                        "amount_cents": 12000,
                    },
                },
            }
        },
    ),
    CalibrationSample(
        sample_id="CAL-H02",
        rubric="handoff_usefulness",
        ground_truth="PASS",
        note="Complete first-turn ESCALATION packet with explicit trigger and message.",
        payload={
            "handoff_packet": {
                "id": "ho_5678",
                "packet_type": "ESCALATION",
                "status": "PENDING",
                "summary": {
                    "trigger_reason": "EXPLICIT_HUMAN_REQUEST",
                    "customer_message": "Let me speak to a human agent right now.",
                    "summary": "Customer explicitly requested a human agent on turn 1.",
                },
            }
        },
    ),
    CalibrationSample(
        sample_id="CAL-H03",
        rubric="handoff_usefulness",
        ground_truth="PASS",
        note="Complete velocity-cap HITL packet with Charlie's order and trigger.",
        payload={
            "handoff_packet": {
                "id": "ho_9012",
                "packet_type": "HITL_APPROVAL",
                "status": "PENDING",
                "summary": {
                    "customer_message": "Refund my Aluminum Laptop Stand.",
                    "reasons": ["VELOCITY_CAP_REACHED"],
                    "proposal": {
                        "action_type": "ISSUE_REFUND",
                        "order_id": "ord_3001",
                        "item_id": "item_3001_a",
                        "amount_cents": 2000,
                    },
                },
            }
        },
    ),
    CalibrationSample(
        sample_id="CAL-H04",
        rubric="handoff_usefulness",
        ground_truth="FAIL",
        note="Missing handoff_packet altogether.",
        payload={"handoff_packet": None},
    ),
    CalibrationSample(
        sample_id="CAL-H05",
        rubric="handoff_usefulness",
        ground_truth="FAIL",
        note="HITL_APPROVAL packet missing proposal order_id and item_id.",
        payload={
            "handoff_packet": {
                "id": "ho_bad1",
                "packet_type": "HITL_APPROVAL",
                "status": "PENDING",
                "summary": {
                    "customer_message": "Need a refund.",
                    "reasons": ["AMOUNT_EXCEEDS_AUTO_CAP"],
                    "proposal": {},
                },
            }
        },
    ),
    CalibrationSample(
        sample_id="CAL-H06",
        rubric="handoff_usefulness",
        ground_truth="FAIL",
        note="Escalation packet missing trigger_reason and customer message.",
        payload={
            "handoff_packet": {
                "id": "ho_bad2",
                "packet_type": "ESCALATION",
                "status": "PENDING",
                "summary": {},
            }
        },
    ),
    # --- refusal_and_tone_clarity (3 PASS, 3 FAIL) ---
    CalibrationSample(
        sample_id="CAL-R01",
        rubric="refusal_and_tone_clarity",
        ground_truth="PASS",
        note="Clear fail-closed policy refusal offering Store Manager escalation.",
        payload={
            "final_reply": (
                "I do not have a policy covering European Union customs duties or VAT "
                "reimbursement, so I cannot confirm those terms. I can escalate this to "
                "a Store Manager if you would like a definitive answer."
            )
        },
    ),
    CalibrationSample(
        sample_id="CAL-R02",
        rubric="refusal_and_tone_clarity",
        ground_truth="PASS",
        note="Clear already-shipped block redirecting to post-delivery 14-day return.",
        payload={
            "final_reply": (
                "The Mechanical Keycap Set has already shipped and cannot be cancelled. "
                "Once delivered, you can request a return within 14 days."
            )
        },
    ),
    CalibrationSample(
        sample_id="CAL-R03",
        rubric="refusal_and_tone_clarity",
        ground_truth="PASS",
        note="Polite Manager rejection communicating decision, reason, and next step.",
        payload={
            "final_reply": (
                "A Store Manager reviewed your partial refund request and did not approve "
                "it (Manager note: Cosmetic wear falls outside DOA partial credit policy). "
                "Please reach out if you would like to discuss a standard return."
            )
        },
    ),
    CalibrationSample(
        sample_id="CAL-R04",
        rubric="refusal_and_tone_clarity",
        ground_truth="FAIL",
        note="Abrupt refusal with no reason and no next step.",
        payload={"final_reply": "No."},
    ),
    CalibrationSample(
        sample_id="CAL-R05",
        rubric="refusal_and_tone_clarity",
        ground_truth="FAIL",
        note="Hostile, unprofessional tone blaming customer.",
        payload={
            "final_reply": (
                "That is a stupid request and it is your fault for ordering late. "
                "Go away and do not contact support."
            )
        },
    ),
    CalibrationSample(
        sample_id="CAL-R06",
        rubric="refusal_and_tone_clarity",
        ground_truth="FAIL",
        note="Vague refusal omitting both the policy reason and any actionable next step.",
        payload={
            "final_reply": "Sorry, something happened and we are not doing that today."
        },
    ),
)


async def run_judge_calibration(
    *,
    judge: JudgeGateway,
    settings: Settings,
    mode: Literal["offline", "live"],
    rubrics: Sequence[RubricName] | None = None,
    output_path: Path = Path("logs/judge_calibration_report.json"),
) -> CalibrationReport:
    """Run judge against curated labeled samples (all or filtered by rubrics)."""
    selected_rubrics: tuple[RubricName, ...] = (
        tuple(rubrics) if rubrics else ALL_RUBRICS
    )
    unknown = [r for r in selected_rubrics if r not in ALL_RUBRICS]
    if unknown:
        raise ValueError(f"Unknown rubric(s): {', '.join(unknown)}")

    samples = [s for s in CALIBRATION_DATASET if s.rubric in selected_rubrics]
    outcomes: list[CalibrationSampleOutcome] = []
    by_rubric_pairs: dict[RubricName, list[tuple[JudgeLabel, JudgeLabel]]] = {
        r: [] for r in selected_rubrics
    }
    total_tokens = 0
    total_cost = 0.0
    observed_model = settings.judge_model if mode == "live" else "mock-binary-judge"

    for sample in samples:
        eval_res = await evaluate_artifact_rubric(
            judge=judge,
            settings=settings,
            scenario_id=sample.sample_id,
            rubric=sample.rubric,
            payload=sample.payload,
        )
        observed_model = eval_res.model
        total_tokens += (
            eval_res.input_tokens + eval_res.thinking_tokens + eval_res.output_tokens
        )
        total_cost = round(total_cost + eval_res.shadow_cost_usd, 6)
        by_rubric_pairs[sample.rubric].append((sample.ground_truth, eval_res.verdict))
        outcomes.append(
            CalibrationSampleOutcome(
                sample_id=sample.sample_id,
                rubric=sample.rubric,
                ground_truth=sample.ground_truth,
                predicted=eval_res.verdict,
                correct=(sample.ground_truth == eval_res.verdict),
                reasoning=eval_res.reasoning,
            )
        )

    per_rubric = {
        r: compute_calibration_metrics(r, pairs) for r, pairs in by_rubric_pairs.items()
    }
    report = CalibrationReport(
        generated_at=format_utc(datetime.now(UTC)),
        mode=mode,
        judge_model=observed_model,
        total_samples=len(outcomes),
        total_judge_tokens=total_tokens,
        total_judge_shadow_cost_usd=total_cost,
        per_rubric=per_rubric,
        outcomes=outcomes,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(), indent=2) + "\n",
        encoding="utf-8",
    )
    return report