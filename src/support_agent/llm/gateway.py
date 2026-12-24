"""SDK-isolated 2-model Gemini cascade + binary judge with bounded timeouts and fallback."""

import asyncio
import base64
import importlib
import json
import random
import re
import time
from typing import Any, Literal, Protocol, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from support_agent.config import Settings

TriageIntent = Literal[
    "GENERAL_POLICY_QA",
    "ACCOUNT_ACTION_OR_MULTI_INTENT",
    "OUT_OF_SCOPE",
]
ThinkingLevel = Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"]
JudgeLabel = Literal["PASS", "FAIL"]

_ModelT = TypeVar("_ModelT", bound=BaseModel)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503})
_TIMEOUT_STATUS_CODES = frozenset({408, 504})


def _collect_exception_types(
    module_names: tuple[str, ...],
    attr_names: tuple[str, ...],
) -> tuple[type[BaseException], ...]:
    """Optionally resolve transport exception classes across installed HTTP backends."""
    found: list[type[BaseException]] = []
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in attr_names:
            exc_type = getattr(mod, attr, None)
            if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
                found.append(exc_type)
    return tuple(found)


def _setting_default(field_name: str) -> Any:
    """Read a field's default directly from Settings (SSOT in config.py)."""
    return Settings.model_fields[field_name].default


_TIMEOUT_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    *_collect_exception_types(("httpx", "httpx2", "httpcore"), ("TimeoutException",)),
    *_collect_exception_types(("aiohttp",), ("ServerTimeoutError",)),
)
_TRANSIENT_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    *_collect_exception_types(
        ("httpx", "httpx2", "httpcore"),
        ("NetworkError", "RemoteProtocolError"),
    ),
    *_collect_exception_types(
        ("aiohttp",),
        ("ClientConnectionError", "ClientPayloadError"),
    ),
)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0
    output_tokens: int = 0


class ToolCall(BaseModel):
    """Portable, msgpack-safe representation of a model function call."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Preserves Gemini 4 thought_signature across multi-turn tool loops
    thought_signature_b64: str | None = None


class ToolResult(BaseModel):
    """Portable representation of a tool execution output fed back to the model."""

    call_id: str
    name: str
    response: dict[str, Any]


class ChatMessage(BaseModel):
    """SDK-independent turn message safe for LangGraph strict msgpack checkpoints."""

    role: Literal["user", "model", "tool"]
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)


class TriageDecision(BaseModel):
    """Structured routing verdict produced by triage_model (gemini-3.5-flash-lite)."""

    intent: TriageIntent
    reason: str
    requires_auth: bool = False


class JudgeVerdict(BaseModel):
    """Strict binary PASS/FAIL verdict from LLM-as-a-Judge (no 1-5 scales)."""

    verdict: JudgeLabel
    reasoning: str = Field(min_length=1, max_length=1000)


class LLMResponse(BaseModel):
    model: str
    thinking_level: ThinkingLevel
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = None
    latency_ms: int = 0
    retry_count: int = 0
    fallback_used: bool = False


class TriageResponse(BaseModel):
    model: str
    thinking_level: ThinkingLevel
    decision: TriageDecision
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: int = 0
    retry_count: int = 0


class JudgeResponse(BaseModel):
    model: str
    thinking_level: ThinkingLevel
    verdict: JudgeVerdict
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: int = 0
    retry_count: int = 0
    fallback_used: bool = False


class LLMGateway(Protocol):
    """Port interface decoupling LangGraph orchestration from the underlying LLM SDK."""

    async def classify_triage(
        self,
        *,
        system_prompt: str,
        user_message: str,
        is_authenticated: bool,
        thinking_level: ThinkingLevel = "MINIMAL",
    ) -> TriageResponse: ...

    async def generate_agent_turn(
        self,
        *,
        system_prompt: str,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        thinking_level: ThinkingLevel = "LOW",
    ) -> LLMResponse: ...


class JudgeGateway(Protocol):
    """Port interface for opt-in binary LLM-as-a-Judge evaluations (Layer 2)."""

    async def evaluate_judge(
        self,
        *,
        system_prompt: str,
        evaluation_prompt: str,
        thinking_level: ThinkingLevel = "LOW",
    ) -> JudgeResponse: ...


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    """Return True when a 429 error indicates daily (RPD) quota exhaustion."""
    if not isinstance(exc, genai_errors.APIError):
        return False
    if getattr(exc, "code", None) != 429:
        return False
    payload = f"{getattr(exc, 'response_json', '')} {exc}".lower()
    return "perday" in payload or "per day" in payload


def _is_timeout_exception(exc: Exception) -> bool:
    """Return True for client timeouts or server-side 408/504 deadline exceeded."""
    if isinstance(exc, _TIMEOUT_TRANSPORT_ERRORS):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _TIMEOUT_STATUS_CODES
    return False


def _is_retryable_transient_exception(exc: Exception) -> bool:
    """Return True for transient RPM/5xx errors or dropped streams (excludes RPD & timeouts)."""
    if _is_daily_quota_exhausted(exc) or _is_timeout_exception(exc):
        return False
    if isinstance(exc, _TRANSIENT_TRANSPORT_ERRORS):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _TRANSIENT_STATUS_CODES
    return False


def _should_fallback(exc: Exception) -> bool:
    """Fail over on RPD exhaustion or transient 429/503—never double-spend on 504/timeout."""
    return _is_daily_quota_exhausted(exc) or _is_retryable_transient_exception(exc)


def _extract_usage(response: Any) -> TokenUsage:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
        cached_input_tokens=int(getattr(meta, "cached_content_token_count", 0) or 0),
        thinking_tokens=int(getattr(meta, "thoughts_token_count", 0) or 0),
        output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
    )


def _to_genai_tools(tool_schemas: list[dict[str, Any]]) -> list[genai_types.Tool]:
    """Convert canonical tool dicts to Google GenAI FunctionDeclarations."""
    if not tool_schemas:
        return []
    declarations: list[genai_types.FunctionDeclaration] = []
    for schema in tool_schemas:
        # Sort keys deterministically to keep KV-cache prefixes byte-identical
        clean_params = json.loads(json.dumps(schema["parameters"], sort_keys=True))
        declarations.append(
            genai_types.FunctionDeclaration(
                name=schema["name"],
                description=schema.get("description", ""),
                parameters_json_schema=clean_params,
            )
        )
    return [genai_types.Tool(function_declarations=declarations)]


def _to_genai_contents(messages: list[ChatMessage]) -> list[genai_types.Content]:
    """Translate portable ChatMessage history into Google GenAI Content objects."""
    contents: list[genai_types.Content] = []
    for msg in messages:
        if msg.role == "user":
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=msg.text or "")],
                )
            )
        elif msg.role == "model":
            parts: list[genai_types.Part] = []
            if msg.text:
                parts.append(genai_types.Part.from_text(text=msg.text))
            for tc in msg.tool_calls:
                sig_bytes = (
                    base64.b64decode(tc.thought_signature_b64) if tc.thought_signature_b64 else None
                )
                parts.append(
                    genai_types.Part(
                        function_call=genai_types.FunctionCall(
                            id=tc.call_id,
                            name=tc.name,
                            args=tc.arguments,
                        ),
                        thought_signature=sig_bytes,
                    )
                )
            if parts:
                contents.append(genai_types.Content(role="model", parts=parts))
        elif msg.role == "tool":
            # Gemini expects tool outputs as FunctionResponse parts under role='user'
            parts = [
                genai_types.Part(
                    function_response=genai_types.FunctionResponse(
                        id=tr.call_id,
                        name=tr.name,
                        response=tr.response,
                    )
                )
                for tr in msg.tool_results
            ]
            if parts:
                contents.append(genai_types.Content(role="user", parts=parts))
    return contents


def _parse_model_parts(response: Any) -> tuple[str, list[ToolCall], str | None]:
    """Extract visible text, tool calls (with thought signatures), and finish_reason."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "", [], None

    cand = candidates[0]
    finish_reason = str(getattr(cand, "finish_reason", "") or "") or None
    content = getattr(cand, "content", None)
    parts = getattr(content, "parts", None) or []

    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []

    for idx, part in enumerate(parts):
        # Skip internal thought summaries so they never leak into customer-visible text
        if getattr(part, "thought", False):
            continue
        fc = getattr(part, "function_call", None)
        if fc is not None:
            raw_sig = getattr(part, "thought_signature", None)
            sig_b64 = (
                base64.b64encode(raw_sig).decode("ascii")
                if isinstance(raw_sig, bytes | bytearray)
                else None
            )
            call_id = getattr(fc, "id", None) or f"fc_{idx}_{fc.name}"
            tool_calls.append(
                ToolCall(
                    call_id=str(call_id),
                    name=str(fc.name),
                    arguments=dict(fc.args or {}),
                    thought_signature_b64=sig_b64,
                )
            )
            continue
        text = getattr(part, "text", None)
        if text:
            text_chunks.append(text)

    return "".join(text_chunks).strip(), tool_calls, finish_reason


def _parse_structured_response[ModelT: BaseModel](response: Any, model_cls: type[ModelT]) -> ModelT:
    """Validate structured output across Pydantic, dict, and fenced JSON text responses."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, model_cls):
        return parsed
    if isinstance(parsed, dict):
        return model_cls.model_validate(parsed)

    raw_text, _, _ = _parse_model_parts(response)
    if not raw_text:
        fallback_text = getattr(response, "text", None)
        if isinstance(fallback_text, str):
            raw_text = fallback_text.strip()

    fence_match = _CODE_FENCE_RE.match(raw_text)
    cleaned = fence_match.group(1).strip() if fence_match else raw_text
    return model_cls.model_validate_json(cleaned)


class GeminiGateway:
    """Two-model Gemini cascade + binary judge with bounded timeouts and fallback."""

    def __init__(
        self,
        *,
        api_key: str | None,
        triage_model: str | None = None,
        agent_model: str | None = None,
        agent_fallback_model: str | None = None,
        judge_model: str | None = None,
        judge_fallback_model: str | None = None,
        timeout_seconds: float | None = None,
        timeout_max_retries: int | None = None,
        max_retries: int | None = None,
        base_backoff_seconds: float | None = None,
        backoff_jitter_ratio: float | None = None,
        client: Any | None = None,
    ) -> None:
        self.triage_model: str = (
            triage_model if triage_model is not None else _setting_default("triage_model")
        )
        self.agent_model: str = (
            agent_model if agent_model is not None else _setting_default("agent_model")
        )
        self.agent_fallback_model = agent_fallback_model
        self.judge_model: str = (
            judge_model if judge_model is not None else _setting_default("judge_model")
        )
        self.judge_fallback_model = judge_fallback_model
        self.timeout_seconds: float = (
            timeout_seconds
            if timeout_seconds is not None
            else _setting_default("llm_timeout_seconds")
        )
        self.timeout_max_retries: int = (
            timeout_max_retries
            if timeout_max_retries is not None
            else _setting_default("llm_timeout_max_retries")
        )
        self.max_retries: int = (
            max_retries if max_retries is not None else _setting_default("llm_max_retries")
        )
        self.base_backoff_seconds: float = (
            base_backoff_seconds
            if base_backoff_seconds is not None
            else _setting_default("llm_base_backoff_seconds")
        )
        self.backoff_jitter_ratio: float = (
            backoff_jitter_ratio
            if backoff_jitter_ratio is not None
            else _setting_default("llm_backoff_jitter_ratio")
        )
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise ValueError("GEMINI_API_KEY is required in .env to initialize GeminiGateway.")
            # Timeout is in milliseconds; attempts=1 disables hidden SDK retries so
            # _call_with_backoff remains the single retry owner.
            http_options = genai_types.HttpOptions(
                timeout=max(1000, int(self.timeout_seconds * 1000)),
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=api_key, http_options=http_options)

    @classmethod
    def from_settings(cls, settings: Settings) -> "GeminiGateway":
        api_key = (
            settings.gemini_api_key.get_secret_value()
            if settings.gemini_api_key is not None
            else None
        )
        return cls(
            api_key=api_key,
            triage_model=settings.triage_model,
            agent_model=settings.agent_model,
            agent_fallback_model=settings.agent_fallback_model,
            judge_model=settings.judge_model,
            judge_fallback_model=settings.judge_fallback_model,
            timeout_seconds=settings.llm_timeout_seconds,
            timeout_max_retries=settings.llm_timeout_max_retries,
            max_retries=settings.llm_max_retries,
            base_backoff_seconds=settings.llm_base_backoff_seconds,
            backoff_jitter_ratio=settings.llm_backoff_jitter_ratio,
        )

    async def _call_with_backoff(
        self,
        *,
        model: str,
        contents: Any,
        config: genai_types.GenerateContentConfig,
        retry_counter: list[int] | None = None,
    ) -> tuple[Any, int, int]:
        """Call Gemini async API with per-attempt timeout and split retry budgets."""
        started = time.perf_counter()
        retries = 0
        timeout_retries = 0
        while True:
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self.timeout_seconds,
                )
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                return response, elapsed_ms, retries
            except Exception as exc:
                if _is_timeout_exception(exc):
                    if timeout_retries >= self.timeout_max_retries:
                        raise
                    timeout_retries += 1
                    retries += 1
                elif _is_retryable_transient_exception(exc):
                    if retries >= self.max_retries:
                        raise
                    retries += 1
                else:
                    raise

                if retry_counter is not None:
                    retry_counter[0] += 1
                delay = self.base_backoff_seconds * (2 ** (retries - 1))
                jitter = random.uniform(0.0, self.backoff_jitter_ratio * delay)
                await asyncio.sleep(delay + jitter)

    async def _call_with_fallback(
        self,
        *,
        primary_model: str,
        fallback_model: str | None,
        contents: Any,
        config: genai_types.GenerateContentConfig,
    ) -> tuple[Any, int, int, str, bool]:
        """Try primary_model; fail over on RPD or exhausted transient retries."""
        started = time.perf_counter()
        primary_retry_counter = [0]
        try:
            response, elapsed_ms, retries = await self._call_with_backoff(
                model=primary_model,
                contents=contents,
                config=config,
                retry_counter=primary_retry_counter,
            )
            return response, elapsed_ms, retries, primary_model, False
        except Exception as exc:
            if not fallback_model or fallback_model == primary_model or not _should_fallback(exc):
                raise
            response, _, fallback_retries = await self._call_with_backoff(
                model=fallback_model,
                contents=contents,
                config=config,
            )
            total_ms = int((time.perf_counter() - started) * 1000)
            total_retries = primary_retry_counter[0] + fallback_retries
            return response, total_ms, total_retries, fallback_model, True

    async def classify_triage(
        self,
        *,
        system_prompt: str,
        user_message: str,
        is_authenticated: bool,
        thinking_level: ThinkingLevel = "MINIMAL",
    ) -> TriageResponse:
        """Route inbound customer turn using lightweight triage_model."""
        auth_label = "AUTHENTICATED_CUSTOMER" if is_authenticated else "GUEST_UNAUTHENTICATED"
        prompt = f"Session status: {auth_label}\nCustomer message: {user_message}"

        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=TriageDecision,
            thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_level),
        )
        response, elapsed_ms, retries = await self._call_with_backoff(
            model=self.triage_model,
            contents=prompt,
            config=config,
        )
        decision = _parse_structured_response(response, TriageDecision)

        return TriageResponse(
            model=self.triage_model,
            thinking_level=thinking_level,
            decision=decision,
            usage=_extract_usage(response),
            latency_ms=elapsed_ms,
            retry_count=retries,
        )

    async def generate_agent_turn(
        self,
        *,
        system_prompt: str,
        messages: list[ChatMessage],
        tool_schemas: list[dict[str, Any]],
        thinking_level: ThinkingLevel = "LOW",
    ) -> LLMResponse:
        """Run one reasoning/tool step on agent_model with fallback on quota/transient errors."""
        if thinking_level == "MINIMAL":
            raise ValueError("agent_model does not support thinking_level='MINIMAL'.")

        # Gemini 4 hygiene: omit temperature, top_p, top_k; steer via thinking_level
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=_to_genai_tools(tool_schemas),
            thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_level),
        )
        response, elapsed_ms, retries, active_model, fallback_used = await self._call_with_fallback(
            primary_model=self.agent_model,
            fallback_model=self.agent_fallback_model,
            contents=_to_genai_contents(messages),
            config=config,
        )
        text, tool_calls, finish_reason = _parse_model_parts(response)
        return LLMResponse(
            model=active_model,
            thinking_level=thinking_level,
            text=text,
            tool_calls=tool_calls,
            usage=_extract_usage(response),
            finish_reason=finish_reason,
            latency_ms=elapsed_ms,
            retry_count=retries,
            fallback_used=fallback_used,
        )

    async def evaluate_judge(
        self,
        *,
        system_prompt: str,
        evaluation_prompt: str,
        thinking_level: ThinkingLevel = "LOW",
    ) -> JudgeResponse:
        """Run a strict binary PASS/FAIL judge evaluation with automatic fallback."""
        # Gemini hygiene: omit temperature/top_p/top_k; enforce strict Pydantic JSON schema
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=JudgeVerdict,
            thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_level),
        )
        response, elapsed_ms, retries, active_model, fallback_used = await self._call_with_fallback(
            primary_model=self.judge_model,
            fallback_model=self.judge_fallback_model,
            contents=evaluation_prompt,
            config=config,
        )
        verdict = _parse_structured_response(response, JudgeVerdict)
        return JudgeResponse(
            model=active_model,
            thinking_level=thinking_level,
            verdict=verdict,
            usage=_extract_usage(response),
            latency_ms=elapsed_ms,
            retry_count=retries,
            fallback_used=fallback_used,
        )
