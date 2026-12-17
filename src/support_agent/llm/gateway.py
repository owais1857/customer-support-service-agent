"""SDK-isolated 2-model Gemini cascade with bounded timeouts, backoff, and token accounting."""

import asyncio
import base64
import json
import random
import time
from typing import Any, Literal, Protocol

import httpx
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

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_TRANSPORT_ERRORS = (
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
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


class LLMResponse(BaseModel):
    model: str
    thinking_level: ThinkingLevel
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = None
    latency_ms: int = 0
    retry_count: int = 0


class TriageResponse(BaseModel):
    model: str
    thinking_level: ThinkingLevel
    decision: TriageDecision
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: int = 0
    retry_count: int = 0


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


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True for transient HTTP status codes, timeouts, or dropped streams."""
    if isinstance(exc, _RETRYABLE_TRANSPORT_ERRORS):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _RETRYABLE_STATUS_CODES
    return False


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
                    base64.b64decode(tc.thought_signature_b64)
                    if tc.thought_signature_b64
                    else None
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


class GeminiGateway:
    """Two-model Gemini cascade (flash-lite triage + gemini-4-hydrogen agent)."""

    def __init__(
        self,
        *,
        api_key: str | None,
        triage_model: str,
        agent_model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        backoff_jitter_ratio: float = 0.25,
        client: Any | None = None,
    ) -> None:
        self.triage_model = triage_model
        self.agent_model = agent_model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.backoff_jitter_ratio = backoff_jitter_ratio
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY is required in .env to initialize GeminiGateway."
                )
            # Timeout is in milliseconds; attempts=1 disables hidden SDK retries so
            # _call_with_backoff remains the single retry owner.
            http_options = genai_types.HttpOptions(
                timeout=max(1000, int(timeout_seconds * 1000)),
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
            timeout_seconds=settings.llm_timeout_seconds,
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
    ) -> tuple[Any, int, int]:
        """Call Gemini async API with per-attempt timeout and exponential backoff + jitter."""
        started = time.perf_counter()
        retries = 0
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
                if not _is_retryable_exception(exc) or retries >= self.max_retries:
                    raise
                retries += 1
                delay = self.base_backoff_seconds * (2 ** (retries - 1))
                jitter = random.uniform(0.0, self.backoff_jitter_ratio * delay)
                await asyncio.sleep(delay + jitter)

    async def classify_triage(
        self,
        *,
        system_prompt: str,
        user_message: str,
        is_authenticated: bool,
        thinking_level: ThinkingLevel = "MINIMAL",
    ) -> TriageResponse:
        """Route inbound customer turn using lightweight triage_model."""
        auth_label = (
            "AUTHENTICATED_CUSTOMER" if is_authenticated else "GUEST_UNAUTHENTICATED"
        )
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

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, TriageDecision):
            decision = parsed
        else:
            raw_text, _, _ = _parse_model_parts(response)
            decision = TriageDecision.model_validate_json(raw_text)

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
        """Run one reasoning/tool step on agent_model (omits temperature/top_p/top_k)."""
        if thinking_level == "MINIMAL":
            raise ValueError(
                "gemini-4-hydrogen does not support thinking_level='MINIMAL'."
            )

        # Gemini 4 hygiene: omit temperature, top_p, top_k; steer via thinking_level
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=_to_genai_tools(tool_schemas),
            thinking_config=genai_types.ThinkingConfig(thinking_level=thinking_level),
        )
        response, elapsed_ms, retries = await self._call_with_backoff(
            model=self.agent_model,
            contents=_to_genai_contents(messages),
            config=config,
        )
        text, tool_calls, finish_reason = _parse_model_parts(response)
        return LLMResponse(
            model=self.agent_model,
            thinking_level=thinking_level,
            text=text,
            tool_calls=tool_calls,
            usage=_extract_usage(response),
            finish_reason=finish_reason,
            latency_ms=elapsed_ms,
            retry_count=retries,
        )