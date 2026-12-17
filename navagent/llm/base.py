"""Unified LLM chat/tool-calling interface, retry wrapper, and HTTP transport helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import http.client
import json
import re
import socket
import time
from typing import Any, Literal, Protocol
import urllib.error
import urllib.request

RoleName = Literal["system", "user", "assistant", "tool"]

_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_SECRET_PATTERN = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9_\-]+|AIza[0-9A-Za-z_\-]+)",
    re.IGNORECASE,
)


class LLMFailureError(Exception):
    """Raised when an LLM call fails after bounded retries or receives invalid config."""


class _RetryableLLMError(Exception):
    """Internal marker for transient transport errors or malformed LLM responses."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """JSON Schema specification of a deterministic tool exposed to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize to OpenAI/Ollama native function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Normalized tool invocation emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Normalized chat message supporting system, user, assistant, and tool roles."""

    role: RoleName
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized LLM output containing assistant text and/or validated tool calls."""

    text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    model: str | None = None
    extra_content: dict[str, Any] | None = None

    @property
    def has_tool_calls(self) -> bool:
        """Return True when the assistant requested at least one tool invocation."""
        return len(self.tool_calls) > 0


class LLMClient(Protocol):
    """Unified provider-agnostic LLM client interface."""

    def chat(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        tools: Sequence[ToolSpec | dict[str, Any]] = (),
    ) -> LLMResponse:
        """Send messages and tool schemas; return assistant text and/or tool calls."""
        ...


def sanitize_error_text(text: str) -> str:
    """Redact potential bearer tokens or API key patterns from error messages."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


def _reject_json_constant(token: str) -> Any:
    raise _RetryableLLMError(f"Invalid JSON numeric constant in tool arguments: {token!r}.")


def parse_tool_arguments(raw_args: Any, tool_name: str) -> dict[str, Any]:
    """Parse tool-call arguments into a dict; raise _RetryableLLMError if malformed."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        if not raw_args.strip():
            raise _RetryableLLMError(
                f"Empty JSON string for arguments of tool {tool_name!r}."
            )
        try:
            parsed = json.loads(raw_args, parse_constant=_reject_json_constant)
        except _RetryableLLMError:
            raise
        except json.JSONDecodeError as exc:
            raise _RetryableLLMError(
                f"Invalid JSON in tool-call arguments for {tool_name!r}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise _RetryableLLMError(
                f"Tool-call arguments for {tool_name!r} must decode to a JSON object."
            )
        return parsed
    raise _RetryableLLMError(
        f"Unsupported arguments type {type(raw_args).__name__} for tool {tool_name!r}."
    )


def normalize_tools(tools: Sequence[ToolSpec | dict[str, Any]]) -> tuple[ToolSpec, ...]:
    """Normalize ToolSpec instances or OpenAI/simple tool dicts into ToolSpec tuples."""
    normalized: list[ToolSpec] = []
    for item in tools:
        if isinstance(item, ToolSpec):
            normalized.append(item)
            continue
        if isinstance(item, dict):
            fn = item.get("function", item)
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise ValueError(f"Invalid tool specification: {item!r}")
            normalized.append(
                ToolSpec(
                    name=fn["name"],
                    description=str(fn.get("description", "")),
                    parameters=dict(fn.get("parameters", {"type": "object", "properties": {}})),
                )
            )
            continue
        raise TypeError(f"Unsupported tool spec type: {type(item).__name__}")
    return tuple(normalized)


def normalize_messages(
    messages: Sequence[ChatMessage | dict[str, Any]],
) -> tuple[ChatMessage, ...]:
    """Normalize ChatMessage objects or role/content dicts into ChatMessage tuples."""
    normalized: list[ChatMessage] = []
    for msg in messages:
        if isinstance(msg, ChatMessage):
            normalized.append(msg)
            continue
        if isinstance(msg, dict):
            role = msg.get("role")
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Invalid chat message role: {role!r}")
            raw_calls = msg.get("tool_calls", ())
            calls = tuple(
                tc
                if isinstance(tc, ToolCall)
                else ToolCall(
                    id=str(tc.get("id", f"call_{i}")),
                    name=str(tc["name"]),
                    arguments=dict(tc.get("arguments", {})),
                )
                for i, tc in enumerate(raw_calls)
            )
            normalized.append(
                ChatMessage(
                    role=role,
                    content=msg.get("content"),
                    tool_calls=calls,
                    tool_call_id=msg.get("tool_call_id"),
                    name=msg.get("name"),
                )
            )
            continue
        raise TypeError(f"Unsupported message type: {type(msg).__name__}")
    return tuple(normalized)


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Send an HTTP POST JSON request via stdlib urllib and return decoded JSON object."""
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    body_bytes = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body_bytes,
        headers=req_headers,
        method="POST",
    )

    try:
        with opener(request, timeout=timeout_s) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        err_msg = f"HTTP {exc.code} from LLM endpoint"
        try:
            err_body = exc.read()
            if err_body:
                err_text = sanitize_error_text(
                    err_body.decode("utf-8", errors="replace")[:200]
                )
                err_msg = f"{err_msg}: {err_text}"
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        if exc.code in _RETRYABLE_HTTP_CODES:
            raise _RetryableLLMError(err_msg) from exc
        raise LLMFailureError(err_msg) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise _RetryableLLMError("LLM request timed out.") from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        reason = sanitize_error_text(str(getattr(exc, "reason", exc)))
        raise _RetryableLLMError(
            f"LLM transport error ({type(exc).__name__}): {reason}"
        ) from exc

    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _RetryableLLMError(f"LLM endpoint returned invalid JSON: {exc}") from exc

    if not isinstance(decoded, dict):
        raise _RetryableLLMError("LLM endpoint response must be a JSON object.")
    return decoded


def validate_llm_response(
    response: LLMResponse,
    allowed_tool_names: set[str],
) -> LLMResponse:
    """Validate that an LLMResponse is non-empty and contains only known tool calls."""
    clean_text = (
        response.text.strip()
        if isinstance(response.text, str) and response.text.strip()
        else None
    )
    if clean_text is None and not response.tool_calls:
        raise _RetryableLLMError("LLM returned an empty reply.")

    for call in response.tool_calls:
        if not call.name or call.name not in allowed_tool_names:
            raise _RetryableLLMError(
                f"LLM requested unknown tool {call.name!r} "
                f"(allowed: {sorted(allowed_tool_names)})."
            )
        if not isinstance(call.arguments, dict):
            raise _RetryableLLMError(
                f"Arguments for tool {call.name!r} must be a dict."
            )

    return LLMResponse(
        text=clean_text,
        tool_calls=response.tool_calls,
        model=response.model,
        extra_content=response.extra_content,
    )


class BaseLLMClient(ABC):
    """Base LLM client implementing bounded retries, backoff, and response validation."""

    def __init__(
        self,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
        retry_callback: Callable[[int, str], None] | None = None,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}.")
        if not (0 <= max_retries <= 3):
            raise ValueError(f"max_retries must be between 0 and 3, got {max_retries}.")
        if backoff_base_s < 0.0:
            raise ValueError(f"backoff_base_s must be >= 0, got {backoff_base_s}.")

        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep_fn
        self._retry_callback = retry_callback

    @abstractmethod
    def _chat_once(
        self,
        messages: tuple[ChatMessage, ...],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        """Perform a single provider request and normalize the raw reply."""

    def chat(
        self,
        messages: Sequence[ChatMessage | dict[str, Any]],
        tools: Sequence[ToolSpec | dict[str, Any]] = (),
    ) -> LLMResponse:
        """Execute chat completion with bounded retries and strict reply validation."""
        norm_messages = normalize_messages(messages)
        norm_tools = normalize_tools(tools)
        allowed_names = {tool.name for tool in norm_tools}

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_response = self._chat_once(norm_messages, norm_tools)
                return validate_llm_response(raw_response, allowed_names)
            except _RetryableLLMError as exc:
                last_error = exc
                safe_msg = sanitize_error_text(str(exc))
                if attempt >= self.max_retries:
                    raise LLMFailureError(
                        f"LLM request failed after {self.max_retries} retries: {safe_msg}"
                    ) from exc
                if self._retry_callback is not None:
                    self._retry_callback(attempt + 1, safe_msg)
                delay = self.backoff_base_s * (2**attempt)
                if delay > 0.0:
                    self._sleep(delay)
            except LLMFailureError:
                raise

        raise LLMFailureError(f"LLM request failed: {last_error}")
