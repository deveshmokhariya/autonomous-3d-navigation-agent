"""Local Ollama HTTP /api/chat native tool-calling client using stdlib urllib."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any
import urllib.request

from navagent.llm.base import (
    BaseLLMClient,
    ChatMessage,
    LLMResponse,
    ToolCall,
    ToolSpec,
    _RetryableLLMError,
    parse_tool_arguments,
    post_json,
    sanitize_error_text,
)


def _serialize_ollama_message(msg: ChatMessage) -> dict[str, Any]:
    """Convert normalized ChatMessage to Ollama /api/chat JSON format."""
    if msg.role in ("system", "user"):
        return {"role": msg.role, "content": msg.content or ""}

    if msg.role == "assistant":
        payload: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if msg.tool_calls:
            payload["tool_calls"] = [
                {
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]
        return payload

    payload = {
        "role": "tool",
        "content": msg.content or "",
    }
    if msg.name:
        payload["tool_name"] = msg.name
    return payload


class OllamaClient(BaseLLMClient):
    """Native tool-calling client for local Ollama /api/chat endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.25,
        opener: Callable[..., Any] = urllib.request.urlopen,
        sleep_fn: Callable[[float], None] = time.sleep,
        retry_callback: Callable[[int, str], None] | None = None,
    ) -> None:
        super().__init__(
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            sleep_fn=sleep_fn,
            retry_callback=retry_callback,
        )
        self.endpoint_url = f"{base_url.rstrip('/')}/api/chat"
        self.model = model
        self._opener = opener

    def __repr__(self) -> str:
        return (
            f"OllamaClient(endpoint_url={self.endpoint_url!r}, "
            f"model={self.model!r})"
        )

    def _chat_once(
        self,
        messages: tuple[ChatMessage, ...],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_serialize_ollama_message(msg) for msg in messages],
            "stream": False,
        }
        if tools:
            payload["tools"] = [tool.to_openai_tool() for tool in tools]

        data = post_json(
            self.endpoint_url,
            payload,
            timeout_s=self.timeout_s,
            opener=self._opener,
        )
        return self._parse_response(data)

    def _parse_response(self, data: dict[str, Any]) -> LLMResponse:
        if "error" in data and "message" not in data:
            raise _RetryableLLMError(
                f"Ollama error: {sanitize_error_text(str(data['error']))}"
            )

        message = data.get("message")
        if not isinstance(message, dict):
            raise _RetryableLLMError("Ollama response missing message object.")

        raw_content = message.get("content")
        if raw_content is not None and not isinstance(raw_content, str):
            raise _RetryableLLMError(
                f"Unexpected Ollama message content type: {type(raw_content).__name__}."
            )

        raw_calls = message.get("tool_calls")
        tool_calls: list[ToolCall] = []
        if raw_calls is not None:
            if not isinstance(raw_calls, list):
                raise _RetryableLLMError("Ollama tool_calls must be a list.")
            for idx, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    raise _RetryableLLMError("Ollama tool call entry must be an object.")
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    raise _RetryableLLMError("Ollama tool call missing function object.")
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise _RetryableLLMError("Ollama tool call missing valid function name.")
                arguments = parse_tool_arguments(fn.get("arguments"), name)
                call_id = tc.get("id")
                clean_id = (
                    call_id.strip()
                    if isinstance(call_id, str) and call_id.strip()
                    else f"ollama_call_{idx}"
                )
                tool_calls.append(ToolCall(id=clean_id, name=name, arguments=arguments))

        model_name = data.get("model")
        return LLMResponse(
            text=raw_content,
            tool_calls=tuple(tool_calls),
            model=model_name if isinstance(model_name, str) else self.model,
        )
