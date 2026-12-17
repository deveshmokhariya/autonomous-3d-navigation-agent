"""OpenAI-compatible HTTP chat/tool-calling client using stdlib urllib."""

from __future__ import annotations

from collections.abc import Callable
import json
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
)


def _serialize_openai_message(msg: ChatMessage) -> dict[str, Any]:
    """Convert normalized ChatMessage to OpenAI Chat Completions JSON format."""
    if msg.role in ("system", "user"):
        return {"role": msg.role, "content": msg.content or ""}

    if msg.role == "assistant":
        payload: dict[str, Any] = {"role": "assistant"}
        if msg.content is not None:
            payload["content"] = msg.content
        elif not msg.tool_calls:
            payload["content"] = ""
        if msg.tool_calls:
            serialized_calls: list[dict[str, Any]] = []
            for tc in msg.tool_calls:
                tc_payload: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                if tc.extra_content is not None:
                    tc_payload["extra_content"] = tc.extra_content
                serialized_calls.append(tc_payload)
            payload["tool_calls"] = serialized_calls
        if msg.extra_content is not None:
            payload["extra_content"] = msg.extra_content
        return payload

    return {
        "role": "tool",
        "tool_call_id": msg.tool_call_id or "",
        "content": msg.content or "",
    }


def _extract_content_text(raw_content: Any) -> str | None:
    """Extract string text from an OpenAI message content field."""
    if raw_content is None:
        return None
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_part = item.get("text")
                if isinstance(text_part, str):
                    parts.append(text_part)
        return "".join(parts) if parts else None
    raise _RetryableLLMError(
        f"Unexpected OpenAI message content type: {type(raw_content).__name__}."
    )


class OpenAICompatibleClient(BaseLLMClient):
    """Native tool-calling client for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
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
        # Strip only trailing slashes and append /chat/completions; never inject /v1.
        self.endpoint_url = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self._api_key = api_key
        self._opener = opener

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleClient(endpoint_url={self.endpoint_url!r}, "
            f"model={self.model!r})"
        )

    def _chat_once(
        self,
        messages: tuple[ChatMessage, ...],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_serialize_openai_message(msg) for msg in messages],
        }
        if tools:
            payload["tools"] = [tool.to_openai_tool() for tool in tools]
            payload["tool_choice"] = "auto"

        headers = {"Authorization": f"Bearer {self._api_key}"}
        data = post_json(
            self.endpoint_url,
            payload,
            headers=headers,
            timeout_s=self.timeout_s,
            opener=self._opener,
        )
        return self._parse_response(data)

    def _parse_response(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise _RetryableLLMError("OpenAI-compatible response missing choices.")

        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise _RetryableLLMError("OpenAI-compatible choice missing message object.")

        message = first["message"]
        text = _extract_content_text(message.get("content"))

        raw_calls = message.get("tool_calls")
        tool_calls: list[ToolCall] = []
        if raw_calls is not None:
            if not isinstance(raw_calls, list):
                raise _RetryableLLMError("OpenAI-compatible tool_calls must be a list.")
            for idx, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    raise _RetryableLLMError("Tool call entry must be an object.")
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    raise _RetryableLLMError("Tool call missing function object.")
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise _RetryableLLMError("Tool call missing valid function name.")
                arguments = parse_tool_arguments(fn.get("arguments"), name)
                call_id = tc.get("id")
                clean_id = (
                    call_id.strip()
                    if isinstance(call_id, str) and call_id.strip()
                    else f"call_{idx}"
                )
                extra_tc = tc.get("extra_content")
                tool_calls.append(
                    ToolCall(
                        id=clean_id,
                        name=name,
                        arguments=arguments,
                        extra_content=dict(extra_tc) if isinstance(extra_tc, dict) else None,
                    )
                )

        model_name = data.get("model")
        extra_msg = message.get("extra_content")
        return LLMResponse(
            text=text,
            tool_calls=tuple(tool_calls),
            model=model_name if isinstance(model_name, str) else self.model,
            extra_content=dict(extra_msg) if isinstance(extra_msg, dict) else None,
        )
