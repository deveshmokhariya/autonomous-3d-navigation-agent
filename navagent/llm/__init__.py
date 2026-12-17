"""LLM provider factory and normalized chat/tool-calling exports."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import time
from typing import Any
import urllib.request

from navagent.config import LLMConfig, LLMConfigError
from navagent.llm.base import (
    BaseLLMClient,
    ChatMessage,
    LLMClient,
    LLMFailureError,
    LLMResponse,
    ToolCall,
    ToolSpec,
)
from navagent.llm.ollama_client import OllamaClient
from navagent.llm.openai_client import OpenAICompatibleClient
from navagent.llm.stub_client import StubLLMClient, StubTurn

__all__ = [
    "BaseLLMClient",
    "ChatMessage",
    "LLMClient",
    "LLMFailureError",
    "LLMResponse",
    "OllamaClient",
    "OpenAICompatibleClient",
    "StubLLMClient",
    "StubTurn",
    "ToolCall",
    "ToolSpec",
    "create_llm_client",
]


def create_llm_client(
    config: LLMConfig,
    *,
    stub_responses: Iterable[StubTurn] | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
    retry_callback: Callable[[int, str], None] | None = None,
) -> BaseLLMClient:
    """Instantiate the configured LLM provider without code changes."""
    if config.provider == "openai_compatible":
        return OpenAICompatibleClient(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries,
            backoff_base_s=config.backoff_base_s,
            opener=opener,
            sleep_fn=sleep_fn,
            retry_callback=retry_callback,
        )
    if config.provider == "ollama":
        return OllamaClient(
            base_url=config.ollama_base_url,
            model=config.ollama_model,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries,
            backoff_base_s=config.backoff_base_s,
            opener=opener,
            sleep_fn=sleep_fn,
            retry_callback=retry_callback,
        )
    if config.provider == "stub":
        return StubLLMClient(
            stub_responses,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries,
            backoff_base_s=config.backoff_base_s,
            sleep_fn=sleep_fn,
            retry_callback=retry_callback,
        )
    raise LLMConfigError(f"Unsupported LLM provider: {config.provider!r}")
