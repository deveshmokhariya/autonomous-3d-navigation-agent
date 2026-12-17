"""Environment (.env) and LLM provider configuration loader."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Literal

LLMProviderName = Literal["openai_compatible", "ollama", "stub"]
VALID_LLM_PROVIDERS: tuple[str, ...] = ("openai_compatible", "ollama", "stub")

DEFAULT_OLLAMA_BASE_URL: str = "http://localhost:11434"
DEFAULT_TIMEOUT_S: float = 30.0
DEFAULT_MAX_RETRIES: int = 3
DEFAULT_BACKOFF_BASE_S: float = 0.25


class LLMConfigError(Exception):
    """Raised when LLM provider configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Validated provider configuration loaded strictly from environment variables."""

    provider: LLMProviderName
    base_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S

    def __post_init__(self) -> None:
        if self.provider not in VALID_LLM_PROVIDERS:
            raise LLMConfigError(
                f"Invalid LLM_PROVIDER={self.provider!r}. "
                f"Expected one of: {', '.join(VALID_LLM_PROVIDERS)}."
            )
        if self.timeout_s <= 0.0:
            raise LLMConfigError(f"LLM timeout must be > 0, got {self.timeout_s}.")
        if not (0 <= self.max_retries <= 3):
            raise LLMConfigError(
                f"max_retries must be between 0 and 3, got {self.max_retries}."
            )
        if self.backoff_base_s < 0.0:
            raise LLMConfigError(
                f"backoff_base_s must be >= 0, got {self.backoff_base_s}."
            )

    def to_safe_dict(self) -> dict[str, object]:
        """Return non-sensitive configuration fields safe for diagnostics or logs."""
        return {
            "provider": self.provider,
            "base_url": self.base_url if self.provider == "openai_compatible" else "",
            "model": self.model if self.provider == "openai_compatible" else self.ollama_model,
            "ollama_base_url": self.ollama_base_url if self.provider == "ollama" else "",
            "api_key_set": bool(self.api_key),
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
        }


def _strip_quotes(raw_value: str) -> str:
    """Strip matching surrounding single or double quotes from a .env value."""
    val = raw_value.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1]
    if "#" in val:
        # Remove inline comment on unquoted value when preceded by whitespace.
        for idx, ch in enumerate(val):
            if ch == "#" and idx > 0 and val[idx - 1].isspace():
                return val[:idx].strip()
    return val


def parse_dotenv(env_path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a .env file without modifying os.environ."""
    path = Path(env_path)
    if not path.is_file():
        return {}

    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            continue
        parsed[clean_key] = _strip_quotes(raw_val)
    return parsed


def load_dotenv(env_path: str | Path | None = None) -> dict[str, str]:
    """Load variables from .env into os.environ without overriding existing env vars."""
    target = (
        Path(env_path)
        if env_path is not None
        else Path(__file__).resolve().parent.parent / ".env"
    )
    loaded = parse_dotenv(target)
    applied: dict[str, str] = {}
    for key, val in loaded.items():
        if key not in os.environ:
            os.environ[key] = val
            applied[key] = val
    return applied


def _merged_env(
    env_path: str | Path | None,
    environ: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge .env file values underneath an existing environment mapping."""
    base_env = dict(os.environ) if environ is None else dict(environ)
    target = (
        Path(env_path)
        if env_path is not None
        else Path(__file__).resolve().parent.parent / ".env"
    )
    for key, val in parse_dotenv(target).items():
        if key not in base_env:
            base_env[key] = val
    return base_env


def _require_non_empty(env: Mapping[str, str], name: str, provider: str) -> str:
    """Require a non-empty environment variable for the selected provider."""
    val = env.get(name, "").strip()
    if not val:
        raise LLMConfigError(
            f"Missing required environment variable {name} for LLM_PROVIDER={provider!r}."
        )
    return val


def load_llm_config(
    *,
    env_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
) -> LLMConfig:
    """Load and validate LLM configuration strictly from environment / .env."""
    env = _merged_env(env_path, environ)
    raw_provider = env.get("LLM_PROVIDER", "").strip()
    if not raw_provider:
        raise LLMConfigError(
            "LLM_PROVIDER is not set. Set LLM_PROVIDER to 'openai_compatible', 'ollama', or 'stub'."
        )
    if raw_provider not in VALID_LLM_PROVIDERS:
        raise LLMConfigError(
            f"Invalid LLM_PROVIDER={raw_provider!r}. "
            f"Expected one of: {', '.join(VALID_LLM_PROVIDERS)}."
        )

    if raw_provider == "openai_compatible":
        base_url = _require_non_empty(env, "LLM_BASE_URL", raw_provider)
        model = _require_non_empty(env, "LLM_MODEL", raw_provider)
        api_key = _require_non_empty(env, "LLM_API_KEY", raw_provider)
        return LLMConfig(
            provider="openai_compatible",
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
        )

    if raw_provider == "ollama":
        ollama_base_url = env.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL
        ollama_model = _require_non_empty(env, "OLLAMA_MODEL", raw_provider)
        return LLMConfig(
            provider="ollama",
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
        )

    return LLMConfig(
        provider="stub",
        timeout_s=timeout_s,
        max_retries=max_retries,
        backoff_base_s=backoff_base_s,
    )
