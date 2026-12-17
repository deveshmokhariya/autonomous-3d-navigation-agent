"""Structured JSON Lines event logger for agent turns, tools, validation, and retries."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from navagent.llm.base import sanitize_error_text

_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {"api_key", "authorization", "headers", "token", "secret", "password"}
)


def _sanitize_value(value: Any) -> Any:
    """Recursively sanitize values so API keys, tokens, and headers are never logged."""
    if isinstance(value, str):
        return sanitize_error_text(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _SENSITIVE_KEYS:
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = _sanitize_value(v)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    return value


def default_log_path(log_dir: str | Path = "logs", scene_id: str = "run") -> Path:
    """Create a unique UTC-timestamped .jsonl log path inside log_dir."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in scene_id) or "run"
    return Path(log_dir) / f"{stamp}_{safe_id}_{os.getpid()}.jsonl"


class EventLogger:
    """Writes one compact JSON line per navigation agent event."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path: Path | None = Path(log_path) if log_path is not None else None
        self.events: list[dict[str, Any]] = []
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event_type: str, **fields: Any) -> dict[str, Any]:
        """Record an event in memory and append one JSON line to log_path if set."""
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
        }
        for key, val in fields.items():
            if key.lower() in _SENSITIVE_KEYS:
                record[key] = "[REDACTED]"
            else:
                record[key] = _sanitize_value(val)

        self.events.append(record)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        return record

    def log_request(
        self,
        *,
        scene_id: str,
        request: str,
        session_loaded: bool,
        constraints: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Log incoming user request and initial constraint state."""
        return self.log(
            "request",
            scene_id=scene_id,
            request=request,
            session_loaded=session_loaded,
            constraints=constraints,
        )

    def log_llm_turn(
        self,
        *,
        turn: int,
        provider: str,
        assistant_text: str | None,
        tool_call_names: list[str],
    ) -> dict[str, Any]:
        """Log a completed LLM response turn."""
        return self.log(
            "llm_turn",
            turn=turn,
            provider=provider,
            assistant_text=assistant_text,
            tool_calls=tool_call_names,
        )

    def log_tool_call(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        attempt_before: int,
    ) -> dict[str, Any]:
        """Log a deterministic tool invocation and its sanitized arguments."""
        return self.log(
            "tool_call",
            tool_name=tool_name,
            arguments=arguments,
            attempt_before=attempt_before,
        )

    def log_validation_outcome(
        self,
        *,
        attempt: int,
        candidate_index: int,
        strategy: str | None,
        is_valid: bool,
        checks: dict[str, bool],
        length_m: float | None,
        min_clearance_m: float | None,
        reasons: list[str],
    ) -> dict[str, Any]:
        """Log deterministic validation result for one candidate route."""
        return self.log(
            "validation_outcome",
            attempt=attempt,
            candidate_index=candidate_index,
            strategy=strategy,
            is_valid=is_valid,
            checks=checks,
            length_m=length_m,
            min_clearance_m=min_clearance_m,
            reasons=reasons,
        )

    def log_rejection(
        self,
        *,
        candidate_id: str,
        failed_checks: list[str],
        reasons: list[str],
    ) -> dict[str, Any]:
        """Log a rejected candidate route."""
        return self.log(
            "rejection",
            candidate_id=candidate_id,
            failed_checks=failed_checks,
            reasons=reasons,
        )

    def log_retry(
        self,
        *,
        source: str,
        target: str,
        retry_number: int,
        reason: str,
    ) -> dict[str, Any]:
        """Log a retry for a failed LLM call, tool call, or planning strategy."""
        return self.log(
            "retry",
            source=source,
            target=target,
            retry_number=retry_number,
            reason=reason,
        )

    def log_decision_summary(
        self,
        *,
        summary: str,
        status: str,
        attempts: int,
        selected_count: int,
        shortfall_code: str | None = None,
    ) -> dict[str, Any]:
        """Log a concise deterministic decision summary before finalizing."""
        return self.log(
            "decision_summary",
            summary=summary,
            status=status,
            attempts=attempts,
            selected_count=selected_count,
            shortfall_code=shortfall_code,
        )

    def log_final_status(
        self,
        *,
        status: str,
        scene_id: str,
        recommended_route_id: str | None,
        attempts: int,
        routes_count: int,
        rejected_count: int,
        shortfall: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Log final run outcome."""
        return self.log(
            "final_status",
            status=status,
            scene_id=scene_id,
            recommended_route_id=recommended_route_id,
            attempts=attempts,
            routes_count=routes_count,
            rejected_count=rejected_count,
            shortfall=shortfall,
            error=error,
        )
