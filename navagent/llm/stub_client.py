"""Offline deterministic stub LLM provider for automated and subprocess testing."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
import re
from typing import Any

from navagent.llm.base import (
    BaseLLMClient,
    ChatMessage,
    LLMResponse,
    ToolCall,
    ToolSpec,
    _RetryableLLMError,
    parse_tool_arguments,
)

StubTurn = (
    LLMResponse
    | dict[str, Any]
    | Exception
    | Callable[
        [tuple[ChatMessage, ...], tuple[ToolSpec, ...]],
        LLMResponse | dict[str, Any],
    ]
)

_CASE_REQ_RE = re.compile(
    r"\buse\s+case\s+([A-Za-z0-9_\-]+)(?:\s+obstacles)?\b",
    re.IGNORECASE,
)
_ALT_REQ_RE = re.compile(
    r"(?:limit\s+altitude\s+to|max(?:imum)?\s+altitude(?:\s+of)?)\s+([-+]?\d+(?:\.\d+)?)\s*m?\b",
    re.IGNORECASE,
)
_DIST_REQ_RE = re.compile(
    r"(?:limit\s+distance\s+to|max(?:imum)?\s+distance(?:\s+of)?)\s+([-+]?\d+(?:\.\d+)?)\s*m?\b",
    re.IGNORECASE,
)
_CLR_REQ_RE = re.compile(
    r"(?:min(?:imum)?\s+clearance(?:\s+of|\s+to)?|clearance(?:\s+of|\s+to)?)\s+([-+]?\d+(?:\.\d+)?)\s*m?\b",
    re.IGNORECASE,
)
_PREF_CLEARANCE_RE = re.compile(
    r"\b(?:greatest|highest|max(?:imum)?)\s+clearance\b",
    re.IGNORECASE,
)
_PREF_SHORTEST_RE = re.compile(r"\bshortest\b", re.IGNORECASE)


def _extract_initial_context(messages: tuple[ChatMessage, ...]) -> dict[str, Any]:
    """Extract JSON task state from the opening user prompt."""
    for msg in messages:
        if msg.role == "user" and msg.content and "{" in msg.content:
            idx = msg.content.find("{")
            try:
                decoded = json.loads(msg.content[idx:])
                if isinstance(decoded, dict):
                    return decoded
            except json.JSONDecodeError:
                continue
    return {}


def _parse_constraint_updates(request: str, current_pref: str) -> dict[str, Any]:
    """Generically extract constraint overrides from natural-language request text."""
    updates: dict[str, Any] = {}
    case_match = _CASE_REQ_RE.search(request)
    if case_match:
        updates["use_case_obstacles"] = f"Case {case_match.group(1)}"
    alt_match = _ALT_REQ_RE.search(request)
    if alt_match:
        updates["max_altitude"] = float(alt_match.group(1))
    dist_match = _DIST_REQ_RE.search(request)
    if dist_match:
        updates["max_distance"] = float(dist_match.group(1))
    clr_match = _CLR_REQ_RE.search(request)
    if clr_match:
        updates["clearance"] = float(clr_match.group(1))
    if _PREF_CLEARANCE_RE.search(request) and current_pref != "clearance":
        updates["preference"] = "clearance"
    elif _PREF_SHORTEST_RE.search(request) and current_pref != "shortest":
        updates["preference"] = "shortest"
    return updates


class StubLLMClient(BaseLLMClient):
    """Offline LLM client supporting scripted test sequences and generic tool-selection policy."""

    def __init__(
        self,
        responses: Iterable[StubTurn] | None = None,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.0,
        sleep_fn: Callable[[float], None] | None = None,
        retry_callback: Callable[[int, str], None] | None = None,
    ) -> None:
        super().__init__(
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            sleep_fn=(lambda _: None) if sleep_fn is None else sleep_fn,
            retry_callback=retry_callback,
        )
        self._auto_policy = responses is None
        self._queue: list[StubTurn] = [] if responses is None else list(responses)
        self.calls: list[tuple[tuple[ChatMessage, ...], tuple[ToolSpec, ...]]] = []

    def _parse_stub_dict(self, payload: dict[str, Any]) -> LLMResponse:
        """Convert raw scripted dict (supports malformed tool-call args) to LLMResponse."""
        raw_calls = payload.get("tool_calls", ())
        if not isinstance(raw_calls, (list, tuple)):
            raise _RetryableLLMError("Stub tool_calls must be a list.")

        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, dict):
                raise _RetryableLLMError("Stub tool call entry must be an object.")
            fn = tc.get("function", tc)
            if not isinstance(fn, dict):
                raise _RetryableLLMError("Stub tool call function must be an object.")
            name = fn.get("name")
            if not isinstance(name, str):
                raise _RetryableLLMError("Stub tool call missing string name.")
            args = parse_tool_arguments(fn.get("arguments", {}), name)
            call_id = str(tc.get("id", f"stub_call_{idx}"))
            parsed_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        text = payload.get("text", payload.get("content"))
        if text is not None and not isinstance(text, str):
            raise _RetryableLLMError("Stub reply content/text must be a string or None.")
        return LLMResponse(text=text, tool_calls=tuple(parsed_calls), model="stub")

    def _default_policy_turn(self, messages: tuple[ChatMessage, ...]) -> LLMResponse:
        """Generic offline tool-selection policy driven strictly by messages and tool outputs."""
        ctx = _extract_initial_context(messages)
        request = str(ctx.get("request", ""))
        active_pref = str(
            ctx.get("active_constraints", {}).get("preference", "shortest")
        )
        obstacles = ctx.get("active_constraints", {}).get("obstacle_ids", [])
        has_obstacles = bool(obstacles)

        has_updated = False
        has_checked_feasibility = False
        checked_since_gen = False
        last_gen_accepted = -1
        infeasible_proven = False
        infeasible_code = ""
        infeasible_reason = ""
        no_more_distinct = False
        attempts_used = int(ctx.get("attempts_used", 0))
        distinct_count = int(ctx.get("revalidated_valid_routes_count", 0))
        strategies_tried: list[str] = []
        ranked_routes: list[dict[str, Any]] = []
        need_replan_after_update = False

        for msg in messages:
            if msg.role != "tool" or not msg.content:
                continue
            try:
                out = json.loads(msg.content)
            except json.JSONDecodeError:
                continue
            if not isinstance(out, dict):
                continue
            if msg.name == "update_constraints" and out.get("ok"):
                has_updated = True
                need_replan_after_update = True
                checked_since_gen = False
                active_pref = str(out.get("preference", active_pref))
                distinct_count = int(out.get("distinct_valid_count", distinct_count))
                has_obstacles = bool(
                    out.get("constraints_applied", {}).get("obstacle_ids", [])
                )
            elif msg.name == "check_feasibility" and out.get("ok"):
                has_checked_feasibility = True
                checked_since_gen = True
                infeasible_proven = bool(out.get("infeasible_proven", False))
                infeasible_code = str(out.get("code", ""))
                infeasible_reason = str(out.get("reason", ""))
                no_more_distinct = bool(
                    out.get("no_more_distinct_routes_proven", False)
                )
                distinct_count = int(out.get("distinct_valid_count", distinct_count))
            elif msg.name == "generate_routes" and out.get("ok"):
                need_replan_after_update = False
                checked_since_gen = False
                last_gen_accepted = int(out.get("accepted_new", 0))
                attempts_used = int(out.get("attempt", attempts_used))
                distinct_count = int(out.get("distinct_valid_count", distinct_count))
                strat = out.get("strategy")
                if isinstance(strat, str):
                    strategies_tried.append(strat)
                if isinstance(out.get("ranked_routes"), list):
                    ranked_routes = out["ranked_routes"]
            elif msg.name == "get_state" and out.get("ok"):
                if isinstance(out.get("accepted_routes"), list):
                    ranked_routes = out["accepted_routes"]

        call_id = f"stub_call_{len(self.calls)}"

        if not has_updated:
            updates = _parse_constraint_updates(request, active_pref)
            if updates:
                return LLMResponse(
                    tool_calls=(
                        ToolCall(id=call_id, name="update_constraints", arguments=updates),
                    ),
                    model="stub",
                )

        if infeasible_proven:
            exp = (
                f"No valid route exists ({infeasible_code}): {infeasible_reason}"
                if infeasible_code and infeasible_reason
                else "No valid route exists; infeasibility was proven deterministically."
            )
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        id=call_id,
                        name="finish",
                        arguments={"explanation": exp},
                    ),
                ),
                model="stub",
            )

        if not has_checked_feasibility and attempts_used == 0:
            return LLMResponse(
                tool_calls=(ToolCall(id=call_id, name="check_feasibility", arguments={}),),
                model="stub",
            )

        if (
            1 <= distinct_count <= 2
            and last_gen_accepted == 0
            and not checked_since_gen
            and attempts_used >= 2
        ):
            return LLMResponse(
                tool_calls=(ToolCall(id=call_id, name="check_feasibility", arguments={}),),
                model="stub",
            )

        ready_to_finish = (
            (distinct_count >= 3 and not need_replan_after_update)
            or no_more_distinct
            or attempts_used >= 12
        )
        if ready_to_finish:
            if ranked_routes:
                r1 = ranked_routes[0]
                explanation = (
                    f"{r1['id']} is recommended ({active_pref}) among {len(ranked_routes)} "
                    f"distinct valid route(s): length {float(r1['length_m']):.3f} m with "
                    f"minimum clearance {float(r1['min_clearance_m']):.3f} m."
                )
            else:
                explanation = (
                    f"Search finished after {attempts_used} planning attempts with "
                    f"{distinct_count} valid route(s)."
                )
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        id=call_id,
                        name="finish",
                        arguments={"explanation": explanation},
                    ),
                ),
                model="stub",
            )

        if active_pref == "clearance":
            cycle = ["clearance", "avoid_routes", "side_detour", "finer_lattice"]
        else:
            if has_obstacles and attempts_used == 0 and "direct" not in strategies_tried:
                return LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id=call_id,
                            name="generate_routes",
                            arguments={"strategy": "direct"},
                        ),
                    ),
                    model="stub",
                )
            cycle = ["shortest", "avoid_routes", "side_detour", "finer_lattice"]

        next_strategy = next(
            (s for s in cycle if s not in strategies_tried),
            cycle[attempts_used % len(cycle)],
        )
        return LLMResponse(
            tool_calls=(
                ToolCall(
                    id=call_id,
                    name="generate_routes",
                    arguments={"strategy": next_strategy},
                ),
            ),
            model="stub",
        )

    def _chat_once(
        self,
        messages: tuple[ChatMessage, ...],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        self.calls.append((messages, tools))
        if self._auto_policy:
            return self._default_policy_turn(messages)

        if not self._queue:
            raise _RetryableLLMError("StubLLMClient has no remaining scripted responses.")

        step = self._queue.pop(0)
        if callable(step):
            step = step(messages, tools)

        if isinstance(step, Exception):
            if isinstance(step, (TimeoutError, ConnectionError, OSError)):
                raise _RetryableLLMError(str(step) or type(step).__name__) from step
            raise step
        if isinstance(step, LLMResponse):
            return step
        if isinstance(step, dict):
            return self._parse_stub_dict(step)
        raise _RetryableLLMError(f"Unsupported stub response type: {type(step).__name__}")
