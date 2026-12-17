"""LLM-driven tool-calling navigation agent orchestrator."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import re
from typing import Any

from navagent.config import LLMConfigError, load_llm_config
from navagent.feasibility import decide_status
from navagent.llm import (
    ChatMessage,
    LLMClient,
    LLMFailureError,
    create_llm_client,
)
from navagent.llm.base import sanitize_error_text
from navagent.logger import EventLogger, default_log_path
from navagent.models import (
    Constraints,
    ErrorInfo,
    MalformedInputError,
    Route,
    StatusDecision,
)
from navagent.planner import generate_routes
from navagent.result import (
    PROJECT_ROOT,
    build_error_result,
    build_result_payload,
    round_routes_safely,
)
from navagent.scene import load_scene
from navagent.session import (
    SessionState,
    load_session,
    revalidate_routes,
    save_session,
)
from navagent.tools import (
    MAX_PLANNING_ATTEMPTS,
    MAX_TOOL_RETRIES,
    TOOL_SPECS,
    AgentState,
    ToolExecutor,
    ToolFailureError,
)

DEFAULT_MAX_LLM_TURNS: int = 24
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?=(?:m\b|[^A-Za-z0-9_.]|$))"
)

SYSTEM_PROMPT: str = """\
You are an autonomous 3D drone navigation agent.
You must solve the navigation request by calling the provided deterministic tools.
Never invent waypoint coordinates, path lengths, clearances, ranks, or feasibility statuses.

Tool usage guidelines:
1. If the user asks to change constraints (e.g., max_altitude, max_distance, clearance, preference,
   or "Use case X obstacles"), call update_constraints first, passing ONLY the changed items.
   Unmentioned constraints stay unchanged. Never silently clamp, negate, or substitute invalid
   numeric values requested by the user (e.g. negative clearance or max_distance <= 0); pass the
   requested values verbatim so deterministic validation handles invalid updates cleanly.
2. Call check_feasibility to verify if the scene is mathematically proven infeasible (especially
   if paths appear blocked or start/goal/distance constraints look tight). If infeasible_proven is true,
   call finish directly.
3. Call generate_routes(strategy, params) to find valid routes (up to 12 attempts total):
   - "direct": fast straight-line probe (surfaces direct blocking obstacles cleanly).
   - "shortest": 26-connected 3D lattice A* returning distinct shortest paths.
   - "avoid_routes": explores corridors at least 1.8 m away from already accepted routes.
   - "side_detour": routes around obstacles on side "+y", "-y", "+z", "-z", "+x", "-x", or "auto".
   - "clearance": binary searches the largest achievable obstacle clearance within max_distance
     (use when preference is "clearance").
   - "finer_lattice": uses higher lattice resolution for tight passages.
4. Keep calling strategies or check_feasibility until 3 distinct valid routes are found,
   infeasibility/completeness is proven, or the 12-attempt budget is exhausted.
5. Call finish(explanation) only after planning concludes, quoting only the exact computed
   length_m and min_clearance_m metrics returned by tools.
"""


def _build_initial_user_prompt(
    request: str,
    state: AgentState,
    *,
    session_loaded: bool,
    revalidated_rejected_count: int,
) -> str:
    """Summarize current task state for the LLM's opening turn."""
    payload = {
        "request": request,
        "scene_id": state.scene_id,
        "session_loaded": session_loaded,
        "active_constraints": {
            **state.constraints.to_applied_dict(),
            "bounds": state.constraints.bounds.to_dict(),
            "preference": state.constraints.preference,
        },
        "revalidated_valid_routes_count": len(state.valid_pool),
        "revalidated_rejected_routes_count": revalidated_rejected_count,
        "attempts_used": state.attempts,
        "max_attempts": state.max_attempts,
    }
    return (
        "Navigate the drone according to this request and initial state:\n"
        + json.dumps(payload, indent=2)
    )


def _allowed_state_numbers(
    constraints: Constraints,
    selected_routes: list[Route],
    rejected_routes: list[Route],
    attempts: int,
) -> list[float]:
    """Collect all deterministically computed or validated numbers allowed in explanation."""
    allowed: list[float] = [
        float(len(selected_routes)),
        float(len(rejected_routes)),
        float(attempts),
        float(MAX_PLANNING_ATTEMPTS),
        constraints.max_altitude,
        constraints.max_distance,
        constraints.clearance,
        float(len(constraints.obstacles)),
        *constraints.start.as_tuple(),
        *constraints.goal.as_tuple(),
        *constraints.bounds.min_point.as_tuple(),
        *constraints.bounds.max_point.as_tuple(),
    ]
    for obs in constraints.obstacles:
        allowed.extend(obs.min_point.as_tuple())
        allowed.extend(obs.max_point.as_tuple())
    for route in selected_routes:
        if route.length_m is not None:
            allowed.append(route.length_m)
        if route.min_clearance_m is not None:
            allowed.append(route.min_clearance_m)
        if route.rank is not None:
            allowed.append(float(route.rank))
        allowed.append(float(len(route.waypoints)))
        for wp in route.waypoints:
            allowed.extend(wp.as_tuple())
    return allowed


def _extract_numbers(text: str) -> list[float]:
    """Extract standalone numeric values from text while ignoring route/obstacle IDs."""
    values: list[float] = []
    for match in _NUMBER_TOKEN_RE.findall(text):
        try:
            values.append(float(match))
        except ValueError:
            continue
    return values


def _build_deterministic_explanation(
    decision: StatusDecision,
    constraints: Constraints,
    selected_routes: list[Route],
    rejected_routes: list[Route],
    attempts: int,
) -> str:
    """Generate a factual, schema-compliant explanation quoting computed metrics."""
    if decision.status == "ok":
        rec = selected_routes[0]
        assert rec.length_m is not None and rec.min_clearance_m is not None
        msg = (
            f"{rec.id} is recommended ({constraints.preference}) among "
            f"{len(selected_routes)} distinct valid routes: length {rec.length_m:.3f} m "
            f"with minimum clearance {rec.min_clearance_m:.3f} m "
            f"({attempts} planning attempt(s) used)."
        )
        if rejected_routes:
            msg += (
                f" {len(rejected_routes)} invalid candidate route(s) "
                f"were rejected during validation."
            )
        return msg

    if decision.status == "partial":
        assert decision.shortfall is not None
        rec = selected_routes[0]
        assert rec.length_m is not None and rec.min_clearance_m is not None
        return (
            f"Found {len(selected_routes)} distinct valid route(s); {rec.id} is "
            f"recommended with length {rec.length_m:.3f} m and minimum clearance "
            f"{rec.min_clearance_m:.3f} m ({decision.shortfall.code}: "
            f"{decision.shortfall.reason})."
        )

    if decision.status == "infeasible":
        assert decision.shortfall is not None
        return (
            f"No valid route exists ({decision.shortfall.code}): "
            f"{decision.shortfall.reason}"
        )

    if decision.status == "not_found":
        assert decision.shortfall is not None
        return (
            f"No valid route found after {attempts} of {MAX_PLANNING_ATTEMPTS} "
            f"planning attempts ({decision.shortfall.code}): "
            f"{decision.shortfall.reason}"
        )

    assert decision.error is not None
    return f"Navigation request failed ({decision.error.code}): {decision.error.message}"


def verify_or_build_explanation(
    raw_explanation: str | None,
    decision: StatusDecision,
    constraints: Constraints,
    selected_routes: list[Route],
    rejected_routes: list[Route],
    attempts: int,
) -> str:
    """Validate every number in LLM explanation against state; fall back to template on mismatch."""
    fallback = _build_deterministic_explanation(
        decision,
        constraints,
        selected_routes,
        rejected_routes,
        attempts,
    )
    if not raw_explanation or not raw_explanation.strip():
        return fallback

    extracted = _extract_numbers(raw_explanation)
    allowed = _allowed_state_numbers(
        constraints,
        selected_routes,
        rejected_routes,
        attempts,
    )
    for num in extracted:
        if not any(abs(num - ref) <= 1e-6 for ref in allowed):
            return fallback

    if selected_routes:
        rec = selected_routes[0]
        assert rec.length_m is not None and rec.min_clearance_m is not None
        quotes_length = any(abs(num - rec.length_m) <= 1e-6 for num in extracted)
        quotes_clearance = any(abs(num - rec.min_clearance_m) <= 1e-6 for num in extracted)
        if not (quotes_length and quotes_clearance):
            return fallback

    return raw_explanation.strip()


def run_agent(
    *,
    scene_path: str | Path,
    request: str,
    llm_client: LLMClient | None = None,
    session_path: str | Path | None = None,
    log_path: str | Path | None = None,
    max_llm_turns: int = DEFAULT_MAX_LLM_TURNS,
    planner_fn: Callable[..., list[Route]] = generate_routes,
    max_tool_retries: int = MAX_TOOL_RETRIES,
) -> dict[str, Any]:
    """Execute the LLM-driven navigation agent for one request and return a result dict."""
    if max_llm_turns < 1:
        raise ValueError(f"max_llm_turns must be >= 1, got {max_llm_turns}.")

    scene_file = Path(scene_path)
    fallback_scene_id = scene_file.stem or "unknown"
    default_log_dir = Path(
        os.environ.get("NAVAGENT_LOG_DIR") or (PROJECT_ROOT / "logs")
    )
    resolved_log_path = (
        Path(log_path)
        if log_path is not None
        else default_log_path(default_log_dir, fallback_scene_id)
    )
    logger = EventLogger(resolved_log_path)

    # 1. Validate inputs and load scene / session strictly.
    if not isinstance(request, str) or not request.strip():
        err = ErrorInfo(
            code="MALFORMED_INPUT",
            message="Request string must be non-empty.",
        )
        logger.log_final_status(
            status="error",
            scene_id=fallback_scene_id,
            recommended_route_id=None,
            attempts=0,
            routes_count=0,
            rejected_count=0,
            error=err.to_dict(),
        )
        return build_error_result(
            scene_id=fallback_scene_id,
            request=request if isinstance(request, str) else "",
            error=err,
        )

    try:
        loaded_scene = load_scene(scene_file)
        active_scene_id = loaded_scene.id
        prior_session = load_session(session_path) if session_path is not None else None
    except MalformedInputError as exc:
        err = ErrorInfo(code="MALFORMED_INPUT", message=str(exc))
        logger.log_request(
            scene_id=fallback_scene_id,
            request=request,
            session_loaded=False,
            constraints=None,
        )
        logger.log_final_status(
            status="error",
            scene_id=fallback_scene_id,
            recommended_route_id=None,
            attempts=0,
            routes_count=0,
            rejected_count=0,
            error=err.to_dict(),
        )
        return build_error_result(
            scene_id=fallback_scene_id,
            request=request,
            error=err,
        )

    if prior_session is not None:
        active_scene_id = prior_session.scene_id
        active_constraints = prior_session.constraints
        revalid_ok, revalid_rej = revalidate_routes(
            prior_session.cached_routes,
            active_constraints,
        )
        session_loaded = True
    else:
        active_constraints = loaded_scene.to_constraints()
        revalid_ok, revalid_rej = [], []
        session_loaded = False

    state = AgentState(
        scene_id=active_scene_id,
        base_scene_path=scene_file,
        constraints=active_constraints,
    )
    for r in revalid_ok:
        state.add_valid_route(r)
    for r in revalid_rej:
        state.add_rejected_route(r)

    logger.log_request(
        scene_id=state.scene_id,
        request=request,
        session_loaded=session_loaded,
        constraints=state.constraints.to_applied_dict(),
    )

    # 2. Initialize LLM client if not injected.
    provider_label = "injected"
    if llm_client is None:
        try:
            config = load_llm_config()
            provider_label = config.provider
            llm_client = create_llm_client(
                config,
                retry_callback=lambda retry_num, reason: logger.log_retry(
                    source="llm",
                    target=config.provider,
                    retry_number=retry_num,
                    reason=reason,
                ),
            )
        except (LLMConfigError, LLMFailureError) as exc:
            err = ErrorInfo(code="LLM_FAILURE", message=str(exc))
            logger.log_final_status(
                status="error",
                scene_id=state.scene_id,
                recommended_route_id=None,
                attempts=state.attempts,
                routes_count=0,
                rejected_count=len(state.rejected_pool),
                error=err.to_dict(),
            )
            return build_error_result(
                scene_id=state.scene_id,
                request=request,
                error=err,
                attempts=state.attempts,
            )

    executor = ToolExecutor(
        state,
        logger,
        planner_fn=planner_fn,
        max_tool_retries=max_tool_retries,
    )
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(
            role="user",
            content=_build_initial_user_prompt(
                request,
                state,
                session_loaded=session_loaded,
                revalidated_rejected_count=len(revalid_rej),
            ),
        ),
    ]

    # 3. Bounded LLM tool-calling loop.
    try:
        for turn in range(1, max_llm_turns + 1):
            response = llm_client.chat(messages, TOOL_SPECS)
            logger.log_llm_turn(
                turn=turn,
                provider=provider_label,
                assistant_text=response.text,
                tool_call_names=[tc.name for tc in response.tool_calls],
            )
            messages.append(
                ChatMessage(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                    extra_content=response.extra_content,
                )
            )

            if not response.has_tool_calls:
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "Please invoke a tool (update_constraints, check_feasibility, "
                            "generate_routes, get_state, or finish) to proceed."
                        ),
                    )
                )
                continue

            for call in response.tool_calls:
                tool_output = executor.execute(call.name, call.arguments)
                messages.append(
                    ChatMessage(
                        role="tool",
                        tool_call_id=call.id,
                        name=call.name,
                        content=json.dumps(tool_output),
                    )
                )
                if state.finished:
                    break
            if state.finished:
                break
    except MalformedInputError as exc:
        err = ErrorInfo(code="MALFORMED_INPUT", message=str(exc))
        logger.log_final_status(
            status="error",
            scene_id=state.scene_id,
            recommended_route_id=None,
            attempts=state.attempts,
            routes_count=0,
            rejected_count=len(state.rejected_pool),
            error=err.to_dict(),
        )
        return build_error_result(
            scene_id=state.scene_id,
            request=request,
            error=err,
            attempts=state.attempts,
        )
    except ToolFailureError as exc:
        err = ErrorInfo(code="TOOL_FAILURE", message=str(exc))
        logger.log_final_status(
            status="error",
            scene_id=state.scene_id,
            recommended_route_id=None,
            attempts=state.attempts,
            routes_count=0,
            rejected_count=len(state.rejected_pool),
            error=err.to_dict(),
        )
        return build_error_result(
            scene_id=state.scene_id,
            request=request,
            error=err,
            attempts=state.attempts,
        )
    except LLMFailureError as exc:
        err = ErrorInfo(code="LLM_FAILURE", message=str(exc))
        logger.log_final_status(
            status="error",
            scene_id=state.scene_id,
            recommended_route_id=None,
            attempts=state.attempts,
            routes_count=0,
            rejected_count=len(state.rejected_pool),
            error=err.to_dict(),
        )
        return build_error_result(
            scene_id=state.scene_id,
            request=request,
            error=err,
            attempts=state.attempts,
        )

    # 4. Deterministic ranking, safe 3-decimal rounding, status decision, and session write.
    selected_routes = state.selected_routes()
    decision = decide_status(
        state.constraints,
        selected_routes,
        state.attempts,
        max_attempts=state.max_attempts,
        proof=state.infeasibility_proof,
    )
    if decision.status in ("infeasible", "not_found"):
        selected_routes = []
    elif selected_routes:
        selected_routes = round_routes_safely(selected_routes, state.constraints)

    explanation = verify_or_build_explanation(
        state.raw_explanation,
        decision,
        state.constraints,
        selected_routes,
        state.rejected_pool,
        state.attempts,
    )
    summary = (
        f"Completed with status={decision.status}, routes={len(selected_routes)}, "
        f"attempts={state.attempts}/{state.max_attempts}"
        + (
            f", recommended={selected_routes[0].id}"
            if selected_routes
            else ""
        )
    )
    logger.log_decision_summary(
        summary=summary,
        status=decision.status,
        attempts=state.attempts,
        selected_count=len(selected_routes),
        shortfall_code=decision.shortfall.code if decision.shortfall else None,
    )

    result_dict = build_result_payload(
        scene_id=state.scene_id,
        request=request,
        constraints=state.constraints,
        selected_routes=selected_routes,
        rejected_routes=state.rejected_pool,
        decision=decision,
        attempts=state.attempts,
        explanation=explanation,
    )
    logger.log_final_status(
        status=decision.status,
        scene_id=state.scene_id,
        recommended_route_id=result_dict["recommended_route_id"],
        attempts=state.attempts,
        routes_count=len(selected_routes),
        rejected_count=len(state.rejected_pool),
        shortfall=result_dict.get("shortfall"),
    )

    if session_path is not None:
        new_history = (
            *(prior_session.history if prior_session is not None else ()),
            {
                "request": request,
                "scene_id": state.scene_id,
                "status": decision.status,
                "attempts": state.attempts,
            },
        )
        save_session(
            session_path,
            SessionState(
                scene_id=state.scene_id,
                constraints=state.constraints,
                cached_routes=tuple(state.valid_pool),
                history=new_history,
            ),
        )

    return result_dict
