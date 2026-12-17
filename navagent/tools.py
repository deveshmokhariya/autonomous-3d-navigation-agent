"""Strict tool schemas, execution wrappers, attempt limits, and bounded tool retries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from navagent.feasibility import (
    InfeasibilityProof,
    decide_status,
    prove_infeasibility,
    prove_no_more_distinct_routes,
)
from navagent.llm.base import ToolSpec, sanitize_error_text
from navagent.logger import EventLogger
from navagent.models import (
    Box,
    Constraints,
    MalformedInputError,
    Point,
    Route,
    validate_finite_number,
)
from navagent.planner import generate_routes
from navagent.ranking import select_top_distinct_routes
from navagent.session import load_case_scene, revalidate_routes
from navagent.validator import evaluate_route

MAX_PLANNING_ATTEMPTS: int = 12
MAX_TOOL_RETRIES: int = 3

_POINT_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}

_OBSTACLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["id", "min", "max"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "min": _POINT_SCHEMA,
        "max": _POINT_SCHEMA,
    },
}

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="update_constraints",
        description=(
            "Modify active navigation constraints while retaining all unchanged "
            "constraints. Use use_case_obstacles to replace only the obstacle set "
            "from another case file in the scene directory (e.g. 'Case B')."
        ),
        parameters={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "preference": {"type": "string", "enum": ["shortest", "clearance"]},
                "max_altitude": {"type": "number"},
                "max_distance": {"type": "number", "exclusiveMinimum": 0},
                "clearance": {"type": "number", "minimum": 0},
                "use_case_obstacles": {"type": "string", "minLength": 1},
                "add_obstacles": {"type": "array", "items": _OBSTACLE_SCHEMA},
                "remove_obstacle_ids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                },
            },
        },
    ),
    ToolSpec(
        name="check_feasibility",
        description=(
            "Run sound deterministic infeasibility proofs on the current constraints. "
            "Returns whether infeasibility is mathematically proven."
        ),
        parameters={
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    ),
    ToolSpec(
        name="generate_routes",
        description=(
            "Generate candidate routes deterministically using a strategy and validate "
            "every candidate. Counts as 1 planning attempt out of the 12-attempt budget."
        ),
        parameters={
            "type": "object",
            "required": ["strategy"],
            "additionalProperties": False,
            "properties": {
                "strategy": {
                    "type": "string",
                    "enum": [
                        "shortest",
                        "direct",
                        "avoid_routes",
                        "side_detour",
                        "clearance",
                        "finer_lattice",
                    ],
                },
                "params": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "avoid_radius_m": {"type": "number", "exclusiveMinimum": 0},
                        "side": {
                            "type": "string",
                            "enum": ["+x", "-x", "+y", "-y", "+z", "-z", "auto"],
                        },
                        "min_clearance": {"type": "number", "minimum": 0},
                        "finer_lattice": {"type": "boolean"},
                        "max_candidates": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 6,
                        },
                    },
                },
            },
        },
    ),
    ToolSpec(
        name="get_state",
        description=(
            "Inspect current active constraints, planning attempts used, accepted "
            "distinct routes with computed metrics, and rejected candidates."
        ),
        parameters={
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    ),
    ToolSpec(
        name="finish",
        description=(
            "Conclude planning and submit a concise explanation quoting computed "
            "metrics. Refused if fewer than 3 distinct valid routes exist while "
            "attempts remain and no sound proof of infeasibility/completeness exists."
        ),
        parameters={
            "type": "object",
            "required": ["explanation"],
            "additionalProperties": False,
            "properties": {
                "explanation": {"type": "string", "minLength": 1},
            },
        },
    ),
)

_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    spec.name: spec.parameters for spec in TOOL_SPECS
}


class ToolFailureError(Exception):
    """Raised when a deterministic tool call fails beyond bounded retries."""


@dataclass
class AgentState:
    """Mutable deterministic task state maintained across LLM tool calls for one request."""

    scene_id: str
    base_scene_path: Path
    constraints: Constraints
    attempts: int = 0
    max_attempts: int = MAX_PLANNING_ATTEMPTS
    valid_pool: list[Route] = field(default_factory=list)
    rejected_pool: list[Route] = field(default_factory=list)
    infeasibility_proof: InfeasibilityProof | None = None
    constraints_modified: bool = False
    replanned_since_update: bool = False
    finished: bool = False
    raw_explanation: str | None = None

    def selected_routes(self) -> list[Route]:
        """Return up to 3 deterministically ranked distinct valid routes."""
        return select_top_distinct_routes(
            self.valid_pool,
            self.constraints.preference,
            max_routes=3,
        )

    def add_valid_route(self, route: Route) -> bool:
        """Add an evaluated valid route if its waypoints are not already stored."""
        if not route.is_validated_valid:
            return False
        key = tuple(wp.as_tuple() for wp in route.waypoints)
        existing_keys = {tuple(wp.as_tuple() for wp in r.waypoints) for r in self.valid_pool}
        if key in existing_keys:
            return False
        self.valid_pool.append(route)
        return True

    def add_rejected_route(self, route: Route) -> bool:
        """Store an evaluated invalid route with failed_checks if schema-eligible."""
        if route.validation is None or route.validation.is_valid:
            return False
        if not route.validation.failed_checks:
            return False
        if not (2 <= len(route.waypoints) <= 30):
            return False
        key = tuple(wp.as_tuple() for wp in route.waypoints)
        existing_keys = {
            tuple(wp.as_tuple() for wp in r.waypoints) for r in self.rejected_pool
        }
        if key in existing_keys:
            return False
        next_id = f"X{len(self.rejected_pool) + 1}"
        self.rejected_pool.append(
            Route(
                waypoints=route.waypoints,
                id=next_id,
                length_m=route.length_m,
                min_clearance_m=route.min_clearance_m,
                validation=route.validation,
                strategy=route.strategy,
            )
        )
        return True


def _parse_point_list(raw: list[Any], name: str) -> Point:
    """Validate finite non-bool 3D coordinates from tool arguments."""
    if len(raw) != 3:
        raise ValueError(f"{name} must contain 3 values.")
    return Point(
        validate_finite_number(raw[0], f"{name}[0]"),
        validate_finite_number(raw[1], f"{name}[1]"),
        validate_finite_number(raw[2], f"{name}[2]"),
    )


class ToolExecutor:
    """Validates tool arguments, enforces attempt/retry budgets, and executes tools."""

    def __init__(
        self,
        state: AgentState,
        logger: EventLogger,
        *,
        planner_fn: Callable[..., list[Route]] = generate_routes,
        max_tool_retries: int = MAX_TOOL_RETRIES,
    ) -> None:
        if not (0 <= max_tool_retries <= MAX_TOOL_RETRIES):
            raise ValueError(
                f"max_tool_retries must be between 0 and {MAX_TOOL_RETRIES}."
            )
        self.state = state
        self.logger = logger
        self._planner_fn = planner_fn
        self._max_tool_retries = max_tool_retries

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate schema and execute a named tool with bounded retries."""
        schema = _TOOL_SCHEMAS.get(tool_name)
        if schema is None:
            return {"ok": False, "error": f"Unknown tool: {tool_name!r}."}

        self.logger.log_tool_call(
            tool_name=tool_name,
            arguments=arguments,
            attempt_before=self.state.attempts,
        )

        try:
            jsonschema.validate(instance=arguments, schema=schema)
        except jsonschema.ValidationError as exc:
            return {
                "ok": False,
                "error": f"Invalid arguments for {tool_name}: {exc.message}",
            }

        handler = {
            "update_constraints": self._run_update_constraints,
            "check_feasibility": self._run_check_feasibility,
            "generate_routes": self._run_generate_routes,
            "get_state": self._run_get_state,
            "finish": self._run_finish,
        }[tool_name]

        for retry_idx in range(self._max_tool_retries + 1):
            try:
                return handler(arguments)
            except MalformedInputError:
                raise
            except Exception as exc:
                safe_reason = sanitize_error_text(str(exc)) or type(exc).__name__
                if retry_idx >= self._max_tool_retries:
                    raise ToolFailureError(
                        f"Tool {tool_name!r} failed after {self._max_tool_retries} retries: {safe_reason}"
                    ) from exc
                self.logger.log_retry(
                    source="tool",
                    target=tool_name,
                    retry_number=retry_idx + 1,
                    reason=safe_reason,
                )
        raise ToolFailureError(f"Tool {tool_name!r} failed unexpectedly.")

    def _run_update_constraints(self, args: dict[str, Any]) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        new_scene_id = self.state.scene_id
        current_obstacles = list(self.state.constraints.obstacles)

        if "use_case_obstacles" in args:
            other_scene = load_case_scene(
                args["use_case_obstacles"],
                self.state.base_scene_path,
            )
            current_obstacles = list(other_scene.obstacles)
            new_scene_id = other_scene.id

        if "remove_obstacle_ids" in args:
            remove_set = set(args["remove_obstacle_ids"])
            current_obstacles = [
                obs for obs in current_obstacles if obs.id not in remove_set
            ]

        if "add_obstacles" in args:
            for idx, raw_obs in enumerate(args["add_obstacles"]):
                obs_box = Box(
                    min_point=_parse_point_list(raw_obs["min"], f"add_obstacles[{idx}].min"),
                    max_point=_parse_point_list(raw_obs["max"], f"add_obstacles[{idx}].max"),
                    id=raw_obs["id"].strip(),
                )
                current_obstacles.append(obs_box)

        if (
            "use_case_obstacles" in args
            or "remove_obstacle_ids" in args
            or "add_obstacles" in args
        ):
            updates["obstacles"] = tuple(current_obstacles)

        if "preference" in args:
            updates["preference"] = args["preference"]
        if "max_altitude" in args:
            updates["max_altitude"] = validate_finite_number(
                args["max_altitude"], "max_altitude"
            )
        if "max_distance" in args:
            updates["max_distance"] = validate_finite_number(
                args["max_distance"], "max_distance"
            )
        if "clearance" in args:
            updates["clearance"] = validate_finite_number(
                args["clearance"], "clearance"
            )

        try:
            new_constraints = self.state.constraints.with_updates(**updates)
        except MalformedInputError as exc:
            return {"ok": False, "error": f"Invalid constraint update: {exc}"}

        self.state.scene_id = new_scene_id
        self.state.constraints = new_constraints
        self.state.infeasibility_proof = None
        self.state.constraints_modified = True
        self.state.replanned_since_update = False

        # Revalidate any existing routes under updated constraints before reuse.
        valid_surviving, newly_rejected = revalidate_routes(
            self.state.valid_pool,
            new_constraints,
        )
        self.state.valid_pool = valid_surviving
        for rej in newly_rejected:
            if self.state.add_rejected_route(rej) and rej.validation is not None:
                self.logger.log_rejection(
                    candidate_id=self.state.rejected_pool[-1].id,
                    failed_checks=list(rej.validation.failed_checks),
                    reasons=list(rej.validation.reasons),
                )

        selected = self.state.selected_routes()
        return {
            "ok": True,
            "scene_id": self.state.scene_id,
            "constraints_applied": new_constraints.to_applied_dict(),
            "preference": new_constraints.preference,
            "revalidated_valid_count": len(valid_surviving),
            "distinct_valid_count": len(selected),
            "rejected_on_revalidation": len(newly_rejected),
        }

    def _run_check_feasibility(self, _args: dict[str, Any]) -> dict[str, Any]:
        proof = prove_infeasibility(self.state.constraints)
        self.state.infeasibility_proof = proof
        self.state.replanned_since_update = True

        selected = self.state.selected_routes()
        partial_proof = (
            prove_no_more_distinct_routes(self.state.constraints, selected)
            if proof is None and 1 <= len(selected) <= 2
            else None
        )
        if proof is not None:
            return {
                "ok": True,
                "infeasible_proven": True,
                "code": proof.code,
                "reason": proof.reason,
                "distinct_valid_count": 0,
            }
        if partial_proof is not None:
            return {
                "ok": True,
                "infeasible_proven": False,
                "no_more_distinct_routes_proven": True,
                "code": partial_proof.code,
                "reason": partial_proof.reason,
                "distinct_valid_count": len(selected),
            }
        return {
            "ok": True,
            "infeasible_proven": False,
            "no_more_distinct_routes_proven": False,
            "distinct_valid_count": len(selected),
            "note": "Infeasibility not proven; search or alternative strategies may succeed.",
        }

    def _run_generate_routes(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.state.attempts >= self.state.max_attempts:
            return {
                "ok": False,
                "error": (
                    f"Planning attempt budget exhausted ({self.state.attempts}/"
                    f"{self.state.max_attempts})."
                ),
                "attempts": self.state.attempts,
                "max_attempts": self.state.max_attempts,
            }

        strategy = args["strategy"]
        params = dict(args.get("params", {}))

        # Pass existing valid routes to avoid_routes and diversity strategies so
        # subsequent calls explore distinct corridors; keep clearance search unconstrained
        # unless avoid_routes is explicitly selected.
        avoid_routes: tuple[Route, ...] = ()
        if strategy != "direct":
            if strategy == "avoid_routes" or (
                strategy in ("shortest", "finer_lattice", "side_detour")
                and self.state.valid_pool
            ):
                avoid_routes = tuple(self.state.valid_pool)

        raw_candidates = self._planner_fn(
            self.state.constraints,
            strategy=strategy,
            avoid_routes=avoid_routes,
            avoid_radius_m=float(params.get("avoid_radius_m", 1.8)),
            side=params.get("side", "auto"),
            min_clearance=params.get("min_clearance"),
            finer_lattice=bool(params.get("finer_lattice", False)),
            max_candidates=int(params.get("max_candidates", 3)),
        )

        # Increment attempts only after deterministic planner call completes.
        self.state.attempts += 1
        self.state.replanned_since_update = True
        attempt_num = self.state.attempts

        accepted_this_call = 0
        rejected_this_call = 0
        rejected_reasons: list[dict[str, Any]] = []

        for idx, cand in enumerate(raw_candidates):
            # Force validation through validator.py regardless of candidate origin.
            untrusted = Route(waypoints=cand.waypoints, strategy=cand.strategy)
            evaluated = evaluate_route(untrusted, self.state.constraints)
            assert evaluated.validation is not None
            self.logger.log_validation_outcome(
                attempt=attempt_num,
                candidate_index=idx,
                strategy=evaluated.strategy,
                is_valid=evaluated.is_validated_valid,
                checks=dict(evaluated.validation.checks),
                length_m=evaluated.length_m,
                min_clearance_m=evaluated.min_clearance_m,
                reasons=list(evaluated.validation.reasons),
            )
            if evaluated.is_validated_valid:
                if self.state.add_valid_route(evaluated):
                    accepted_this_call += 1
            else:
                if self.state.add_rejected_route(evaluated):
                    rejected_this_call += 1
                    rejected_id = self.state.rejected_pool[-1].id
                    self.logger.log_rejection(
                        candidate_id=rejected_id,
                        failed_checks=list(evaluated.validation.failed_checks),
                        reasons=list(evaluated.validation.reasons),
                    )
                    rejected_reasons.append(
                        {
                            "id": rejected_id,
                            "failed_checks": list(evaluated.validation.failed_checks),
                            "reasons": list(evaluated.validation.reasons),
                        }
                    )

        selected = self.state.selected_routes()
        return {
            "ok": True,
            "attempt": attempt_num,
            "attempts_remaining": self.state.max_attempts - attempt_num,
            "strategy": strategy,
            "candidates_returned": len(raw_candidates),
            "accepted_new": accepted_this_call,
            "rejected_new": rejected_this_call,
            "rejected_details": rejected_reasons,
            "distinct_valid_count": len(selected),
            "ranked_routes": [
                {
                    "id": r.id,
                    "rank": r.rank,
                    "length_m": r.length_m,
                    "min_clearance_m": r.min_clearance_m,
                    "waypoint_count": len(r.waypoints),
                }
                for r in selected
            ],
        }

    def _run_get_state(self, _args: dict[str, Any]) -> dict[str, Any]:
        selected = self.state.selected_routes()
        return {
            "ok": True,
            "scene_id": self.state.scene_id,
            "preference": self.state.constraints.preference,
            "constraints_applied": self.state.constraints.to_applied_dict(),
            "attempts": self.state.attempts,
            "max_attempts": self.state.max_attempts,
            "distinct_valid_count": len(selected),
            "accepted_routes": [
                {
                    "id": r.id,
                    "rank": r.rank,
                    "length_m": r.length_m,
                    "min_clearance_m": r.min_clearance_m,
                    "waypoints": [wp.to_list() for wp in r.waypoints],
                }
                for r in selected
            ],
            "rejected_routes": [
                {
                    "id": r.id,
                    "failed_checks": list(r.validation.failed_checks)
                    if r.validation is not None
                    else [],
                    "reasons": list(r.validation.reasons)
                    if r.validation is not None
                    else [],
                }
                for r in self.state.rejected_pool
            ],
            "infeasibility_proof": (
                {
                    "code": self.state.infeasibility_proof.code,
                    "reason": self.state.infeasibility_proof.reason,
                }
                if self.state.infeasibility_proof is not None
                else None
            ),
        }

    def _run_finish(self, args: dict[str, Any]) -> dict[str, Any]:
        selected = self.state.selected_routes()
        if self.state.constraints_modified and not self.state.replanned_since_update:
            return {
                "ok": False,
                "accepted": False,
                "reason": (
                    "Constraints were modified in this request; run generate_routes "
                    "or check_feasibility under the updated constraints before finishing."
                ),
            }

        decision = decide_status(
            self.state.constraints,
            selected,
            self.state.attempts,
            max_attempts=self.state.max_attempts,
            proof=self.state.infeasibility_proof,
        )
        attempts_left = self.state.attempts < self.state.max_attempts
        is_proven = (
            decision.shortfall is not None and decision.shortfall.kind == "proven"
        )
        if len(selected) < 3 and attempts_left and not is_proven:
            return {
                "ok": False,
                "accepted": False,
                "reason": (
                    f"Finish refused: only {len(selected)} distinct valid route(s) found, "
                    f"{self.state.max_attempts - self.state.attempts} planning attempt(s) "
                    f"remain, and no sound proof of infeasibility or completeness exists. "
                    f"Try another generation strategy or check_feasibility."
                ),
                "distinct_valid_count": len(selected),
                "attempts": self.state.attempts,
                "max_attempts": self.state.max_attempts,
            }

        self.state.finished = True
        self.state.raw_explanation = str(args["explanation"]).strip()
        return {
            "ok": True,
            "accepted": True,
            "status": decision.status,
            "distinct_valid_count": len(selected),
            "attempts": self.state.attempts,
        }
