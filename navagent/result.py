"""Result assembly, safe 3-decimal rounding, JSON Schema validation, and atomic writing."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import jsonschema

from navagent.distinct import are_routes_distinct
from navagent.llm.base import sanitize_error_text
from navagent.models import (
    Constraints,
    ErrorInfo,
    Point,
    Route,
    StatusDecision,
)
from navagent.ranking import select_top_distinct_routes
from navagent.validator import evaluate_route

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH: Path = PROJECT_ROOT / "schema" / "result.schema.json"
MAX_PLANNING_ATTEMPTS: int = 12


def load_result_schema(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    """Load the authoritative result JSON Schema relative to the project root."""
    return json.loads(schema_path.read_text(encoding="utf-8"))


def validate_result_schema(
    payload: dict[str, Any],
    *,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> None:
    """Validate a result dictionary against schema/result.schema.json."""
    schema = load_result_schema(schema_path)
    jsonschema.validate(instance=payload, schema=schema)


def _round_point_3(point: Point) -> Point:
    """Round a Point's coordinates to 3 decimal places."""
    return Point(
        x=round(point.x, 3),
        y=round(point.y, 3),
        z=round(point.z, 3),
    )


def round_route_safely(route: Route, constraints: Constraints) -> Route:
    """Round interior waypoints to 3 decimals only if the rounded route passes validation.

    Start and goal remain exact so non-3-decimal scene endpoints are never shifted
    outside the 1e-6 m endpoint matching tolerance; if rounding interior waypoints
    causes any check to fail, full precision is preserved for that route.
    """
    if len(route.waypoints) < 2:
        return route

    rounded_wps = (
        route.waypoints[0],
        *(_round_point_3(wp) for wp in route.waypoints[1:-1]),
        route.waypoints[-1],
    )
    candidate = Route(
        waypoints=rounded_wps,
        id=route.id,
        rank=route.rank,
        strategy=route.strategy,
    )
    evaluated = evaluate_route(candidate, constraints)
    if evaluated.is_validated_valid:
        return evaluated
    return route


def round_routes_safely(
    routes: Sequence[Route],
    constraints: Constraints,
) -> list[Route]:
    """Safely round selected valid routes while preserving validity, distinctness, and rank."""
    if not routes:
        return []

    rounded = [round_route_safely(route, constraints) for route in routes]
    all_distinct = all(
        are_routes_distinct(rounded[i], rounded[j])
        for i in range(len(rounded))
        for j in range(i + 1, len(rounded))
    )
    if not all_distinct:
        return list(routes)

    re_ranked = select_top_distinct_routes(
        rounded,
        constraints.preference,
        max_routes=len(rounded),
    )
    if len(re_ranked) != len(routes):
        return list(routes)
    return re_ranked


def build_error_result(
    *,
    scene_id: str,
    request: str,
    error: ErrorInfo,
    attempts: int = 0,
) -> dict[str, Any]:
    """Build a schema-valid error result payload preserving the exact request string."""
    safe_msg = sanitize_error_text(error.message) or "Navigation agent failed."
    clean_error = ErrorInfo(code=error.code, message=safe_msg)
    clean_scene_id = scene_id.strip() if isinstance(scene_id, str) and scene_id.strip() else "unknown"
    safe_attempts = max(0, min(int(attempts), MAX_PLANNING_ATTEMPTS))
    return {
        "schema_version": "1.0",
        "scene_id": clean_scene_id,
        "request": request,
        "status": "error",
        "preference": None,
        "constraints_applied": None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": safe_attempts,
        "max_attempts": MAX_PLANNING_ATTEMPTS,
        "error": clean_error.to_dict(),
        "explanation": f"Navigation request failed ({clean_error.code}): {clean_error.message}",
    }


def build_result_payload(
    *,
    scene_id: str,
    request: str,
    constraints: Constraints,
    selected_routes: Sequence[Route],
    rejected_routes: Sequence[Route],
    decision: StatusDecision,
    attempts: int,
    explanation: str,
) -> dict[str, Any]:
    """Build a result payload strictly from deterministic state for ok/partial/infeasible/not_found."""
    if decision.status == "error":
        assert decision.error is not None
        return build_error_result(
            scene_id=scene_id,
            request=request,
            error=decision.error,
            attempts=attempts,
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "request": request,
        "status": decision.status,
        "preference": constraints.preference,
        "constraints_applied": constraints.to_applied_dict(),
        "routes": [route.to_route_dict() for route in selected_routes],
        "recommended_route_id": selected_routes[0].id if selected_routes else None,
        "attempts": attempts,
        "max_attempts": MAX_PLANNING_ATTEMPTS,
        "explanation": explanation,
    }
    if rejected_routes:
        payload["rejected_routes"] = [
            route.to_rejected_dict() for route in rejected_routes
        ]
    if decision.shortfall is not None:
        payload["shortfall"] = decision.shortfall.to_dict()
    return payload


def write_result_atomic(
    out_path: str | Path,
    payload: dict[str, Any],
    *,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Validate payload against result.schema.json and write it atomically.

    If schema validation fails on payload, falls back to writing a validated
    status='error' (code='OTHER') result instead.
    """
    target = Path(out_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    final_payload = payload
    try:
        validate_result_schema(final_payload, schema_path=schema_path)
    except (jsonschema.ValidationError, TypeError, ValueError) as exc:
        raw_scene = final_payload.get("scene_id") if isinstance(final_payload, dict) else None
        raw_req = final_payload.get("request") if isinstance(final_payload, dict) else None
        final_payload = build_error_result(
            scene_id=raw_scene if isinstance(raw_scene, str) and raw_scene.strip() else "unknown",
            request=raw_req if isinstance(raw_req, str) else "",
            error=ErrorInfo(
                code="OTHER",
                message=f"Result failed schema validation: {exc}",
            ),
            attempts=0,
        )
        validate_result_schema(final_payload, schema_path=schema_path)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".tmp_result_",
            suffix=".json",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(final_payload, tmp_file, indent=2)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return final_payload
