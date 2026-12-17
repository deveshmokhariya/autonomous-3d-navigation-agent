"""Strict scene JSON loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NoReturn, cast

from navagent.models import (
    Box,
    MalformedInputError,
    Point,
    Preference,
    Scene,
    VALID_PREFERENCES,
    validate_finite_number,
)

REQUIRED_SCENE_FIELDS: tuple[str, ...] = (
    "id",
    "bounds",
    "start",
    "goal",
    "max_altitude",
    "max_distance",
    "clearance",
    "obstacles",
    "preference",
)
REQUIRED_BOUNDS_FIELDS: tuple[str, ...] = ("min", "max")
REQUIRED_OBSTACLE_FIELDS: tuple[str, ...] = ("id", "min", "max")


def _reject_json_constant(token: str) -> NoReturn:
    """Reject non-standard JSON constants such as NaN, Infinity, and -Infinity."""
    raise MalformedInputError(f"Invalid JSON numeric constant: {token!r}.")


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    """Ensure a parsed JSON value is an object (dict)."""
    if not isinstance(value, dict):
        raise MalformedInputError(
            f"{context} must be a JSON object, got {type(value).__name__}."
        )
    return value


def _require_fields(
    mapping: dict[str, Any],
    required_fields: tuple[str, ...],
    context: str,
) -> None:
    """Ensure all required keys are present on a JSON object."""
    missing = [field for field in required_fields if field not in mapping]
    if missing:
        joined = ", ".join(missing)
        raise MalformedInputError(f"Missing required field(s) in {context}: {joined}.")


def _parse_non_empty_str(value: Any, field_name: str) -> str:
    """Validate and return a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise MalformedInputError(f"{field_name} must be a non-empty string.")
    return value


def _parse_point(value: Any, field_name: str) -> Point:
    """Validate and construct a 3D Point from a 3-element JSON array."""
    if not isinstance(value, list):
        raise MalformedInputError(
            f"{field_name} must be a 3-element array, got {type(value).__name__}."
        )
    if len(value) != 3:
        raise MalformedInputError(
            f"{field_name} must contain exactly 3 values, got {len(value)}."
        )
    x = validate_finite_number(value[0], f"{field_name}[0]")
    y = validate_finite_number(value[1], f"{field_name}[1]")
    z = validate_finite_number(value[2], f"{field_name}[2]")
    return Point(x=x, y=y, z=z)


def _parse_box(value: Any, context: str, *, require_id: bool) -> Box:
    """Validate and construct a Box for bounds or an obstacle."""
    obj = _require_mapping(value, context)
    required = REQUIRED_OBSTACLE_FIELDS if require_id else REQUIRED_BOUNDS_FIELDS
    _require_fields(obj, required, context)

    box_id: str | None = None
    if require_id:
        box_id = _parse_non_empty_str(obj["id"], f"{context}.id")

    min_point = _parse_point(obj["min"], f"{context}.min")
    max_point = _parse_point(obj["max"], f"{context}.max")
    return Box(min_point=min_point, max_point=max_point, id=box_id)


def _parse_obstacles(value: Any) -> tuple[Box, ...]:
    """Validate obstacle list (empty list allowed) and check unique obstacle ids."""
    if not isinstance(value, list):
        raise MalformedInputError(
            f"scene.obstacles must be a JSON array, got {type(value).__name__}."
        )

    obstacles: list[Box] = []
    seen_ids: set[str] = set()
    for index, raw_obs in enumerate(value):
        box = _parse_box(raw_obs, f"scene.obstacles[{index}]", require_id=True)
        assert box.id is not None
        if box.id in seen_ids:
            raise MalformedInputError(f"Duplicate obstacle id: {box.id!r}.")
        seen_ids.add(box.id)
        obstacles.append(box)
    return tuple(obstacles)


def _parse_preference(value: Any) -> Preference:
    """Validate navigation optimization preference."""
    if not isinstance(value, str) or value not in VALID_PREFERENCES:
        raise MalformedInputError(
            f"scene.preference must be 'shortest' or 'clearance', got {value!r}."
        )
    return cast(Preference, value)


def parse_scene_dict(data: Any) -> Scene:
    """Parse and strictly validate a scene from an already-decoded JSON object."""
    obj = _require_mapping(data, "scene")
    _require_fields(obj, REQUIRED_SCENE_FIELDS, "scene")

    scene_id = _parse_non_empty_str(obj["id"], "scene.id")
    bounds = _parse_box(obj["bounds"], "scene.bounds", require_id=False)
    start = _parse_point(obj["start"], "scene.start")
    goal = _parse_point(obj["goal"], "scene.goal")
    max_altitude = validate_finite_number(obj["max_altitude"], "scene.max_altitude")
    max_distance = validate_finite_number(obj["max_distance"], "scene.max_distance")
    clearance = validate_finite_number(obj["clearance"], "scene.clearance")
    obstacles = _parse_obstacles(obj["obstacles"])
    preference = _parse_preference(obj["preference"])

    return Scene(
        id=scene_id,
        bounds=bounds,
        start=start,
        goal=goal,
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=obstacles,
        preference=preference,
    )


def parse_scene(raw_json: str) -> Scene:
    """Parse and strictly validate a scene from a JSON string."""
    if not isinstance(raw_json, str):
        raise MalformedInputError(
            f"Scene JSON content must be a string, got {type(raw_json).__name__}."
        )
    try:
        decoded = json.loads(raw_json, parse_constant=_reject_json_constant)
    except MalformedInputError:
        raise
    except (json.JSONDecodeError, TypeError, RecursionError) as exc:
        raise MalformedInputError(f"Invalid scene JSON: {exc}") from exc
    return parse_scene_dict(decoded)


def load_scene(path: str | Path) -> Scene:
    """Load, parse, and strictly validate a scene JSON file from disk."""
    scene_path = Path(path)
    try:
        raw_text = scene_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise MalformedInputError(
            f"Unable to read scene file {str(scene_path)!r}: {exc}"
        ) from exc
    return parse_scene(raw_text)
