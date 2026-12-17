"""Session persistence, atomic writes, case-reference resolution, and route revalidation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from navagent.models import (
    Box,
    Constraints,
    MalformedInputError,
    Point,
    Route,
    Scene,
)
from navagent.scene import load_scene, parse_scene_dict
from navagent.validator import evaluate_route

_CASE_PREFIX_RE = re.compile(r"^case[\s_\-]*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SessionState:
    """Persisted multi-turn navigation session state."""

    scene_id: str
    constraints: Constraints
    cached_routes: tuple[Route, ...] = ()
    history: tuple[dict[str, Any], ...] = ()


def resolve_case_scene_path(
    case_ref: str,
    base_scene_path: str | Path,
) -> Path:
    """Resolve a case reference like 'Case B' to case_b.json in the folder of --scene."""
    if not isinstance(case_ref, str) or not case_ref.strip():
        raise MalformedInputError("Case reference must be a non-empty string.")

    cleaned = case_ref.strip()
    if "/" in cleaned or "\\" in cleaned or Path(cleaned).is_absolute():
        raise MalformedInputError(
            f"Case reference {case_ref!r} must refer to a file in the scene directory."
        )

    base_dir = Path(base_scene_path).resolve().parent
    candidates: list[str] = []
    if cleaned.lower().endswith(".json"):
        candidates.append(cleaned)
    else:
        slug = _CASE_PREFIX_RE.sub("", cleaned).strip()
        slug_norm = re.sub(r"[\s\-]+", "_", slug)
        if not slug_norm:
            raise MalformedInputError(f"Could not parse case identifier from {case_ref!r}.")
        candidates.extend(
            [
                f"case_{slug_norm.lower()}.json",
                f"case_{slug_norm}.json",
                f"{slug_norm.lower()}.json",
                f"{cleaned}.json",
            ]
        )

    for name in candidates:
        candidate = base_dir / name
        if candidate.is_file():
            return candidate

    raise MalformedInputError(
        f"Referenced case {case_ref!r} could not be resolved in {str(base_dir)!r}."
    )


def load_case_scene(case_ref: str, base_scene_path: str | Path) -> Scene:
    """Resolve and strictly load another case scene file from --scene's folder."""
    resolved = resolve_case_scene_path(case_ref, base_scene_path)
    return load_scene(resolved)


def _reject_json_constant(token: str) -> Any:
    raise MalformedInputError(f"Invalid JSON numeric constant in session file: {token!r}.")


def _parse_session_constraints(scene_id: str, raw_constraints: Any) -> Constraints:
    """Strictly parse constraints stored in a session file using Scene validation rules."""
    if not isinstance(raw_constraints, dict):
        raise MalformedInputError("Session 'constraints' must be a JSON object.")
    scene_payload = dict(raw_constraints)
    scene_payload["id"] = scene_id
    return parse_scene_dict(scene_payload).to_constraints()


def _parse_cached_routes(raw_routes: Any) -> tuple[Route, ...]:
    """Parse cached route waypoints from a session file without trusting old validity."""
    if raw_routes is None:
        return ()
    if not isinstance(raw_routes, list):
        raise MalformedInputError("Session 'routes' must be a JSON array.")

    routes: list[Route] = []
    for idx, entry in enumerate(raw_routes):
        if not isinstance(entry, dict):
            raise MalformedInputError(f"Session routes[{idx}] must be a JSON object.")
        raw_wps = entry.get("waypoints")
        if not isinstance(raw_wps, list) or len(raw_wps) < 2:
            raise MalformedInputError(
                f"Session routes[{idx}].waypoints must contain at least 2 points."
            )
        wps: list[Point] = []
        for wp_idx, raw_pt in enumerate(raw_wps):
            if not isinstance(raw_pt, list) or len(raw_pt) != 3:
                raise MalformedInputError(
                    f"Session routes[{idx}].waypoints[{wp_idx}] must be a 3-element array."
                )
            wps.append(Point(raw_pt[0], raw_pt[1], raw_pt[2]))
        route_id = entry.get("id", "")
        strategy = entry.get("strategy")
        if not isinstance(route_id, str):
            raise MalformedInputError(f"Session routes[{idx}].id must be a string.")
        if strategy is not None and not isinstance(strategy, str):
            raise MalformedInputError(
                f"Session routes[{idx}].strategy must be a string or null."
            )
        # Stored routes always re-enter unvalidated so revalidation is mandatory.
        routes.append(Route(waypoints=tuple(wps), id=route_id, strategy=strategy))
    return tuple(routes)


def _parse_history(raw_history: Any) -> tuple[dict[str, Any], ...]:
    """Validate optional session request history."""
    if raw_history is None:
        return ()
    if not isinstance(raw_history, list) or not all(
        isinstance(item, dict) for item in raw_history
    ):
        raise MalformedInputError("Session 'history' must be a JSON array of objects.")
    return tuple(raw_history)


def load_session(session_path: str | Path) -> SessionState | None:
    """Load and validate an existing session file, or return None if it does not exist."""
    path = Path(session_path)
    if not path.exists():
        return None
    if not path.is_file():
        raise MalformedInputError(f"Session path {str(path)!r} is not a file.")

    try:
        raw_text = path.read_text(encoding="utf-8")
        decoded = json.loads(raw_text, parse_constant=_reject_json_constant)
    except MalformedInputError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, RecursionError) as exc:
        raise MalformedInputError(
            f"Corrupt or unreadable session file {str(path)!r}: {exc}"
        ) from exc

    if not isinstance(decoded, dict):
        raise MalformedInputError("Session file root must be a JSON object.")

    scene_id = decoded.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise MalformedInputError("Session file missing non-empty 'scene_id'.")

    if "constraints" not in decoded:
        raise MalformedInputError("Session file missing 'constraints'.")

    constraints = _parse_session_constraints(scene_id, decoded["constraints"])
    cached_routes = _parse_cached_routes(decoded.get("routes"))
    history = _parse_history(decoded.get("history"))
    return SessionState(
        scene_id=scene_id,
        constraints=constraints,
        cached_routes=cached_routes,
        history=history,
    )


def _serialize_constraints(constraints: Constraints) -> dict[str, Any]:
    """Serialize full Constraints (including bounds and full obstacle boxes) for session persistence."""
    return {
        "bounds": constraints.bounds.to_dict(),
        "start": constraints.start.to_list(),
        "goal": constraints.goal.to_list(),
        "max_altitude": constraints.max_altitude,
        "max_distance": constraints.max_distance,
        "clearance": constraints.clearance,
        "obstacles": [obs.to_dict() for obs in constraints.obstacles],
        "preference": constraints.preference,
    }


def save_session(session_path: str | Path, session: SessionState) -> None:
    """Atomically write SessionState to disk via a same-directory temp file + os.replace."""
    target = Path(session_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": "1.0",
        "scene_id": session.scene_id,
        "constraints": _serialize_constraints(session.constraints),
        "routes": [
            {
                "id": route.id,
                "strategy": route.strategy,
                "waypoints": [wp.to_list() for wp in route.waypoints],
            }
            for route in session.cached_routes
            if route.is_validated_valid
        ],
        "history": list(session.history),
    }

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".tmp_session_",
            suffix=".json",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=2)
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


def revalidate_routes(
    routes: Sequence[Route],
    constraints: Constraints,
) -> tuple[list[Route], list[Route]]:
    """Revalidate earlier routes against current constraints before any reuse."""
    valid: list[Route] = []
    rejected: list[Route] = []
    seen_waypoints: set[tuple[tuple[float, float, float], ...]] = set()

    for route in routes:
        key = tuple(wp.as_tuple() for wp in route.waypoints)
        if key in seen_waypoints:
            continue
        seen_waypoints.add(key)

        fresh = Route(
            waypoints=route.waypoints,
            id=route.id,
            strategy=route.strategy,
        )
        evaluated = evaluate_route(fresh, constraints)
        if evaluated.is_validated_valid:
            valid.append(evaluated)
        else:
            rejected.append(evaluated)
    return valid, rejected
