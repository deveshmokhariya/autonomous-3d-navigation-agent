"""Deterministic route validation against all geometric and structural rules.

Specification notes:
- Because operating ``bounds`` (an axis-aligned box) and ``z <= max_altitude``
  (a half-space) are convex regions and routes consist of straight segments,
  checking segment endpoints covers every point of every segment.
- Obstacle clearance is computed continuously along every segment using exact
  piecewise-quadratic segment-to-box distance (``segment_to_box_distance``) with
  a ``1e-6 m`` tolerance.
- When ``constraints.clearance == 0``, touching an obstacle face yields exact
  Euclidean distance ``0.0 >= 0.0 - 1e-6``, which is valid as allowed by the
  written rule ("Euclidean distance >= clearance; touching the clearance
  exactly is valid"), while entering the strict open interior of a physical
  obstacle box beyond ``tolerance`` is rejected as a collision.
"""

from __future__ import annotations

from dataclasses import replace

from navagent.geometry import (
    TOLERANCE_M,
    point_distance,
    point_in_box,
    point_strictly_inside_box,
    point_to_box_distance,
    route_length,
    route_min_clearance,
    segment_enters_box_interior,
    segment_to_box_distance,
)
from navagent.models import CheckName, Constraints, Route, ValidationResult

MIN_WAYPOINTS: int = 2
MAX_WAYPOINTS: int = 30


def _check_structure(
    route: Route,
    constraints: Constraints,
    tolerance: float,
) -> list[str]:
    """Verify waypoint count and exact start/goal endpoint matching."""
    reasons: list[str] = []
    waypoints = route.waypoints
    count = len(waypoints)

    if count < MIN_WAYPOINTS or count > MAX_WAYPOINTS:
        reasons.append(
            f"Route must have between {MIN_WAYPOINTS} and {MAX_WAYPOINTS} waypoints, got {count}."
        )
    if count >= 1:
        start_err = point_distance(waypoints[0], constraints.start)
        if start_err > tolerance:
            reasons.append(
                f"First waypoint {waypoints[0].to_list()} does not match start "
                f"{constraints.start.to_list()} (error {start_err:.6g} m)."
            )
        goal_err = point_distance(waypoints[-1], constraints.goal)
        if goal_err > tolerance:
            reasons.append(
                f"Last waypoint {waypoints[-1].to_list()} does not match goal "
                f"{constraints.goal.to_list()} (error {goal_err:.6g} m)."
            )
    return reasons


def _route_enters_obstacle_interior(
    waypoints: tuple,
    constraints: Constraints,
    tolerance: float,
) -> str | None:
    """Return offending obstacle id/label if any segment enters a solid obstacle interior."""
    if len(waypoints) == 1:
        for idx, obs in enumerate(constraints.obstacles):
            if point_strictly_inside_box(waypoints[0], obs, tolerance=tolerance):
                return obs.id or f"obstacle_{idx}"
        return None
    for i in range(len(waypoints) - 1):
        a = waypoints[i]
        b = waypoints[i + 1]
        for idx, obs in enumerate(constraints.obstacles):
            if segment_enters_box_interior(a, b, obs, tolerance=tolerance):
                return obs.id or f"obstacle_{idx}"
    return None


def _min_obstacle_clearance(route: Route, constraints: Constraints) -> float | None:
    """Return exact minimum Euclidean distance to obstacles, or None if no obstacles."""
    if not constraints.obstacles:
        return None
    waypoints = route.waypoints
    if not waypoints:
        return 0.0
    if len(waypoints) == 1:
        return min(
            point_to_box_distance(waypoints[0], obs)
            for obs in constraints.obstacles
        )
    return min(
        segment_to_box_distance(waypoints[i], waypoints[i + 1], obs)
        for i in range(len(waypoints) - 1)
        for obs in constraints.obstacles
    )


def validate(
    route: Route,
    constraints: Constraints,
    *,
    tolerance: float = TOLERANCE_M,
) -> ValidationResult:
    """Validate a route against all geometric, distance, and structural rules."""
    waypoints = route.waypoints
    reasons = _check_structure(route, constraints, tolerance)
    structural_ok = len(reasons) == 0

    bounds_ok = bool(waypoints) and all(
        point_in_box(wp, constraints.bounds, tolerance=tolerance)
        for wp in waypoints
    )
    if not bounds_ok:
        reasons.append("One or more waypoints lie outside operating bounds.")

    altitude_ok = bool(waypoints) and all(
        wp.z <= constraints.max_altitude + tolerance
        for wp in waypoints
    )
    if not altitude_ok:
        reasons.append(
            f"One or more waypoints exceed max_altitude ({constraints.max_altitude} m)."
        )

    if not constraints.obstacles:
        clearance_ok = True
    elif not waypoints:
        clearance_ok = False
        reasons.append("Empty route has no valid obstacle clearance.")
    else:
        min_clr = _min_obstacle_clearance(route, constraints)
        assert min_clr is not None
        clearance_ok = min_clr >= constraints.clearance - tolerance
        if not clearance_ok:
            reasons.append(
                f"Minimum obstacle clearance {min_clr:.6f} m is below required "
                f"{constraints.clearance:.6f} m."
            )
        else:
            penetrated = _route_enters_obstacle_interior(waypoints, constraints, tolerance)
            if penetrated is not None:
                clearance_ok = False
                reasons.append(
                    f"Route penetrates the solid interior of obstacle {penetrated!r}."
                )

    total_length = route_length(waypoints)
    distance_ok = bool(waypoints) and (total_length <= constraints.max_distance + tolerance)
    if not distance_ok:
        reasons.append(
            f"Total route length {total_length:.6f} m exceeds max_distance "
            f"{constraints.max_distance:.6f} m."
        )

    checks: dict[CheckName, bool] = {
        "obstacle_clearance": clearance_ok,
        "bounds": bounds_ok,
        "altitude": altitude_ok,
        "distance": distance_ok,
    }
    is_valid = structural_ok and all(checks.values())
    return ValidationResult.from_checks(
        checks,
        is_valid=is_valid,
        reasons=tuple(reasons),
    )


def evaluate_route(
    route: Route,
    constraints: Constraints,
    *,
    tolerance: float = TOLERANCE_M,
) -> Route:
    """Validate a route and return a copy with computed length_m and min_clearance_m."""
    validation = validate(route, constraints, tolerance=tolerance)
    length_m = round(route_length(route.waypoints), 3)
    min_clearance_m = round(
        route_min_clearance(
            route.waypoints,
            constraints.bounds,
            constraints.obstacles,
        ),
        3,
    )
    return replace(
        route,
        length_m=length_m,
        min_clearance_m=min_clearance_m,
        validation=validation,
    )
