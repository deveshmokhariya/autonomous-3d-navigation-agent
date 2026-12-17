"""Exact deterministic 3D geometry primitives for segments, boxes, and metrics.

Notes on specification conventions:
- Minimum clearance with zero obstacles: when ``obstacles`` is empty,
  ``route_min_clearance`` returns the 3D Euclidean diagonal of ``bounds``
  (``||bounds.max - bounds.min||_2``). This provides a finite, non-negative,
  route-independent metric required by the output schema so that clearance-based
  ranking falls back deterministically to shorter length and tie-breakers.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from navagent.models import Box, Point

TOLERANCE_M: float = 1e-6


def point_distance(a: Point, b: Point) -> float:
    """Return the exact Euclidean distance between two 3D points."""
    return math.hypot(b.x - a.x, b.y - a.y, b.z - a.z)


def interpolate_segment(start: Point, end: Point, t: float) -> Point:
    """Return the point along segment [start, end] at parameter t in [0, 1]."""
    return Point(
        x=start.x + t * (end.x - start.x),
        y=start.y + t * (end.y - start.y),
        z=start.z + t * (end.z - start.z),
    )


def point_in_box(
    point: Point,
    box: Box,
    *,
    tolerance: float = TOLERANCE_M,
) -> bool:
    """Return True if point lies inside box (inclusive, within tolerance)."""
    return (
        box.min_point.x - tolerance <= point.x <= box.max_point.x + tolerance
        and box.min_point.y - tolerance <= point.y <= box.max_point.y + tolerance
        and box.min_point.z - tolerance <= point.z <= box.max_point.z + tolerance
    )


def point_strictly_inside_box(
    point: Point,
    box: Box,
    *,
    tolerance: float = TOLERANCE_M,
) -> bool:
    """Return True if point lies strictly inside the open interior of box (> tolerance)."""
    return (
        box.min_point.x + tolerance < point.x < box.max_point.x - tolerance
        and box.min_point.y + tolerance < point.y < box.max_point.y - tolerance
        and box.min_point.z + tolerance < point.z < box.max_point.z - tolerance
    )


def segment_enters_box_interior(
    start: Point,
    end: Point,
    box: Box,
    *,
    tolerance: float = TOLERANCE_M,
) -> bool:
    """Return True if any point of segment [start, end] lies strictly inside box interior."""
    t_lo = 0.0
    t_hi = 1.0
    starts = start.as_tuple()
    ends = end.as_tuple()
    b_mins = box.min_point.as_tuple()
    b_maxs = box.max_point.as_tuple()

    for s_i, e_i, lo_i, hi_i in zip(starts, ends, b_mins, b_maxs):
        inner_lo = lo_i + tolerance
        inner_hi = hi_i - tolerance
        if inner_lo >= inner_hi:
            return False
        d_i = e_i - s_i
        if abs(d_i) <= 1e-15:
            if s_i <= inner_lo or s_i >= inner_hi:
                return False
            continue
        t1 = (inner_lo - s_i) / d_i
        t2 = (inner_hi - s_i) / d_i
        if t1 > t2:
            t1, t2 = t2, t1
        t_lo = max(t_lo, t1)
        t_hi = min(t_hi, t2)
        if t_lo >= t_hi:
            return False

    mid = interpolate_segment(start, end, 0.5 * (t_lo + t_hi))
    return point_strictly_inside_box(mid, box, tolerance=tolerance)


def point_to_box_distance(point: Point, box: Box) -> float:
    """Return the exact Euclidean distance from a point to an axis-aligned box."""
    dx = max(box.min_point.x - point.x, 0.0, point.x - box.max_point.x)
    dy = max(box.min_point.y - point.y, 0.0, point.y - box.max_point.y)
    dz = max(box.min_point.z - point.z, 0.0, point.z - box.max_point.z)
    return math.hypot(dx, dy, dz)


def _axis_crossing_params(
    a_val: float,
    d_val: float,
    box_min: float,
    box_max: float,
) -> tuple[float, ...]:
    """Return parameters t in (0, 1) where a_val + t * d_val crosses box_min or box_max."""
    if d_val == 0.0:
        return ()
    crossings: list[float] = []
    for face in (box_min, box_max):
        t = (face - a_val) / d_val
        if 0.0 < t < 1.0:
            crossings.append(t)
    return tuple(crossings)


def _piecewise_minimizer(
    start: Point,
    delta: tuple[float, float, float],
    box: Box,
    t_left: float,
    t_right: float,
) -> float | None:
    """Analytically minimize the quadratic distance piece on (t_left, t_right).

    Because no segment coordinate crosses any box face inside (t_left, t_right),
    each axis contributes either 0 or (alpha_i + beta_i * t)^2 uniformly across
    the entire sub-interval.
    """
    t_mid = 0.5 * (t_left + t_right)
    start_coords = (start.x, start.y, start.z)
    box_mins = (box.min_point.x, box.min_point.y, box.min_point.z)
    box_maxs = (box.max_point.x, box.max_point.y, box.max_point.z)

    quad_a = 0.0
    half_b = 0.0
    for a_i, d_i, lo_i, hi_i in zip(start_coords, delta, box_mins, box_maxs):
        p_mid = a_i + t_mid * d_i
        if p_mid < lo_i:
            alpha = a_i - lo_i
        elif p_mid > hi_i:
            alpha = a_i - hi_i
        else:
            continue
        quad_a += d_i * d_i
        half_b += alpha * d_i

    if quad_a <= 0.0:
        return t_mid
    t_star = -half_b / quad_a
    if t_left < t_star < t_right:
        return t_star
    return None


def segment_to_box_distance(start: Point, end: Point, box: Box) -> float:
    """Return the exact minimum Euclidean distance from segment [start, end] to box.

    Splits parameter t in [0, 1] at every box-face crossing so that the squared
    Euclidean distance on each sub-interval is a single convex quadratic, then
    minimizes each quadratic piece analytically without point sampling.
    """
    dx = end.x - start.x
    dy = end.y - start.y
    dz = end.z - start.z
    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        return point_to_box_distance(start, box)

    breakpoints = {
        0.0,
        1.0,
        *_axis_crossing_params(start.x, dx, box.min_point.x, box.max_point.x),
        *_axis_crossing_params(start.y, dy, box.min_point.y, box.max_point.y),
        *_axis_crossing_params(start.z, dz, box.min_point.z, box.max_point.z),
    }
    sorted_ts = sorted(breakpoints)

    delta = (dx, dy, dz)
    candidate_ts: list[float] = list(sorted_ts)
    for idx in range(len(sorted_ts) - 1):
        t_left = sorted_ts[idx]
        t_right = sorted_ts[idx + 1]
        if t_right <= t_left:
            continue
        t_star = _piecewise_minimizer(start, delta, box, t_left, t_right)
        if t_star is not None:
            candidate_ts.append(t_star)

    min_dist = min(
        point_to_box_distance(interpolate_segment(start, end, t), box)
        for t in candidate_ts
    )
    return min_dist


def route_length(waypoints: Sequence[Point]) -> float:
    """Return total polyline length in metres as the sum of segment lengths."""
    if len(waypoints) < 2:
        return 0.0
    return sum(
        point_distance(waypoints[i], waypoints[i + 1])
        for i in range(len(waypoints) - 1)
    )


def route_min_clearance(
    waypoints: Sequence[Point],
    bounds: Box,
    obstacles: Sequence[Box],
) -> float:
    """Return the minimum Euclidean distance from any route point to any obstacle.

    When ``obstacles`` is empty, returns the 3D diagonal of ``bounds`` as a
    finite non-negative clearance value.
    """
    if not obstacles:
        return point_distance(bounds.min_point, bounds.max_point)
    if not waypoints:
        return 0.0
    if len(waypoints) == 1:
        return min(point_to_box_distance(waypoints[0], obs) for obs in obstacles)

    return min(
        segment_to_box_distance(waypoints[i], waypoints[i + 1], obs)
        for i in range(len(waypoints) - 1)
        for obs in obstacles
    )
