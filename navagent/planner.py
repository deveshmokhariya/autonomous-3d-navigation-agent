"""Deterministic 3D non-uniform lattice A* route planner and post-processor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import heapq
import math
import time
from typing import Literal

from navagent.distinct import (
    DISTINCT_STEP_M,
    FloatArray,
    SegmentTuple,
    extract_route_segment_tuples,
    min_distance_to_sampled_routes,
    min_distance_to_segment_tuples,
    sample_route_points,
    sample_waypoints,
    samples_are_distinct,
)
from navagent.geometry import (
    TOLERANCE_M,
    interpolate_segment,
    point_distance,
    point_in_box,
    point_strictly_inside_box,
    point_to_box_distance,
    segment_enters_box_interior,
    segment_to_box_distance,
)
from navagent.models import Box, Constraints, Point, Route
from navagent.validator import MAX_WAYPOINTS, validate

StrategyName = Literal[
    "shortest",
    "direct",
    "avoid_routes",
    "side_detour",
    "clearance",
    "finer_lattice",
]
SideName = Literal["+x", "-x", "+y", "-y", "+z", "-z", "auto"]

_ALL_SIDES: tuple[SideName, ...] = ("+y", "-y", "+z", "-z", "+x", "-x")
_NEIGHBOR_STEPS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)
_DEFAULT_AVOID_RADIUS_M: float = 1.8
_DEFAULT_AVOID_WEIGHT: float = 20.0
_MAX_AXIS_COORDS: int = 32
SegmentData = tuple[SegmentTuple, ...]


def _effective_z_max(constraints: Constraints) -> float:
    """Return upper z limit combining operating bounds and max_altitude."""
    return min(constraints.bounds.max_point.z, constraints.max_altitude)


def _endpoints_are_valid(
    constraints: Constraints,
    required_clearance: float,
) -> bool:
    """Return True if both start and goal satisfy bounds, altitude, and clearance."""
    z_max = _effective_z_max(constraints)
    for pt in (constraints.start, constraints.goal):
        if not point_in_box(pt, constraints.bounds, tolerance=TOLERANCE_M):
            return False
        if pt.z > z_max + TOLERANCE_M:
            return False
        for obs in constraints.obstacles:
            if point_to_box_distance(pt, obs) < required_clearance - TOLERANCE_M:
                return False
            if point_strictly_inside_box(pt, obs, tolerance=TOLERANCE_M):
                return False
    return True


def _segment_clears_obstacles(
    start: Point,
    end: Point,
    obstacles: Sequence[Box],
    required_clearance: float,
) -> bool:
    """Exact edge check matching validator geometry for obstacle clearance."""
    req_tol = required_clearance - TOLERANCE_M
    sx, sy, sz = start.x, start.y, start.z
    ex, ey, ez = end.x, end.y, end.z
    seg_min_x, seg_max_x = (sx, ex) if sx <= ex else (ex, sx)
    seg_min_y, seg_max_y = (sy, ey) if sy <= ey else (ey, sy)
    seg_min_z, seg_max_z = (sz, ez) if sz <= ez else (ez, sz)

    for obs in obstacles:
        pad = max(req_tol, TOLERANCE_M)
        if (
            seg_max_x < obs.min_point.x - pad
            or seg_min_x > obs.max_point.x + pad
            or seg_max_y < obs.min_point.y - pad
            or seg_min_y > obs.max_point.y + pad
            or seg_max_z < obs.min_point.z - pad
            or seg_min_z > obs.max_point.z + pad
        ):
            continue
        if segment_enters_box_interior(start, end, obs, tolerance=TOLERANCE_M):
            return False
        if req_tol > 0.0 and segment_to_box_distance(start, end, obs) < req_tol:
            return False
    return True


def _segment_valid(
    start: Point,
    end: Point,
    constraints: Constraints,
    required_clearance: float,
) -> bool:
    """Return True if segment satisfies bounds, altitude, and exact clearance."""
    z_max = _effective_z_max(constraints)
    for pt in (start, end):
        if not point_in_box(pt, constraints.bounds, tolerance=TOLERANCE_M):
            return False
        if pt.z > z_max + TOLERANCE_M:
            return False
    return _segment_clears_obstacles(
        start, end, constraints.obstacles, required_clearance
    )


def _merge_axis_coords(
    critical: list[float],
    fill: list[float],
    lo: float,
    hi: float,
    *,
    max_coords: int = _MAX_AXIS_COORDS,
    anchors: tuple[float, ...] = (),
) -> tuple[float, ...]:
    """Combine critical coordinates and uniform fill points cleanly in sorted order."""
    clamped_crit: list[float] = []
    for val in critical:
        if lo - TOLERANCE_M <= val <= hi + TOLERANCE_M:
            clamped_crit.append(min(max(val, lo), hi))

    clamped_crit.sort()
    merged: list[float] = []
    for val in clamped_crit:
        if not merged or abs(val - merged[-1]) > 1e-7:
            merged.append(val)

    anchor_vals: list[float] = [lo, hi]
    for a in anchors:
        if lo - TOLERANCE_M <= a <= hi + TOLERANCE_M:
            anchor_vals.append(min(max(a, lo), hi))

    # Cap dense multi-obstacle critical lines while always retaining bounds, start, and goal.
    if len(merged) > max_coords:
        kept: list[float] = []
        for a in anchor_vals:
            if all(abs(a - ex) > 1e-7 for ex in kept):
                kept.append(a)
        interior = [v for v in merged if all(abs(v - a) > 1e-7 for a in kept)]
        budget = max(0, max_coords - len(kept))
        if budget > 0 and interior:
            if len(interior) <= budget:
                kept.extend(interior)
            else:
                step = (len(interior) - 1) / max(1, budget - 1) if budget > 1 else len(interior)
                for k in range(budget):
                    kept.append(interior[min(len(interior) - 1, round(k * step))])
        kept.sort()
        merged = []
        for val in kept:
            if not merged or abs(val - merged[-1]) > 1e-7:
                merged.append(val)

    span = hi - lo
    min_fill_gap = max(1e-5, span * 0.025) if span > 0.0 else 1e-5
    for val in fill:
        if lo <= val <= hi and len(merged) < max_coords:
            if all(abs(val - existing) > min_fill_gap for existing in merged):
                merged.append(val)

    merged.sort()
    return tuple(merged)


def _build_lattice(
    constraints: Constraints,
    clearance_threshold: float,
    *,
    finer_lattice: bool = False,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Build non-uniform 3D lattice axes including bounds, cap, endpoints, and +/- clearance."""
    bounds = constraints.bounds
    z_max = _effective_z_max(constraints)
    axis_ranges = (
        (bounds.min_point.x, bounds.max_point.x),
        (bounds.min_point.y, bounds.max_point.y),
        (bounds.min_point.z, z_max),
    )
    start_vals = constraints.start.as_tuple()
    goal_vals = constraints.goal.as_tuple()
    fill_count = 14 if finer_lattice else 8
    many_obs = len(constraints.obstacles) > 10 and clearance_threshold > TOLERANCE_M

    axes: list[tuple[float, ...]] = []
    for axis_idx, (lo, hi) in enumerate(axis_ranges):
        if hi < lo - TOLERANCE_M:
            return ((), (), ())
        hi = max(lo, hi)

        critical: list[float] = [lo, hi, start_vals[axis_idx], goal_vals[axis_idx]]
        for obs in constraints.obstacles:
            obs_lo = obs.min_point.as_tuple()[axis_idx]
            obs_hi = obs.max_point.as_tuple()[axis_idx]
            if many_obs:
                critical.extend((obs_lo - clearance_threshold, obs_hi + clearance_threshold))
            else:
                critical.extend(
                    (
                        obs_lo - clearance_threshold,
                        obs_hi + clearance_threshold,
                        obs_lo,
                        obs_hi,
                    )
                )

        # Add midpoints between critical gap boundaries so tight corridors get centered nodes.
        sorted_crit = sorted(
            min(max(v, lo), hi)
            for v in critical
            if lo - TOLERANCE_M <= v <= hi + TOLERANCE_M
        )
        mids = [
            0.5 * (sorted_crit[i] + sorted_crit[i + 1])
            for i in range(len(sorted_crit) - 1)
            if sorted_crit[i + 1] - sorted_crit[i] > 1e-4
        ]

        span = hi - lo
        fill = [
            lo + span * (i / fill_count)
            for i in range(1, fill_count)
        ] + mids
        axes.append(
            _merge_axis_coords(
                critical,
                fill,
                lo,
                hi,
                max_coords=42 if finer_lattice else _MAX_AXIS_COORDS,
                anchors=(start_vals[axis_idx], goal_vals[axis_idx]),
            )
        )

    return (axes[0], axes[1], axes[2])


def _nearest_index(coords: tuple[float, ...], value: float) -> int:
    """Return index of coordinate closest to value."""
    return min(range(len(coords)), key=lambda idx: abs(coords[idx] - value))


_MISSING_NODE: object = object()


def _compute_avoid_penalty(
    pt: Point,
    src_pt: Point,
    dst_pt: Point,
    avoid_radius_m: float,
    avoid_segments: SegmentData | None,
    avoid_samples: Sequence[FloatArray],
) -> float:
    """Compute avoidance penalty cleanly in O(segments) when available."""
    if min(point_distance(pt, src_pt), point_distance(pt, dst_pt)) < avoid_radius_m:
        return 0.0
    if avoid_segments:
        d_avoid = min_distance_to_segment_tuples(pt, avoid_segments)
        return max(0.0, avoid_radius_m - d_avoid)
    if avoid_samples:
        d_avoid = min_distance_to_sampled_routes(pt, avoid_samples)
        return max(0.0, avoid_radius_m - d_avoid)
    return 0.0


def _astar_lattice(
    constraints: Constraints,
    axes: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]],
    required_clearance: float,
    *,
    start_point: Point | None = None,
    goal_point: Point | None = None,
    avoid_samples: Sequence[FloatArray] = (),
    avoid_segments: SegmentData | None = None,
    avoid_radius_m: float = _DEFAULT_AVOID_RADIUS_M,
    avoid_weight: float = _DEFAULT_AVOID_WEIGHT,
    node_allowed: Callable[[Point], bool] | None = None,
    max_path_len: float | None = None,
    deadline: float | None = None,
) -> list[Point] | None:
    """Run lazy deterministic 26-connected A* between start_point and goal_point on lattice."""
    xs, ys, zs = axes
    if not xs or not ys or not zs:
        return None

    src_pt = constraints.start if start_point is None else start_point
    dst_pt = constraints.goal if goal_point is None else goal_point

    start_idx = (
        _nearest_index(xs, src_pt.x),
        _nearest_index(ys, src_pt.y),
        _nearest_index(zs, src_pt.z),
    )
    goal_idx = (
        _nearest_index(xs, dst_pt.x),
        _nearest_index(ys, dst_pt.y),
        _nearest_index(zs, dst_pt.z),
    )

    nx, ny, nz = len(xs), len(ys), len(zs)
    z_max = _effective_z_max(constraints)
    has_avoid = bool(avoid_segments) or bool(avoid_samples)
    length_cap = constraints.max_distance if max_path_len is None else max_path_len
    req_pad = max(required_clearance - TOLERANCE_M, TOLERANCE_M)

    node_cache: dict[tuple[int, int, int], tuple[Point, float] | None] = {}

    def get_node(idx: tuple[int, int, int]) -> tuple[Point, float] | None:
        cached = node_cache.get(idx, _MISSING_NODE)
        if cached is not _MISSING_NODE:
            return cached  # type: ignore[return-value]
        ix, iy, iz = idx
        x, y, z = xs[ix], ys[iy], zs[iz]
        pt = Point(x, y, z)
        if not point_in_box(pt, constraints.bounds, tolerance=TOLERANCE_M):
            node_cache[idx] = None
            return None
        if z > z_max + TOLERANCE_M:
            node_cache[idx] = None
            return None
        for obs in constraints.obstacles:
            if (
                x < obs.min_point.x - req_pad
                or x > obs.max_point.x + req_pad
                or y < obs.min_point.y - req_pad
                or y > obs.max_point.y + req_pad
                or z < obs.min_point.z - req_pad
                or z > obs.max_point.z + req_pad
            ):
                continue
            if point_to_box_distance(pt, obs) < required_clearance - TOLERANCE_M:
                node_cache[idx] = None
                return None
            if point_strictly_inside_box(pt, obs, tolerance=TOLERANCE_M):
                node_cache[idx] = None
                return None
        if idx not in (start_idx, goal_idx) and node_allowed is not None:
            if not node_allowed(pt):
                node_cache[idx] = None
                return None
        pen = (
            _compute_avoid_penalty(
                pt, src_pt, dst_pt, avoid_radius_m, avoid_segments, avoid_samples
            )
            if has_avoid
            else 0.0
        )
        res = (pt, pen)
        node_cache[idx] = res
        return res

    start_entry = get_node(start_idx)
    goal_entry = get_node(goal_idx)
    if start_entry is None or goal_entry is None:
        return None

    start_node_pt, _ = start_entry
    dst_node_pt, _ = goal_entry
    open_heap: list[tuple[float, float, int, tuple[int, int, int]]] = []
    counter = 0
    heapq.heappush(
        open_heap,
        (point_distance(start_node_pt, dst_node_pt), 0.0, counter, start_idx),
    )
    g_scores: dict[tuple[int, int, int], float] = {start_idx: 0.0}
    g_lengths: dict[tuple[int, int, int], float] = {start_idx: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    closed: set[tuple[int, int, int]] = set()
    pops = 0

    while open_heap:
        if deadline is not None and (pops & 63) == 0 and time.monotonic() > deadline:
            return None
        pops += 1

        _, curr_g, _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        if curr == goal_idx:
            path_indices: list[tuple[int, int, int]] = [curr]
            while curr in came_from:
                curr = came_from[curr]
                path_indices.append(curr)
            path_indices.reverse()
            raw_pts = [get_node(idx)[0] for idx in path_indices]  # type: ignore[index]
            raw_pts[0] = src_pt
            raw_pts[-1] = dst_pt
            return raw_pts

        closed.add(curr)
        curr_entry = get_node(curr)
        assert curr_entry is not None
        curr_pt, _ = curr_entry
        curr_len = g_lengths[curr]
        ix, iy, iz = curr

        for dx, dy, dz in _NEIGHBOR_STEPS:
            nix, niy, niz = ix + dx, iy + dy, iz + dz
            if not (0 <= nix < nx and 0 <= niy < ny and 0 <= niz < nz):
                continue
            nxt = (nix, niy, niz)
            if nxt in closed:
                continue

            nxt_entry = get_node(nxt)
            if nxt_entry is None:
                continue
            nxt_pt, nxt_pen = nxt_entry

            step_len = point_distance(curr_pt, nxt_pt)
            h_len = point_distance(nxt_pt, dst_node_pt)
            tentative_len = curr_len + step_len
            if tentative_len + h_len > length_cap + TOLERANCE_M:
                continue

            if not _segment_clears_obstacles(
                curr_pt, nxt_pt, constraints.obstacles, required_clearance
            ):
                continue

            edge_cost = step_len
            if has_avoid:
                mid_pt = interpolate_segment(curr_pt, nxt_pt, 0.5)
                mid_pen = _compute_avoid_penalty(
                    mid_pt, src_pt, dst_pt, avoid_radius_m, avoid_segments, avoid_samples
                )
                avg_pen = 0.5 * (nxt_pen + mid_pen)
                if avg_pen > 0.0:
                    edge_cost += avoid_weight * step_len * avg_pen

            tentative_g = curr_g + edge_cost
            if tentative_g + 1e-12 < g_scores.get(nxt, math.inf):
                g_scores[nxt] = tentative_g
                g_lengths[nxt] = tentative_len
                came_from[nxt] = curr
                counter += 1
                heapq.heappush(open_heap, (tentative_g + h_len, tentative_g, counter, nxt))

    return None


def _same_side_of_obstacles(
    subpath: Sequence[Point],
    shortcut_start: Point,
    shortcut_end: Point,
    obstacles: Sequence[Box],
    required_clearance: float,
) -> bool:
    """Return True if replacing subpath by [shortcut_start, shortcut_end] stays on the same side."""
    if not obstacles or len(subpath) <= 2:
        return True
    last_idx = len(subpath) - 1
    for k in range(1, last_idx):
        alpha = k / last_idx
        chord_pt = interpolate_segment(shortcut_start, shortcut_end, alpha)
        if point_distance(subpath[k], chord_pt) <= 1e-6:
            continue
        for obs in obstacles:
            if segment_enters_box_interior(subpath[k], chord_pt, obs, tolerance=TOLERANCE_M):
                return False
            if (
                required_clearance > TOLERANCE_M
                and segment_to_box_distance(subpath[k], chord_pt, obs) <= TOLERANCE_M
            ):
                return False
    return True


def _preserves_avoidance(
    waypoints: Sequence[Point],
    avoid_samples: Sequence[FloatArray],
    min_separation_m: float,
) -> bool:
    """Return True if candidate route stays separated from every avoided route."""
    if not avoid_samples:
        return True
    cand_pts = sample_waypoints(waypoints, step_m=DISTINCT_STEP_M)
    return all(
        samples_are_distinct(cand_pts, other_pts, threshold_m=min_separation_m)
        for other_pts in avoid_samples
    )


def _remove_collinear_waypoints(
    waypoints: list[Point],
    constraints: Constraints,
    required_clearance: float,
) -> list[Point]:
    """Drop redundant intermediate waypoints lying on the straight line of neighbors."""
    if len(waypoints) <= 2:
        return waypoints
    cleaned = [waypoints[0]]
    for idx in range(1, len(waypoints) - 1):
        prev_pt = cleaned[-1]
        curr_pt = waypoints[idx]
        next_pt = waypoints[idx + 1]
        seg_len = point_distance(prev_pt, next_pt)
        d1 = point_distance(prev_pt, curr_pt)
        d2 = point_distance(curr_pt, next_pt)
        if d1 <= 1e-9 or d2 <= 1e-9:
            continue
        if (
            seg_len > 1e-9
            and abs((d1 + d2) - seg_len) <= 1e-7
            and _segment_valid(prev_pt, next_pt, constraints, required_clearance)
        ):
            continue
        cleaned.append(curr_pt)
    cleaned.append(waypoints[-1])
    return cleaned


def _shortcut_path(
    waypoints: Sequence[Point],
    constraints: Constraints,
    required_clearance: float,
    *,
    avoid_samples: Sequence[FloatArray] = (),
    min_separation_m: float = 0.0,
) -> list[Point]:
    """Greedily shortcut segments while preserving validity, same obstacle side, and separation."""
    pts = list(waypoints)
    i = 0
    while i < len(pts) - 2:
        replaced = False
        for j in range(len(pts) - 1, i + 1, -1):
            if not _segment_valid(pts[i], pts[j], constraints, required_clearance):
                continue
            if not _same_side_of_obstacles(
                pts[i : j + 1],
                pts[i],
                pts[j],
                constraints.obstacles,
                required_clearance,
            ):
                continue
            candidate = pts[: i + 1] + pts[j:]
            if not _preserves_avoidance(candidate, avoid_samples, min_separation_m):
                continue
            pts = candidate
            replaced = True
            break
        if not replaced:
            i += 1
    return _remove_collinear_waypoints(pts, constraints, required_clearance)


def _project_onto_segment(point: Point, a: Point, b: Point) -> Point:
    """Return closest point on segment [a, b] to point."""
    dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
    denom = dx * dx + dy * dy + dz * dz
    if denom <= 1e-18:
        return a
    t = (
        (point.x - a.x) * dx + (point.y - a.y) * dy + (point.z - a.z) * dz
    ) / denom
    t = min(max(t, 0.0), 1.0)
    return interpolate_segment(a, b, t)


def _pull_waypoints_in(
    waypoints: Sequence[Point],
    constraints: Constraints,
    required_clearance: float,
    *,
    avoid_samples: Sequence[FloatArray] = (),
    min_separation_m: float = 0.0,
) -> list[Point]:
    """Pull each interior waypoint toward neighbors' chord to shorten valid path."""
    pts = list(waypoints)
    if len(pts) <= 2:
        return pts

    for _ in range(3):
        changed = False
        for idx in range(1, len(pts) - 1):
            prev_pt = pts[idx - 1]
            curr_pt = pts[idx]
            next_pt = pts[idx + 1]
            target = _project_onto_segment(curr_pt, prev_pt, next_pt)
            if point_distance(curr_pt, target) <= 1e-5:
                continue

            def is_valid_pull(cand: Point) -> bool:
                if not (
                    _segment_valid(prev_pt, cand, constraints, required_clearance)
                    and _segment_valid(cand, next_pt, constraints, required_clearance)
                ):
                    return False
                mid1_old = interpolate_segment(prev_pt, curr_pt, 0.5)
                mid1_new = interpolate_segment(prev_pt, cand, 0.5)
                mid2_old = interpolate_segment(curr_pt, next_pt, 0.5)
                mid2_new = interpolate_segment(cand, next_pt, 0.5)
                for obs in constraints.obstacles:
                    for p_old, p_new in (
                        (curr_pt, cand),
                        (mid1_old, mid1_new),
                        (mid2_old, mid2_new),
                    ):
                        if segment_enters_box_interior(p_old, p_new, obs, tolerance=TOLERANCE_M):
                            return False
                        if (
                            required_clearance > TOLERANCE_M
                            and segment_to_box_distance(p_old, p_new, obs) <= TOLERANCE_M
                        ):
                            return False
                if avoid_samples:
                    trial = pts[:idx] + [cand] + pts[idx + 1 :]
                    if not _preserves_avoidance(trial, avoid_samples, min_separation_m):
                        return False
                return True

            if is_valid_pull(target):
                pts[idx] = target
                changed = True
                continue

            lo_a, hi_a = 0.0, 1.0
            best_pt: Point | None = None
            for _ in range(12):
                mid_a = 0.5 * (lo_a + hi_a)
                cand = interpolate_segment(curr_pt, target, mid_a)
                if is_valid_pull(cand):
                    best_pt = cand
                    lo_a = mid_a
                else:
                    hi_a = mid_a
            if best_pt is not None and point_distance(curr_pt, best_pt) > 1e-4:
                pts[idx] = best_pt
                changed = True

        pts = _remove_collinear_waypoints(pts, constraints, required_clearance)
        if not changed or len(pts) <= 2:
            break
    return pts


def _reduce_waypoint_count(
    waypoints: list[Point],
    constraints: Constraints,
    required_clearance: float,
) -> list[Point]:
    """Ensure waypoint count does not exceed MAX_WAYPOINTS (30)."""
    pts = list(waypoints)
    while len(pts) > MAX_WAYPOINTS:
        best_idx: int | None = None
        best_delta = math.inf
        for idx in range(1, len(pts) - 1):
            if not _segment_valid(
                pts[idx - 1], pts[idx + 1], constraints, required_clearance
            ):
                continue
            old_len = point_distance(pts[idx - 1], pts[idx]) + point_distance(
                pts[idx], pts[idx + 1]
            )
            new_len = point_distance(pts[idx - 1], pts[idx + 1])
            delta = new_len - old_len
            if delta < best_delta:
                best_delta = delta
                best_idx = idx
        if best_idx is None:
            break
        pts.pop(best_idx)
    return pts


def _postprocess_path(
    raw_waypoints: Sequence[Point],
    constraints: Constraints,
    required_clearance: float,
    *,
    strategy: str,
    avoid_samples: Sequence[FloatArray] = (),
    min_separation_m: float = 0.0,
) -> Route | None:
    """Shortcut, pull waypoints in, enforce <= 30 waypoints, and check constraints."""
    if len(raw_waypoints) < 2:
        return None

    # Snap exact start and goal endpoints.
    pts = [constraints.start, *raw_waypoints[1:-1], constraints.goal]
    pts = _shortcut_path(
        pts,
        constraints,
        required_clearance,
        avoid_samples=avoid_samples,
        min_separation_m=min_separation_m,
    )
    pts = _pull_waypoints_in(
        pts,
        constraints,
        required_clearance,
        avoid_samples=avoid_samples,
        min_separation_m=min_separation_m,
    )
    pts = _shortcut_path(
        pts,
        constraints,
        required_clearance,
        avoid_samples=avoid_samples,
        min_separation_m=min_separation_m,
    )
    pts = _reduce_waypoint_count(pts, constraints, required_clearance)

    candidate = Route(waypoints=tuple(pts), strategy=strategy)
    if len(candidate.waypoints) > MAX_WAYPOINTS:
        return None
    if not validate(candidate, constraints).is_valid:
        return None
    return candidate


def _is_duplicate_or_too_close(
    candidate: Route,
    existing_samples: list[FloatArray],
    min_sep: float,
) -> bool:
    """Return True if candidate is within min_sep of any already collected candidate."""
    if not existing_samples:
        return False
    cand_samples = sample_route_points(candidate, step_m=DISTINCT_STEP_M)
    return any(
        not samples_are_distinct(cand_samples, prev, threshold_m=min_sep)
        for prev in existing_samples
    )


def _find_single_path(
    constraints: Constraints,
    required_clearance: float,
    *,
    strategy: str,
    finer_lattice: bool = False,
    avoid_samples: Sequence[FloatArray] = (),
    avoid_segments: SegmentData | None = None,
    avoid_radius_m: float = _DEFAULT_AVOID_RADIUS_M,
    min_separation_m: float = 1.65,
    node_allowed: Callable[[Point], bool] | None = None,
    deadline: float | None = None,
) -> Route | None:
    """Build lattice, solve A*, and post-process into a valid Route if feasible."""
    if not _endpoints_are_valid(constraints, required_clearance):
        return None
    if point_distance(constraints.start, constraints.goal) > constraints.max_distance + TOLERANCE_M:
        return None

    axes = _build_lattice(
        constraints,
        required_clearance,
        finer_lattice=finer_lattice,
    )
    raw_path = _astar_lattice(
        constraints,
        axes,
        required_clearance,
        avoid_samples=avoid_samples,
        avoid_segments=avoid_segments,
        avoid_radius_m=avoid_radius_m,
        node_allowed=node_allowed,
        max_path_len=constraints.max_distance,
        deadline=deadline,
    )
    if raw_path is None:
        return None
    return _postprocess_path(
        raw_path,
        constraints,
        required_clearance,
        strategy=strategy,
        avoid_samples=avoid_samples,
        min_separation_m=min_separation_m,
    )


def _reference_obstacle(constraints: Constraints) -> Box | None:
    """Return the obstacle closest to or blocking segment [start, goal]."""
    if not constraints.obstacles:
        return None
    return min(
        constraints.obstacles,
        key=lambda obs: (
            segment_to_box_distance(constraints.start, constraints.goal, obs),
            obs.id or "",
        ),
    )


def _side_via_candidates(
    obs: Box,
    side: SideName,
    constraints: Constraints,
    required_clearance: float,
) -> list[Point]:
    """Generate generic candidate via-points on a requested side of an obstacle."""
    z_max = _effective_z_max(constraints)
    cx = min(max(0.5 * (obs.min_point.x + obs.max_point.x), constraints.bounds.min_point.x), constraints.bounds.max_point.x)
    cy = min(max(0.5 * (obs.min_point.y + obs.max_point.y), constraints.bounds.min_point.y), constraints.bounds.max_point.y)
    cz = min(max(constraints.start.z, constraints.bounds.min_point.z), z_max)

    obs_span = max(
        obs.max_point.x - obs.min_point.x,
        obs.max_point.y - obs.min_point.y,
        1.0,
    )
    offsets = (0.0, max(1.2, 0.05 * obs_span), max(2.5, 0.15 * obs_span))
    points: list[Point] = []
    for extra in offsets:
        clr = required_clearance + extra
        if side == "+y":
            pt = Point(cx, obs.max_point.y + clr, cz)
        elif side == "-y":
            pt = Point(cx, obs.min_point.y - clr, cz)
        elif side == "+z":
            pt = Point(cx, cy, obs.max_point.z + clr)
        elif side == "-z":
            pt = Point(cx, cy, obs.min_point.z - clr)
        elif side == "+x":
            pt = Point(obs.max_point.x + clr, cy, cz)
        elif side == "-x":
            pt = Point(obs.min_point.x - clr, cy, cz)
        else:
            continue

        if (
            point_in_box(pt, constraints.bounds, tolerance=TOLERANCE_M)
            and pt.z <= z_max + TOLERANCE_M
            and all(
                point_to_box_distance(pt, o) >= required_clearance - TOLERANCE_M
                and not point_strictly_inside_box(pt, o, tolerance=TOLERANCE_M)
                for o in constraints.obstacles
            )
        ):
            points.append(pt)
    return points


def _plan_side_detour(
    constraints: Constraints,
    required_clearance: float,
    side: SideName,
    *,
    finer_lattice: bool,
    avoid_samples: Sequence[FloatArray],
    avoid_segments: SegmentData | None,
    avoid_radius_m: float,
    deadline: float | None,
) -> list[Route]:
    """Plan routes passing via one or all cardinal sides of the nearest/blocking obstacle."""
    obs = _reference_obstacle(constraints)
    if obs is None:
        route = _find_single_path(
            constraints,
            required_clearance,
            strategy=f"side_detour:{side}",
            finer_lattice=finer_lattice,
            avoid_samples=avoid_samples,
            avoid_segments=avoid_segments,
            avoid_radius_m=avoid_radius_m,
            deadline=deadline,
        )
        return [route] if route is not None else []

    sides_to_try = _ALL_SIDES if side == "auto" else (side,)
    axes = _build_lattice(
        constraints,
        required_clearance,
        finer_lattice=finer_lattice,
    )
    results: list[Route] = []
    local_samples = list(avoid_samples)
    local_segments = avoid_segments

    for s_name in sides_to_try:
        if deadline is not None and time.monotonic() > deadline:
            break
        vias = _side_via_candidates(obs, s_name, constraints, required_clearance)
        for via in vias:
            if deadline is not None and time.monotonic() > deadline:
                break
            d_to_via = point_distance(constraints.start, via)
            d_from_via = point_distance(via, constraints.goal)
            if d_to_via + d_from_via > constraints.max_distance + TOLERANCE_M:
                continue

            # Extend lattice with the via-point coordinates if needed.
            via_axes = (
                _merge_axis_coords(
                    [*axes[0], via.x],
                    [],
                    constraints.bounds.min_point.x,
                    constraints.bounds.max_point.x,
                    max_coords=46,
                    anchors=(constraints.start.x, constraints.goal.x, via.x),
                ),
                _merge_axis_coords(
                    [*axes[1], via.y],
                    [],
                    constraints.bounds.min_point.y,
                    constraints.bounds.max_point.y,
                    max_coords=46,
                    anchors=(constraints.start.y, constraints.goal.y, via.y),
                ),
                _merge_axis_coords(
                    [*axes[2], via.z],
                    [],
                    constraints.bounds.min_point.z,
                    _effective_z_max(constraints),
                    max_coords=46,
                    anchors=(constraints.start.z, constraints.goal.z, via.z),
                ),
            )
            leg1 = _astar_lattice(
                constraints,
                via_axes,
                required_clearance,
                start_point=constraints.start,
                goal_point=via,
                avoid_samples=local_samples,
                avoid_segments=local_segments,
                avoid_radius_m=avoid_radius_m,
                max_path_len=constraints.max_distance - d_from_via,
                deadline=deadline,
            )
            if leg1 is None:
                continue
            leg1_len = sum(point_distance(leg1[k], leg1[k + 1]) for k in range(len(leg1) - 1))
            leg2 = _astar_lattice(
                constraints,
                via_axes,
                required_clearance,
                start_point=via,
                goal_point=constraints.goal,
                avoid_samples=local_samples,
                avoid_segments=local_segments,
                avoid_radius_m=avoid_radius_m,
                max_path_len=constraints.max_distance - leg1_len,
                deadline=deadline,
            )
            if leg2 is None:
                continue

            combined = leg1 + leg2[1:]
            route = _postprocess_path(
                combined,
                constraints,
                required_clearance,
                strategy=f"side_detour:{s_name}",
                avoid_samples=local_samples,
                min_separation_m=1.65,
            )
            if route is not None and not _is_duplicate_or_too_close(
                route, local_samples, 1.5
            ):
                results.append(route)
                local_samples.append(sample_route_points(route, step_m=DISTINCT_STEP_M))
                extra_segs = extract_route_segment_tuples((route,))
                local_segments = (local_segments or ()) + extra_segs
                break
    return results


def _max_clearance_binary_search(
    constraints: Constraints,
    lo_clearance: float,
    *,
    finer_lattice: bool = False,
    avoid_samples: Sequence[FloatArray] = (),
    avoid_segments: SegmentData | None = None,
    avoid_radius_m: float = _DEFAULT_AVOID_RADIUS_M,
    min_separation_m: float = 1.65,
    deadline: float | None = None,
) -> Route | None:
    """Binary search largest achievable clearance threshold within max_distance."""
    if not constraints.obstacles:
        return _find_single_path(
            constraints,
            lo_clearance,
            strategy="clearance",
            finer_lattice=finer_lattice,
            avoid_samples=avoid_samples,
            avoid_segments=avoid_segments,
            avoid_radius_m=avoid_radius_m,
            min_separation_m=min_separation_m,
            deadline=deadline,
        )

    d_start = min(point_to_box_distance(constraints.start, obs) for obs in constraints.obstacles)
    d_goal = min(point_to_box_distance(constraints.goal, obs) for obs in constraints.obstacles)
    hi = min(d_start, d_goal)
    if hi < lo_clearance - TOLERANCE_M:
        return None
    hi = max(lo_clearance, hi)

    # Probe exact theoretical upper bound first.
    best_route = _find_single_path(
        constraints,
        hi,
        strategy="clearance",
        finer_lattice=finer_lattice,
        avoid_samples=avoid_samples,
        avoid_segments=avoid_segments,
        avoid_radius_m=avoid_radius_m,
        min_separation_m=min_separation_m,
        deadline=deadline,
    )
    if best_route is not None:
        return best_route

    # Check lower bound before searching.
    best_route = _find_single_path(
        constraints,
        lo_clearance,
        strategy="clearance",
        finer_lattice=finer_lattice,
        avoid_samples=avoid_samples,
        avoid_segments=avoid_segments,
        avoid_radius_m=avoid_radius_m,
        min_separation_m=min_separation_m,
        deadline=deadline,
    )
    if best_route is None:
        return None

    lo = lo_clearance
    for _ in range(14):
        if deadline is not None and time.monotonic() > deadline:
            break
        if hi - lo <= 0.002:
            break
        mid = 0.5 * (lo + hi)
        cand = _find_single_path(
            constraints,
            mid,
            strategy="clearance",
            finer_lattice=finer_lattice,
            avoid_samples=avoid_samples,
            avoid_segments=avoid_segments,
            avoid_radius_m=avoid_radius_m,
            min_separation_m=min_separation_m,
            deadline=deadline,
        )
        if cand is not None:
            best_route = cand
            lo = mid
        else:
            hi = mid
    return best_route


def generate_routes(
    constraints: Constraints,
    *,
    strategy: StrategyName = "shortest",
    avoid_routes: Sequence[Route] = (),
    avoid_radius_m: float = _DEFAULT_AVOID_RADIUS_M,
    side: SideName = "auto",
    min_clearance: float | None = None,
    finer_lattice: bool = False,
    max_candidates: int = 3,
    time_limit_s: float = 5.0,
) -> list[Route]:
    """Generate deterministic candidate routes (unvalidated) under a chosen strategy.

    Returned ``Route`` objects intentionally leave ``validation=None`` so
    ``validator.evaluate_route`` remains the sole validation authority.
    """
    if max_candidates <= 0:
        return []

    deadline = time.monotonic() + max(0.1, time_limit_s)
    req_clearance = (
        constraints.clearance
        if min_clearance is None
        else max(constraints.clearance, min_clearance)
    )
    straight_dist = point_distance(constraints.start, constraints.goal)
    target_sep = max(1.65, avoid_radius_m, min(0.05 * straight_dist, 25.0))

    if strategy == "direct":
        return [Route(waypoints=(constraints.start, constraints.goal), strategy="direct")]

    use_finer = finer_lattice or (strategy == "finer_lattice")
    candidates: list[Route] = []
    known_routes: list[Route] = list(avoid_routes)
    known_samples: list[FloatArray] = [
        sample_route_points(r, step_m=DISTINCT_STEP_M) for r in known_routes
    ]
    known_segments: SegmentData = extract_route_segment_tuples(known_routes)

    def _record_route(route: Route) -> None:
        nonlocal known_segments
        candidates.append(route)
        known_routes.append(route)
        known_samples.append(sample_route_points(route, step_m=DISTINCT_STEP_M))
        known_segments = known_segments + extract_route_segment_tuples((route,))

    if strategy == "side_detour":
        return _plan_side_detour(
            constraints,
            req_clearance,
            side,
            finer_lattice=use_finer,
            avoid_samples=known_samples,
            avoid_segments=known_segments,
            avoid_radius_m=target_sep,
            deadline=deadline,
        )[:max_candidates]

    if strategy == "clearance":
        while len(candidates) < max_candidates and time.monotonic() <= deadline:
            route = _max_clearance_binary_search(
                constraints,
                req_clearance,
                finer_lattice=use_finer,
                avoid_samples=known_samples,
                avoid_segments=known_segments,
                avoid_radius_m=target_sep,
                min_separation_m=1.65,
                deadline=deadline,
            )
            if route is None or _is_duplicate_or_too_close(route, known_samples, 1.5):
                break
            _record_route(route)
        if len(candidates) < max_candidates and time.monotonic() <= deadline:
            extra = _plan_side_detour(
                constraints,
                req_clearance,
                "auto",
                finer_lattice=use_finer,
                avoid_samples=known_samples,
                avoid_segments=known_segments,
                avoid_radius_m=target_sep,
                deadline=deadline,
            )
            for r in extra:
                if len(candidates) >= max_candidates:
                    break
                if not _is_duplicate_or_too_close(r, known_samples, 1.5):
                    _record_route(r)
        return candidates

    # Strategies: "shortest", "avoid_routes", "finer_lattice"
    while len(candidates) < max_candidates and time.monotonic() <= deadline:
        route = _find_single_path(
            constraints,
            req_clearance,
            strategy=strategy,
            finer_lattice=use_finer,
            avoid_samples=known_samples,
            avoid_segments=known_segments,
            avoid_radius_m=target_sep,
            min_separation_m=1.65,
            deadline=deadline,
        )
        if route is None or _is_duplicate_or_too_close(route, known_samples, 1.5):
            break
        _record_route(route)

    if len(candidates) < max_candidates and time.monotonic() <= deadline:
        extra = _plan_side_detour(
            constraints,
            req_clearance,
            "auto",
            finer_lattice=use_finer,
            avoid_samples=known_samples,
            avoid_segments=known_segments,
            avoid_radius_m=target_sep,
            deadline=deadline,
        )
        for r in extra:
            if len(candidates) >= max_candidates:
                break
            if not _is_duplicate_or_too_close(r, known_samples, 1.5):
                _record_route(r)

    return candidates
