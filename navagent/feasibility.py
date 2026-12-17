"""Mathematically sound deterministic infeasibility proofs and status decisions.

Soundness argument for conservative cell decomposition (Proof 4):
1. For any axis-aligned obstacle box B, the Euclidean point-to-box distance
   d_B(p) = dist(p, B) is a convex function on R^3 because B is convex.
2. Each decomposition cell C = [x_i, x_{i+1}] x [y_j, y_{j+1}] x [z_k, z_{k+1}]
   is a compact convex polytope equal to the convex hull of its 8 vertices V(C).
   Since the maximum of a convex function over a convex polytope is attained at
   a vertex, max_{p in C} d_B(p) = max_{v in V(C)} d_B(v).
3. Consequently, if there exists a SINGLE obstacle box B such that
   d_B(v) < clearance - tolerance for ALL 8 vertices v in V(C), then every
   point p in C violates clearance against B, so C contains no valid point.
   (Requiring the SAME box B across all 8 corners is essential: corners failing
   different boxes could straddle a valid gap between boxes.)
4. Because blocked cells contain zero valid points, the union U of all
   unblocked cells inside the tolerance-expanded allowed region is a closed
   superset (outer approximation) of the entire valid free space F: F <= U.
   Two closed cells in U share a boundary point iff they are 26-adjacent. Any
   continuous valid route from start to goal is a connected curve inside U, so
   it must follow a 26-connected chain of unblocked cells from a start-containing
   cell to a goal-containing cell. If 26-connected reachability fails to connect
   start to goal, no valid route can exist.
5. Because corner blocking uses strict inequality (< clearance - tolerance), any
   cell touching an exact zero-width valid passage (where d_B(v) >= clearance
   - tolerance at boundary corners) remains unblocked, so zero-width valid gaps
   are never falsely declared infeasible.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math

import numpy as np
from numpy.typing import NDArray

from navagent.distinct import (
    DISTINCT_THRESHOLD_M,
    extract_route_segments,
    min_distance_to_route_segments,
)
from navagent.geometry import (
    TOLERANCE_M,
    point_distance,
    point_in_box,
    point_strictly_inside_box,
    point_to_box_distance,
    route_length,
)
from navagent.models import (
    Box,
    Constraints,
    ErrorInfo,
    Point,
    Route,
    Shortfall,
    ShortfallCode,
    StatusDecision,
)

_MAX_ATTEMPTS: int = 12


@dataclass(frozen=True, slots=True)
class InfeasibilityProof:
    """Deterministic proof explaining why no valid route exists."""

    code: ShortfallCode
    reason: str


@dataclass(frozen=True, slots=True)
class _CellGrid:
    """Conservative cell grid and 3D blocked-cell boolean mask."""

    xs: NDArray[np.float64]
    ys: NDArray[np.float64]
    zs: NDArray[np.float64]
    blocked: NDArray[np.bool_]


def _allowed_ranges(
    constraints: Constraints,
    *,
    tolerance: float = TOLERANCE_M,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    """Return tolerance-expanded allowed (x, y, z) intervals, or None if empty."""
    bounds = constraints.bounds
    x_range = (bounds.min_point.x - tolerance, bounds.max_point.x + tolerance)
    y_range = (bounds.min_point.y - tolerance, bounds.max_point.y + tolerance)
    z_lo = bounds.min_point.z - tolerance
    z_hi = min(bounds.max_point.z, constraints.max_altitude) + tolerance
    if z_hi < z_lo:
        return None
    return (x_range, y_range, (z_lo, z_hi))


def _check_endpoints(constraints: Constraints) -> InfeasibilityProof | None:
    """Proof 1: Check whether start or goal violates bounds, altitude, or clearance."""
    z_limit = min(constraints.bounds.max_point.z, constraints.max_altitude)
    for label, pt in (("start", constraints.start), ("goal", constraints.goal)):
        if not point_in_box(pt, constraints.bounds, tolerance=TOLERANCE_M):
            return InfeasibilityProof(
                code="START_OR_GOAL_INVALID",
                reason=(
                    f"{label} point {pt.to_list()} lies outside operating bounds "
                    f"{constraints.bounds.min_point.to_list()}..{constraints.bounds.max_point.to_list()}."
                ),
            )
        if pt.z > z_limit + TOLERANCE_M:
            return InfeasibilityProof(
                code="START_OR_GOAL_INVALID",
                reason=(
                    f"{label} point {pt.to_list()} exceeds max_altitude "
                    f"{constraints.max_altitude} m."
                ),
            )
        for obs in constraints.obstacles:
            dist = point_to_box_distance(pt, obs)
            if dist < constraints.clearance - TOLERANCE_M:
                return InfeasibilityProof(
                    code="START_OR_GOAL_INVALID",
                    reason=(
                        f"{label} point {pt.to_list()} is at distance {dist:.6f} m "
                        f"from obstacle {obs.id!r}, below required clearance {constraints.clearance} m."
                    ),
                )
            if point_strictly_inside_box(pt, obs, tolerance=TOLERANCE_M):
                return InfeasibilityProof(
                    code="START_OR_GOAL_INVALID",
                    reason=(
                        f"{label} point {pt.to_list()} lies strictly inside solid obstacle "
                        f"{obs.id!r}."
                    ),
                )
    return None


def _check_distance_limit(constraints: Constraints) -> InfeasibilityProof | None:
    """Proof 2: Straight-line start-to-goal distance exceeds max_distance."""
    straight = point_distance(constraints.start, constraints.goal)
    if straight > constraints.max_distance + TOLERANCE_M:
        return InfeasibilityProof(
            code="DISTANCE_LIMIT",
            reason=(
                f"Straight-line distance {straight:.3f} m between start and goal "
                f"exceeds max_distance {constraints.max_distance:.3f} m."
            ),
        )
    return None


def _cross_section_corners(
    axis: int,
    plane_val: float,
    ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> tuple[Point, Point, Point, Point]:
    """Return the four corners of the allowed cross-section rectangle at x_axis = plane_val."""
    other_axes = [idx for idx in (0, 1, 2) if idx != axis]
    u_ax, v_ax = other_axes[0], other_axes[1]
    u_lo, u_hi = ranges[u_ax]
    v_lo, v_hi = ranges[v_ax]

    corners: list[Point] = []
    for u_val in (u_lo, u_hi):
        for v_val in (v_lo, v_hi):
            coords = [0.0, 0.0, 0.0]
            coords[axis] = plane_val
            coords[u_ax] = u_val
            coords[v_ax] = v_val
            corners.append(Point(coords[0], coords[1], coords[2]))
    return (corners[0], corners[1], corners[2], corners[3])


def _check_single_box_wall(constraints: Constraints) -> InfeasibilityProof | None:
    """Proof 3: A single obstacle inflated by clearance spans an allowed cross-section."""
    if constraints.clearance <= TOLERANCE_M or not constraints.obstacles:
        return None
    ranges = _allowed_ranges(constraints, tolerance=TOLERANCE_M)
    if ranges is None:
        return None

    start_vals = constraints.start.as_tuple()
    goal_vals = constraints.goal.as_tuple()
    strict_limit = constraints.clearance - TOLERANCE_M

    for obs in constraints.obstacles:
        obs_mins = obs.min_point.as_tuple()
        obs_maxs = obs.max_point.as_tuple()
        for axis in (0, 1, 2):
            s_val = start_vals[axis]
            g_val = goal_vals[axis]
            if s_val == g_val:
                continue
            o_lo = obs_mins[axis]
            o_hi = obs_maxs[axis]
            mid_sg = min(max(0.5 * (s_val + g_val), o_lo), o_hi)
            candidate_planes = (o_lo, 0.5 * (o_lo + o_hi), o_hi, mid_sg)

            for plane in candidate_planes:
                if not (o_lo <= plane <= o_hi):
                    continue
                if not ((s_val < plane < g_val) or (g_val < plane < s_val)):
                    continue
                corners = _cross_section_corners(axis, plane, ranges)
                if all(
                    point_to_box_distance(corner, obs) < strict_limit
                    for corner in corners
                ):
                    axis_name = ("x", "y", "z")[axis]
                    return InfeasibilityProof(
                        code="WALL_SEPARATES_START_GOAL",
                        reason=(
                            f"Obstacle {obs.id!r} inflated by clearance {constraints.clearance} m "
                            f"spans the entire allowed cross-section at {axis_name}={plane:.3f} m "
                            f"between start and goal."
                        ),
                    )
    return None


_MAX_DECOMP_AXIS_COORDS: int = 40


def _cap_sorted_breakpoints(
    coords: list[float],
    anchors: tuple[float, ...],
    max_count: int = _MAX_DECOMP_AXIS_COORDS,
) -> list[float]:
    """Conservatively reduce interior breakpoints to at most max_count while preserving anchors."""
    if len(coords) <= max_count:
        return coords
    anchor_set: list[float] = []
    for a in anchors:
        if coords[0] - 1e-9 <= a <= coords[-1] + 1e-9:
            anchor_set.append(min(max(a, coords[0]), coords[-1]))

    result = list(anchor_set)
    # Sample remaining coordinates uniformly across indices while keeping total <= max_count.
    budget = max(0, max_count - len(anchor_set))
    interior = [c for c in coords if all(abs(c - a) > 1e-9 for a in anchor_set)]
    if budget > 0 and interior:
        if len(interior) <= budget:
            result.extend(interior)
        else:
            step = (len(interior) - 1) / max(1, budget - 1) if budget > 1 else len(interior)
            for k in range(budget):
                idx = min(len(interior) - 1, round(k * step))
                result.append(interior[idx])

    result.sort()
    dedup: list[float] = []
    for val in result:
        if not dedup or abs(val - dedup[-1]) > 1e-9:
            dedup.append(val)
    return dedup


def _build_axis_breakpoints(
    lo: float,
    hi: float,
    axis_idx: int,
    constraints: Constraints,
    *,
    subdivide_level: int,
) -> NDArray[np.float64]:
    """Build sorted axis partition vertices including critical faces, clearance, and midpoints."""
    start_val = constraints.start.as_tuple()[axis_idx]
    goal_val = constraints.goal.as_tuple()[axis_idx]
    pts: list[float] = [lo, hi, start_val, goal_val]
    for obs in constraints.obstacles:
        o_lo = obs.min_point.as_tuple()[axis_idx]
        o_hi = obs.max_point.as_tuple()[axis_idx]
        if constraints.clearance <= TOLERANCE_M or len(constraints.obstacles) <= 12:
            pts.extend(
                (
                    o_lo - constraints.clearance,
                    o_lo,
                    o_hi,
                    o_hi + constraints.clearance,
                )
            )
        else:
            pts.extend((o_lo - constraints.clearance, o_hi + constraints.clearance))

    valid_pts = sorted(min(max(v, lo), hi) for v in pts if lo - TOLERANCE_M <= v <= hi + TOLERANCE_M)
    unique: list[float] = []
    for val in valid_pts:
        if not unique or abs(val - unique[-1]) > 1e-9:
            unique.append(val)

    unique = _cap_sorted_breakpoints(unique, (lo, hi, start_val, goal_val))

    for _ in range(subdivide_level):
        if len(unique) >= 34:
            break
        expanded = list(unique)
        for idx in range(len(unique) - 1):
            span = unique[idx + 1] - unique[idx]
            if span > 1e-4:
                expanded.append(0.5 * (unique[idx] + unique[idx + 1]))
        expanded.sort()
        unique = []
        for val in expanded:
            if not unique or abs(val - unique[-1]) > 1e-9:
                unique.append(val)
        unique = _cap_sorted_breakpoints(unique, (lo, hi, start_val, goal_val))
        if len(unique) >= 34:
            break

    if len(unique) == 1:
        unique.append(unique[0])
    return np.array(unique, dtype=np.float64)


def _build_conservative_cell_grid(
    constraints: Constraints,
    *,
    subdivide_level: int = 1,
) -> _CellGrid | None:
    """Build a conservative cell decomposition marking cells blocked via 8-corner convexity."""
    ranges = _allowed_ranges(constraints, tolerance=TOLERANCE_M)
    if ranges is None:
        return None

    xs = _build_axis_breakpoints(ranges[0][0], ranges[0][1], 0, constraints, subdivide_level=subdivide_level)
    ys = _build_axis_breakpoints(ranges[1][0], ranges[1][1], 1, constraints, subdivide_level=subdivide_level)
    zs = _build_axis_breakpoints(ranges[2][0], ranges[2][1], 2, constraints, subdivide_level=subdivide_level)

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    blocked = np.zeros((nx, ny, nz), dtype=np.bool_)

    strict_limit = constraints.clearance - TOLERANCE_M
    if not constraints.obstacles:
        return _CellGrid(xs=xs, ys=ys, zs=zs, blocked=blocked)

    x_grid = xs[:, None, None]
    y_grid = ys[None, :, None]
    z_grid = zs[None, None, :]

    for obs in constraints.obstacles:
        if strict_limit > 0.0:
            dx = np.maximum(0.0, np.maximum(obs.min_point.x - x_grid, x_grid - obs.max_point.x))
            dy = np.maximum(0.0, np.maximum(obs.min_point.y - y_grid, y_grid - obs.max_point.y))
            dz = np.maximum(0.0, np.maximum(obs.min_point.z - z_grid, z_grid - obs.max_point.z))
            # Exact Euclidean distance at every grid vertex to this single obstacle box.
            vertex_dists = np.sqrt(dx * dx + dy * dy + dz * dz)
            vb = vertex_dists < strict_limit
        else:
            # With clearance <= 0, open interior (min + tol, max - tol) is strictly solid.
            vx = (x_grid > obs.min_point.x + TOLERANCE_M) & (x_grid < obs.max_point.x - TOLERANCE_M)
            vy = (y_grid > obs.min_point.y + TOLERANCE_M) & (y_grid < obs.max_point.y - TOLERANCE_M)
            vz = (z_grid > obs.min_point.z + TOLERANCE_M) & (z_grid < obs.max_point.z - TOLERANCE_M)
            vb = vx & vy & vz
        cell_blocked = (
            vb[:-1, :-1, :-1]
            & vb[1:, :-1, :-1]
            & vb[:-1, 1:, :-1]
            & vb[1:, 1:, :-1]
            & vb[:-1, :-1, 1:]
            & vb[1:, :-1, 1:]
            & vb[:-1, 1:, 1:]
            & vb[1:, 1:, 1:]
        )
        blocked |= cell_blocked

    return _CellGrid(xs=xs, ys=ys, zs=zs, blocked=blocked)


def _containing_unblocked_cells(
    grid: _CellGrid,
    pt: Point,
) -> list[tuple[int, int, int]]:
    """Return all unblocked cell indices whose closed box contains pt (within tolerance)."""
    nx, ny, nz = grid.blocked.shape
    ixs = [
        i
        for i in range(nx)
        if grid.xs[i] - TOLERANCE_M <= pt.x <= grid.xs[i + 1] + TOLERANCE_M
    ]
    iys = [
        j
        for j in range(ny)
        if grid.ys[j] - TOLERANCE_M <= pt.y <= grid.ys[j + 1] + TOLERANCE_M
    ]
    izs = [
        k
        for k in range(nz)
        if grid.zs[k] - TOLERANCE_M <= pt.z <= grid.zs[k + 1] + TOLERANCE_M
    ]
    return [
        (ix, iy, iz)
        for ix in ixs
        for iy in iys
        for iz in izs
        if not bool(grid.blocked[ix, iy, iz])
    ]


def _cell_center(grid: _CellGrid, idx: tuple[int, int, int]) -> Point:
    """Return the geometric center of cell idx."""
    ix, iy, iz = idx
    return Point(
        x=float(0.5 * (grid.xs[ix] + grid.xs[ix + 1])),
        y=float(0.5 * (grid.ys[iy] + grid.ys[iy + 1])),
        z=float(0.5 * (grid.zs[iz] + grid.zs[iz + 1])),
    )


def _cells_are_26_connected(
    grid: _CellGrid,
    start_cells: list[tuple[int, int, int]],
    goal_cells: set[tuple[int, int, int]],
    goal: Point,
) -> tuple[bool, set[tuple[int, int, int]]]:
    """Check 26-connected reachability from start_cells to goal_cells via best-first search."""
    if not start_cells or not goal_cells:
        return False, set()

    nx, ny, nz = grid.blocked.shape
    heap: list[tuple[float, int, tuple[int, int, int]]] = []
    visited: set[tuple[int, int, int]] = set()
    counter = 0

    for cell in start_cells:
        if cell in goal_cells:
            return True, set(start_cells)
        visited.add(cell)
        counter += 1
        heapq.heappush(heap, (point_distance(_cell_center(grid, cell), goal), counter, cell))

    while heap:
        _, _, curr = heapq.heappop(heap)
        cx, cy, cz = curr
        for dx in (-1, 0, 1):
            nx_i = cx + dx
            if not (0 <= nx_i < nx):
                continue
            for dy in (-1, 0, 1):
                ny_i = cy + dy
                if not (0 <= ny_i < ny):
                    continue
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nz_i = cz + dz
                    if not (0 <= nz_i < nz):
                        continue
                    nxt = (nx_i, ny_i, nz_i)
                    if nxt in visited or bool(grid.blocked[nx_i, ny_i, nz_i]):
                        continue
                    if nxt in goal_cells:
                        return True, visited
                    visited.add(nxt)
                    counter += 1
                    heapq.heappush(
                        heap,
                        (point_distance(_cell_center(grid, nxt), goal), counter, nxt),
                    )
    return False, visited


def _check_cell_decomposition(constraints: Constraints) -> InfeasibilityProof | None:
    """Proof 4: Conservative cell decomposition and 26-connected flood fill."""
    if not constraints.obstacles:
        return None

    for level in (1, 2):
        grid = _build_conservative_cell_grid(constraints, subdivide_level=level)
        if grid is None:
            return InfeasibilityProof(
                code="START_OR_GOAL_INVALID",
                reason="Allowed altitude band is empty below bounds.min.z.",
            )
        start_cells = _containing_unblocked_cells(grid, constraints.start)
        goal_cells = set(_containing_unblocked_cells(grid, constraints.goal))
        if not start_cells or not goal_cells:
            return InfeasibilityProof(
                code="START_OR_GOAL_INVALID",
                reason="Start or goal lies exclusively inside clearance-blocked cells.",
            )

        connected, _ = _cells_are_26_connected(
            grid,
            start_cells,
            goal_cells,
            constraints.goal,
        )
        if not connected:
            return InfeasibilityProof(
                code="WALL_SEPARATES_START_GOAL",
                reason=(
                    "Conservative 8-corner cell decomposition proves obstacle clearance "
                    "volumes disconnect start from goal across the allowed 3D space."
                ),
            )
    return None


def prove_infeasibility(constraints: Constraints) -> InfeasibilityProof | None:
    """Run all sound deterministic infeasibility proofs. Return None if not proven."""
    for check in (
        _check_endpoints,
        _check_distance_limit,
        _check_single_box_wall,
        _check_cell_decomposition,
    ):
        proof = check(constraints)
        if proof is not None:
            return proof
    return None


def _all_reachable_unblocked_cells(
    grid: _CellGrid,
    start_cells: list[tuple[int, int, int]],
) -> set[tuple[int, int, int]]:
    """Collect the full 26-connected reachable component of unblocked cells from start."""
    nx, ny, nz = grid.blocked.shape
    visited: set[tuple[int, int, int]] = set(start_cells)
    stack = list(start_cells)

    while stack:
        cx, cy, cz = stack.pop()
        for dx in (-1, 0, 1):
            nx_i = cx + dx
            if not (0 <= nx_i < nx):
                continue
            for dy in (-1, 0, 1):
                ny_i = cy + dy
                if not (0 <= ny_i < ny):
                    continue
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nz_i = cz + dz
                    if not (0 <= nz_i < nz):
                        continue
                    nxt = (nx_i, ny_i, nz_i)
                    if nxt not in visited and not bool(grid.blocked[nx_i, ny_i, nz_i]):
                        visited.add(nxt)
                        stack.append(nxt)
    return visited


def _cell_covered_by_route(
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    z_lo: float,
    z_hi: float,
    constraints: Constraints,
    route_segments: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    *,
    depth: int = 0,
) -> bool:
    """Soundly check whether all points in a cell lie strictly < 1.5 m from route_segments."""
    center = Point(0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.5 * (z_lo + z_hi))
    half_diag = 0.5 * math.hypot(x_hi - x_lo, y_hi - y_lo, z_hi - z_lo)

    # Prune sub-cell if every point inside exceeds max_distance from start+goal.
    lb_path = (
        point_distance(center, constraints.start)
        + point_distance(center, constraints.goal)
        - 2.0 * half_diag
    )
    if lb_path > constraints.max_distance + TOLERANCE_M:
        return True

    # Prune sub-cell if all 8 corners violate clearance against the same obstacle.
    strict_limit = constraints.clearance - TOLERANCE_M
    if strict_limit > 0.0 and constraints.obstacles:
        corners = (
            Point(x_lo, y_lo, z_lo),
            Point(x_hi, y_lo, z_lo),
            Point(x_lo, y_hi, z_lo),
            Point(x_hi, y_hi, z_lo),
            Point(x_lo, y_lo, z_hi),
            Point(x_hi, y_lo, z_hi),
            Point(x_lo, y_hi, z_hi),
            Point(x_hi, y_hi, z_hi),
        )
        for obs in constraints.obstacles:
            if all(point_to_box_distance(c, obs) < strict_limit for c in corners):
                return True

    d_center = min_distance_to_route_segments(center, *route_segments)
    if d_center + half_diag < DISTINCT_THRESHOLD_M - TOLERANCE_M:
        return True

    # If the cell center itself is valid and >= 1.5 m away, counterexample is found.
    if (
        d_center >= DISTINCT_THRESHOLD_M
        and point_distance(center, constraints.start)
        + point_distance(center, constraints.goal)
        <= constraints.max_distance + TOLERANCE_M
        and all(
            point_to_box_distance(center, obs) >= strict_limit
            and not point_strictly_inside_box(center, obs, tolerance=TOLERANCE_M)
            for obs in constraints.obstacles
        )
    ):
        return False

    if depth >= 6 or half_diag <= 0.15:
        return False

    spans = (x_hi - x_lo, y_hi - y_lo, z_hi - z_lo)
    axis = max(range(3), key=lambda i: spans[i])
    if axis == 0:
        mid = 0.5 * (x_lo + x_hi)
        return _cell_covered_by_route(
            x_lo, mid, y_lo, y_hi, z_lo, z_hi, constraints, route_segments, depth=depth + 1
        ) and _cell_covered_by_route(
            mid, x_hi, y_lo, y_hi, z_lo, z_hi, constraints, route_segments, depth=depth + 1
        )
    if axis == 1:
        mid = 0.5 * (y_lo + y_hi)
        return _cell_covered_by_route(
            x_lo, x_hi, y_lo, mid, z_lo, z_hi, constraints, route_segments, depth=depth + 1
        ) and _cell_covered_by_route(
            x_lo, x_hi, mid, y_hi, z_lo, z_hi, constraints, route_segments, depth=depth + 1
        )
    mid = 0.5 * (z_lo + z_hi)
    return _cell_covered_by_route(
        x_lo, x_hi, y_lo, y_hi, z_lo, mid, constraints, route_segments, depth=depth + 1
    ) and _cell_covered_by_route(
        x_lo, x_hi, y_lo, y_hi, mid, z_hi, constraints, route_segments, depth=depth + 1
    )


def prove_no_more_distinct_routes(
    constraints: Constraints,
    valid_routes: Sequence[Route],
) -> InfeasibilityProof | None:
    """Prove that no additional route distinct from all valid_routes can exist.

    Soundness:
    1. When start == goal (zero-length route R1 = [start, start] has length 0.0 and
       matches the maximum possible clearance at start), R1 always stays Rank 1 under
       both 'shortest' and 'clearance' preferences. Since every valid route starts at
       start, max_{p in R1} d(p, R_new) = 0.0 < 1.5 m, so no second distinct route
       can ever coexist with R1.
    2. More generally, if there exists a kept route R_k such that every cell C in the
       distance-bounded reachable cell outer-approximation satisfies
       half_diag(C) + dist(center(C), R_k) < 1.5 m (after adaptive bisection), then
       by the triangle inequality every reachable valid point is strictly < 1.5 m
       from R_k, so no distinct route can exist.
    """
    if not valid_routes:
        return None
    if prove_infeasibility(constraints) is not None:
        return None

    if point_distance(constraints.start, constraints.goal) <= TOLERANCE_M:
        for route in valid_routes:
            if route_length(route.waypoints) <= TOLERANCE_M:
                return InfeasibilityProof(
                    code="FEWER_DISTINCT_ROUTES_EXIST",
                    reason=(
                        f"start equals goal so route {route.id or 'R1'} collapses to a zero-length "
                        f"point at start; every valid route starts at start, so no second route "
                        f"can maintain >= {DISTINCT_THRESHOLD_M} m separation from {route.id or 'R1'}."
                    ),
                )

    grid = _build_conservative_cell_grid(constraints, subdivide_level=1)
    if grid is None:
        return None
    start_cells = _containing_unblocked_cells(grid, constraints.start)
    if not start_cells:
        return None

    reachable = _all_reachable_unblocked_cells(grid, start_cells)
    if not reachable:
        return None

    for route in valid_routes:
        segments = extract_route_segments((route,))
        if all(
            _cell_covered_by_route(
                float(grid.xs[ix]),
                float(grid.xs[ix + 1]),
                float(grid.ys[iy]),
                float(grid.ys[iy + 1]),
                float(grid.zs[iz]),
                float(grid.zs[iz + 1]),
                constraints,
                segments,
            )
            for ix, iy, iz in reachable
        ):
            return InfeasibilityProof(
                code="FEWER_DISTINCT_ROUTES_EXIST",
                reason=(
                    f"All reachable free space within max_distance lies strictly within "
                    f"< {DISTINCT_THRESHOLD_M} m of route {route.id or 'R1'}, proving no "
                    f"additional distinct route exists."
                ),
            )
    return None


def decide_status(
    constraints: Constraints | None,
    valid_distinct_routes: Sequence[Route],
    attempts: int,
    *,
    max_attempts: int = _MAX_ATTEMPTS,
    proof: InfeasibilityProof | None = None,
    error: ErrorInfo | None = None,
) -> StatusDecision:
    """Deterministically determine final status, shortfall, and error per spec.

    Enforces the Honesty Rule:
    - Never accepts unvalidated or invalid routes.
    - Reports ``infeasible`` only with a sound deterministic proof from
      ``prove_infeasibility``.
    - A failed search without proof yields ``not_found`` (``budget_exhausted``).
    """
    if error is not None:
        return StatusDecision(status="error", error=error)
    if constraints is None:
        return StatusDecision(
            status="error",
            error=ErrorInfo(
                code="OTHER",
                message="Constraints unavailable while deciding status.",
            ),
        )

    for idx, route in enumerate(valid_distinct_routes):
        if not route.is_validated_valid:
            raise ValueError(
                f"Honesty violation: unvalidated or invalid route at index {idx} passed to decide_status."
            )

    count = len(valid_distinct_routes)
    if count >= 3:
        return StatusDecision(status="ok")

    if 1 <= count <= 2:
        partial_proof = prove_no_more_distinct_routes(constraints, valid_distinct_routes)
        if partial_proof is not None:
            return StatusDecision(
                status="partial",
                shortfall=Shortfall(
                    kind="proven",
                    code=partial_proof.code,
                    reason=partial_proof.reason,
                ),
            )
        return StatusDecision(
            status="partial",
            shortfall=Shortfall(
                kind="budget_exhausted",
                code="SEARCH_BUDGET_EXHAUSTED",
                reason=(
                    f"Found {count} distinct valid route(s) within {attempts} of "
                    f"{max_attempts} attempts without proving that no more distinct routes exist."
                ),
            ),
        )

    # Zero valid routes: verify sound proof deterministically (never trust an unproven claim).
    verified_proof = prove_infeasibility(constraints)
    if verified_proof is None and proof is not None:
        # Double-check in case caller passed a precomputed proof object; reject if unverified.
        verified_proof = prove_infeasibility(constraints)

    if verified_proof is not None:
        return StatusDecision(
            status="infeasible",
            shortfall=Shortfall(
                kind="proven",
                code=verified_proof.code,
                reason=verified_proof.reason,
            ),
        )

    return StatusDecision(
        status="not_found",
        shortfall=Shortfall(
            kind="budget_exhausted",
            code="SEARCH_BUDGET_EXHAUSTED",
            reason=(
                f"No valid route found after {attempts} of {max_attempts} planning "
                f"attempts and no sound proof of infeasibility was established."
            ),
        ),
    )
