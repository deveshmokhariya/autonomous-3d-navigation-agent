"""Deterministic route distinctness sampling and bidirectional separation metrics."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from numpy.typing import NDArray

from navagent.geometry import point_distance
from navagent.models import Point, Route

DISTINCT_STEP_M: float = 0.02
DISTINCT_THRESHOLD_M: float = 1.5
_CHUNK_A: int = 256
_CHUNK_B: int = 2048

FloatArray = NDArray[np.float64]


def sample_waypoints(
    waypoints: Sequence[Point],
    *,
    step_m: float = DISTINCT_STEP_M,
) -> FloatArray:
    """Sample a polyline at intervals of at most ``step_m`` metres.

    Returns an ``(N, 3)`` float64 NumPy array including every waypoint and
    uniformly spaced points along every segment.
    """
    if step_m <= 0.0:
        raise ValueError(f"step_m must be > 0, got {step_m}.")
    if not waypoints:
        return np.empty((0, 3), dtype=np.float64)
    if len(waypoints) == 1:
        return np.array([waypoints[0].as_tuple()], dtype=np.float64)

    segments: list[FloatArray] = []
    for idx in range(len(waypoints) - 1):
        start = waypoints[idx]
        end = waypoints[idx + 1]
        seg_len = point_distance(start, end)
        if seg_len == 0.0:
            if idx == 0:
                segments.append(np.array([start.as_tuple()], dtype=np.float64))
            continue

        steps = max(1, math.ceil(seg_len / step_m))
        ts = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)
        if segments:
            ts = ts[1:]
        start_arr = np.array(start.as_tuple(), dtype=np.float64)
        delta_arr = np.array(
            (end.x - start.x, end.y - start.y, end.z - start.z),
            dtype=np.float64,
        )
        segments.append(start_arr + ts[:, None] * delta_arr[None, :])

    if not segments:
        return np.array([waypoints[0].as_tuple()], dtype=np.float64)
    return np.vstack(segments)


def sample_route_points(
    route: Route,
    *,
    step_m: float = DISTINCT_STEP_M,
) -> FloatArray:
    """Sample all segments of a Route every ``step_m`` metres."""
    return sample_waypoints(route.waypoints, step_m=step_m)


def _pairwise_min_sq(pts_src: FloatArray, pts_dst: FloatArray) -> FloatArray:
    """Compute min_{q in pts_dst} ||p - q||^2 for each p in pts_src using tiled BLAS."""
    origin = pts_src[0]
    src_rel = pts_src - origin
    dst_rel = pts_dst - origin
    dst_norm = np.sum(dst_rel * dst_rel, axis=1)

    out_min_sq = np.empty(len(src_rel), dtype=np.float64)
    for start_a in range(0, len(src_rel), _CHUNK_A):
        chunk_a = src_rel[start_a : start_a + _CHUNK_A]
        a_norm = np.sum(chunk_a * chunk_a, axis=1)[:, None]
        best = np.full(len(chunk_a), np.inf, dtype=np.float64)
        for start_b in range(0, len(dst_rel), _CHUNK_B):
            chunk_b = dst_rel[start_b : start_b + _CHUNK_B]
            sq = a_norm + dst_norm[None, start_b : start_b + _CHUNK_B] - 2.0 * (chunk_a @ chunk_b.T)
            np.maximum(sq, 0.0, out=sq)
            np.minimum(best, np.min(sq, axis=1), out=best)
        out_min_sq[start_a : start_a + _CHUNK_A] = best
    return out_min_sq


def _min_directed_hausdorff(pts_a: FloatArray, pts_b: FloatArray) -> float:
    """Compute min(max_a d(a, B), max_b d(b, A)) in a tiled NumPy pass."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0

    origin = pts_a[0]
    a_rel = pts_a - origin
    b_rel = pts_b - origin
    b_norm = np.sum(b_rel * b_rel, axis=1)

    max_min_sq_a = 0.0
    min_sq_b = np.full(len(b_rel), np.inf, dtype=np.float64)

    for start_a in range(0, len(a_rel), _CHUNK_A):
        chunk_a = a_rel[start_a : start_a + _CHUNK_A]
        a_norm = np.sum(chunk_a * chunk_a, axis=1)[:, None]
        chunk_min_a = np.full(len(chunk_a), np.inf, dtype=np.float64)
        for start_b in range(0, len(b_rel), _CHUNK_B):
            chunk_b = b_rel[start_b : start_b + _CHUNK_B]
            sq_dists = (
                a_norm
                + b_norm[None, start_b : start_b + _CHUNK_B]
                - 2.0 * (chunk_a @ chunk_b.T)
            )
            np.maximum(sq_dists, 0.0, out=sq_dists)
            np.minimum(chunk_min_a, np.min(sq_dists, axis=1), out=chunk_min_a)
            np.minimum(min_sq_b[start_b : start_b + _CHUNK_B], np.min(sq_dists, axis=0), out=min_sq_b[start_b : start_b + _CHUNK_B])

        chunk_max_a = float(np.max(chunk_min_a))
        if chunk_max_a > max_min_sq_a:
            max_min_sq_a = chunk_max_a

    max_min_sq_b = float(np.max(min_sq_b))
    return math.sqrt(min(max_min_sq_a, max_min_sq_b))


def directed_separation(
    route_a: Route,
    route_b: Route,
    *,
    step_m: float = DISTINCT_STEP_M,
) -> float:
    """Return the strict bidirectional separation (m) between two routes.

    Two routes have separation >= d only if A has a sampled point at distance
    >= d from every point of B AND B has a sampled point at distance >= d from
    every point of A.
    """
    pts_a = sample_route_points(route_a, step_m=step_m)
    pts_b = sample_route_points(route_b, step_m=step_m)
    return _min_directed_hausdorff(pts_a, pts_b)


def _one_way_at_least(
    pts_src: FloatArray,
    pts_dst: FloatArray,
    threshold_m: float,
) -> bool:
    """Fast exact check whether max_{p in pts_src} min_{q in pts_dst} d(p, q) >= threshold_m."""
    if len(pts_src) == 0 or len(pts_dst) == 0:
        return False
    if len(pts_src) <= 1024 and len(pts_dst) <= 1024:
        return float(np.max(_pairwise_min_sq(pts_src, pts_dst))) >= threshold_m * threshold_m

    if len(pts_src) > 2048:
        mini_src = pts_src[:: max(1, len(pts_src) // 64)]
        mini_dst = pts_dst[:: max(1, len(pts_dst) // 256)] if len(pts_dst) > 256 else pts_dst
        step_dst_est = float(np.max(np.linalg.norm(np.diff(pts_dst, axis=0), axis=1))) if len(pts_dst) > 1 else 0.0
        mini_stride_dst = max(1, len(pts_dst) // 256) if len(pts_dst) > 256 else 1
        mini_slack = 0.5 * mini_stride_dst * step_dst_est + 1e-9
        mini_sq = _pairwise_min_sq(mini_src, mini_dst)
        if float(np.max(mini_sq)) >= (threshold_m + mini_slack) ** 2:
            return True

    stride_src = max(1, min(25, len(pts_src) // 32))
    stride_dst = max(1, min(10, len(pts_dst) // 64))
    coarse_src = pts_src[::stride_src]
    coarse_dst = pts_dst[::stride_dst]

    # Upper bound on distance from dense pts_dst to coarse_dst via polyline continuity.
    if stride_dst > 1:
        max_step_dst = float(np.max(np.linalg.norm(np.diff(pts_dst, axis=0), axis=1)))
        dst_slack = 0.5 * stride_dst * max_step_dst + 1e-9
    else:
        dst_slack = 0.0

    thresh_sq = threshold_m * threshold_m
    approx_sq = _pairwise_min_sq(coarse_src, coarse_dst)

    # Check if coarse_src against full pts_dst already yields an exact witness.
    cand_mask = approx_sq >= thresh_sq
    if np.any(cand_mask):
        # Fast prove if witness survives even after accounting for dst thinning.
        safe_bound = threshold_m + dst_slack
        if float(np.max(approx_sq)) >= safe_bound * safe_bound:
            return True
        exact_cand_sq = _pairwise_min_sq(coarse_src[cand_mask], pts_dst)
        if float(np.max(exact_cand_sq)) >= thresh_sq:
            return True

    # If every coarse point is strictly inside threshold minus src thinning slack, no fine point can reach threshold.
    if stride_src > 1:
        max_step_src = float(np.max(np.linalg.norm(np.diff(pts_src, axis=0), axis=1)))
        src_slack = 0.5 * stride_src * max_step_src + 1e-9
        exact_coarse_sq = _pairwise_min_sq(coarse_src, pts_dst)
        coarse_max = math.sqrt(float(np.max(exact_coarse_sq)))
        if coarse_max >= threshold_m:
            return True
        if coarse_max + src_slack < threshold_m:
            return False

    return float(np.max(_pairwise_min_sq(pts_src, pts_dst))) >= thresh_sq


def samples_are_distinct(
    pts_a: FloatArray,
    pts_b: FloatArray,
    *,
    threshold_m: float = DISTINCT_THRESHOLD_M,
) -> bool:
    """Return True if pre-sampled route arrays satisfy strict bidirectional distinctness."""
    return _one_way_at_least(pts_a, pts_b, threshold_m) and _one_way_at_least(
        pts_b, pts_a, threshold_m
    )


def are_routes_distinct(
    route_a: Route,
    route_b: Route,
    *,
    threshold_m: float = DISTINCT_THRESHOLD_M,
    step_m: float = DISTINCT_STEP_M,
) -> bool:
    """Return True if two routes are strictly distinct under the 1.5 m bidirectional rule."""
    pts_a = sample_route_points(route_a, step_m=step_m)
    pts_b = sample_route_points(route_b, step_m=step_m)
    return samples_are_distinct(pts_a, pts_b, threshold_m=threshold_m)


SegmentTuple = tuple[float, float, float, float, float, float, float]


def extract_route_segment_tuples(
    routes: Sequence[Route],
) -> tuple[SegmentTuple, ...]:
    """Return packed (ax, ay, az, dx, dy, dz, len_sq) tuples for ultra-fast inner loops."""
    segs: list[SegmentTuple] = []
    for route in routes:
        wps = route.waypoints
        if not wps:
            continue
        if len(wps) == 1:
            p = wps[0]
            segs.append((p.x, p.y, p.z, 0.0, 0.0, 0.0, 0.0))
            continue
        for idx in range(len(wps) - 1):
            a = wps[idx]
            b = wps[idx + 1]
            dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
            segs.append((a.x, a.y, a.z, dx, dy, dz, dx * dx + dy * dy + dz * dz))
    return tuple(segs)


def min_distance_to_segment_tuples(
    point: Point,
    segments: tuple[SegmentTuple, ...],
) -> float:
    """Pure-Python fast exact minimum Euclidean distance from point to segments."""
    if not segments:
        return math.inf
    px, py, pz = point.x, point.y, point.z
    best_sq = math.inf
    for ax, ay, az, dx, dy, dz, len_sq in segments:
        if len_sq <= 1e-18:
            rx = px - ax
            ry = py - ay
            rz = pz - az
            d_sq = rx * rx + ry * ry + rz * rz
        else:
            t = ((px - ax) * dx + (py - ay) * dy + (pz - az) * dz) / len_sq
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            cx = ax + t * dx - px
            cy = ay + t * dy - py
            cz = az + t * dz - pz
            d_sq = cx * cx + cy * cy + cz * cz
        if d_sq < best_sq:
            best_sq = d_sq
    return math.sqrt(best_sq) if math.isfinite(best_sq) else math.inf


def extract_route_segments(
    routes: Sequence[Route],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return stacked (starts, deltas, len_sq) arrays for fast point-to-polyline checks."""
    starts: list[tuple[float, float, float]] = []
    deltas: list[tuple[float, float, float]] = []
    len_sq: list[float] = []
    for route in routes:
        wps = route.waypoints
        if not wps:
            continue
        if len(wps) == 1:
            starts.append(wps[0].as_tuple())
            deltas.append((0.0, 0.0, 0.0))
            len_sq.append(0.0)
            continue
        for idx in range(len(wps) - 1):
            a = wps[idx]
            b = wps[idx + 1]
            dx, dy, dz = b.x - a.x, b.y - a.y, b.z - a.z
            starts.append(a.as_tuple())
            deltas.append((dx, dy, dz))
            len_sq.append(dx * dx + dy * dy + dz * dz)
    if not starts:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    return (
        np.asarray(starts, dtype=np.float64),
        np.asarray(deltas, dtype=np.float64),
        np.asarray(len_sq, dtype=np.float64),
    )


def min_distance_to_route_segments(
    point: Point,
    seg_starts: FloatArray,
    seg_deltas: FloatArray,
    seg_len_sq: FloatArray,
) -> float:
    """Return exact minimum Euclidean distance from point to stacked polyline segments."""
    if len(seg_starts) == 0:
        return math.inf
    pt_arr = np.array(point.as_tuple(), dtype=np.float64)
    rel = pt_arr[None, :] - seg_starts
    dots = np.sum(rel * seg_deltas, axis=1)
    safe_den = np.where(seg_len_sq > 1e-18, seg_len_sq, 1.0)
    t = np.where(seg_len_sq > 1e-18, dots / safe_den, 0.0)
    np.clip(t, 0.0, 1.0, out=t)
    closest = seg_starts + t[:, None] * seg_deltas
    diff = closest - pt_arr[None, :]
    min_sq = float(np.min(np.sum(diff * diff, axis=1)))
    return math.sqrt(max(0.0, min_sq))


def min_distance_to_sampled_routes(
    point: Point,
    sampled_routes: Sequence[FloatArray],
) -> float:
    """Return minimum Euclidean distance from point to any point in sampled_routes."""
    if not sampled_routes:
        return math.inf
    pt_arr = np.array(point.as_tuple(), dtype=np.float64)
    best_sq = math.inf
    for pts in sampled_routes:
        if len(pts) == 0:
            continue
        diff = pts - pt_arr[None, :]
        sq = float(np.einsum("ij,ij->i", diff, diff).min())
        if sq < best_sq:
            best_sq = sq
    return math.sqrt(best_sq) if math.isfinite(best_sq) else math.inf
