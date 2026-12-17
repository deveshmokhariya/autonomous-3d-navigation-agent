"""Independent evaluator/auditor for navigation agent result files.

IMPORTANT: This module must never import anything from ``navagent``.
It validates schema compliance, status invariants, metric accuracy,
segment-level feasibility (via dense sampling), 0.02 m symmetric
distinctness, and ranking order strictly from scene/session JSON and
the emitted result JSON.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any

import jsonschema
import numpy as np

TOLERANCE_M: float = 1e-6
METRIC_REPORT_TOL_M: float = 0.01
PRIMARY_TIE_TOL_M: float = 0.001
DISTINCT_STEP_M: float = 0.02
DISTINCT_THRESHOLD_M: float = 1.5
DENSE_STEP_M: float = 0.002
_CHUNK_POINTS: int = 20_000


@dataclass(slots=True)
class AuditReport:
    """Structured pass/fail report from auditing a single result file."""

    result_path: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_path": self.result_path,
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_json_strict(path: Path) -> Any:
    def _reject_bad_constant(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {token!r} in {path}.")

    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_bad_constant,
    )


def _ensure_finite_point(pt: Any, label: str) -> np.ndarray:
    if not isinstance(pt, list) or len(pt) != 3:
        raise ValueError(f"{label} must be a 3-element coordinate list.")
    coords: list[float] = []
    for v in pt:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{label} contains non-numeric value {v!r}.")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{label} contains non-finite value {v!r}.")
        coords.append(f)
    return np.asarray(coords, dtype=np.float64)


def _sample_route_dense(
    waypoints: list[list[float]],
    step_m: float,
) -> np.ndarray:
    """Sample points densely along every polyline segment including all endpoints."""
    pts_arr = np.asarray(waypoints, dtype=np.float64)
    chunks: list[np.ndarray] = []
    for idx in range(len(pts_arr) - 1):
        p0 = pts_arr[idx]
        p1 = pts_arr[idx + 1]
        seg_len = float(np.linalg.norm(p1 - p0))
        n_steps = max(1, int(math.ceil(seg_len / step_m)))
        t = np.linspace(0.0, 1.0, n_steps, endpoint=False, dtype=np.float64)
        seg_pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
        chunks.append(seg_pts)
    chunks.append(pts_arr[-1:, :])
    return np.vstack(chunks)


def _dense_min_point_to_boxes(
    samples: np.ndarray,
    obs_mins: np.ndarray,
    obs_maxs: np.ndarray,
) -> float:
    """Return exact minimum Euclidean distance from sampled points to AABB obstacles."""
    if len(obs_mins) == 0:
        return float("inf")
    best = float("inf")
    for start_idx in range(0, len(samples), _CHUNK_POINTS):
        pts = samples[start_idx : start_idx + _CHUNK_POINTS]
        # Shape: (N, K, 3) where K = number of obstacles
        dx = np.maximum(
            np.maximum(obs_mins[None, :, 0] - pts[:, None, 0], 0.0),
            pts[:, None, 0] - obs_maxs[None, :, 0],
        )
        dy = np.maximum(
            np.maximum(obs_mins[None, :, 1] - pts[:, None, 1], 0.0),
            pts[:, None, 1] - obs_maxs[None, :, 1],
        )
        dz = np.maximum(
            np.maximum(obs_mins[None, :, 2] - pts[:, None, 2], 0.0),
            pts[:, None, 2] - obs_maxs[None, :, 2],
        )
        dists = np.sqrt(dx * dx + dy * dy + dz * dz)
        chunk_min = float(np.min(dists))
        if chunk_min < best:
            best = chunk_min
    return best


def _dense_enters_interior(
    samples: np.ndarray,
    obs_mins: np.ndarray,
    obs_maxs: np.ndarray,
) -> bool:
    """Return True if any sampled point lies strictly inside any obstacle open interior."""
    if len(obs_mins) == 0:
        return False
    for start_idx in range(0, len(samples), _CHUNK_POINTS):
        pts = samples[start_idx : start_idx + _CHUNK_POINTS]
        inside = (
            (pts[:, None, 0] > obs_mins[None, :, 0] + TOLERANCE_M)
            & (pts[:, None, 0] < obs_maxs[None, :, 0] - TOLERANCE_M)
            & (pts[:, None, 1] > obs_mins[None, :, 1] + TOLERANCE_M)
            & (pts[:, None, 1] < obs_maxs[None, :, 1] - TOLERANCE_M)
            & (pts[:, None, 2] > obs_mins[None, :, 2] + TOLERANCE_M)
            & (pts[:, None, 2] < obs_maxs[None, :, 2] - TOLERANCE_M)
        )
        if bool(np.any(inside)):
            return True
    return False


def _pairwise_min_sq(pts_src: np.ndarray, pts_dst: np.ndarray) -> np.ndarray:
    """Compute min_{q in pts_dst} ||p - q||^2 via shifted tiled BLAS."""
    origin = pts_src[0]
    src_rel = pts_src - origin
    dst_rel = pts_dst - origin
    dst_norm = np.sum(dst_rel * dst_rel, axis=1)
    out = np.empty(len(src_rel), dtype=np.float64)
    for start_a in range(0, len(src_rel), 256):
        chunk_a = src_rel[start_a : start_a + 256]
        a_norm = np.sum(chunk_a * chunk_a, axis=1)[:, None]
        best = np.full(len(chunk_a), np.inf, dtype=np.float64)
        for start_b in range(0, len(dst_rel), 2048):
            chunk_b = dst_rel[start_b : start_b + 2048]
            sq = a_norm + dst_norm[None, start_b : start_b + 2048] - 2.0 * (chunk_a @ chunk_b.T)
            np.maximum(sq, 0.0, out=sq)
            np.minimum(best, np.min(sq, axis=1), out=best)
        out[start_a : start_a + 256] = best
    return out


def _directed_hausdorff(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Compute max_{p in A} min_{q in B} ||p - q|| safely via shifted tiled BLAS."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    return math.sqrt(float(np.max(_pairwise_min_sq(pts_a, pts_b))))


def _one_way_lower_bound(pts_src: np.ndarray, pts_dst: np.ndarray, threshold_m: float) -> float:
    """Return exact directed Hausdorff (or exact witness lower bound >= threshold_m for long routes)."""
    if len(pts_src) <= 1024 and len(pts_dst) <= 1024:
        return _directed_hausdorff(pts_src, pts_dst)
    if len(pts_src) > 2048:
        mini_src = pts_src[:: max(1, len(pts_src) // 64)]
        stride_dst = max(1, len(pts_dst) // 256)
        mini_dst = pts_dst[::stride_dst] if stride_dst > 1 else pts_dst
        step_est = float(np.max(np.linalg.norm(np.diff(pts_dst, axis=0), axis=1))) if len(pts_dst) > 1 else 0.0
        slack = 0.5 * stride_dst * step_est + 1e-9
        cand_min = math.sqrt(float(np.max(_pairwise_min_sq(mini_src, mini_dst)))) - slack
        if cand_min >= threshold_m:
            return cand_min
    stride_s = max(1, min(25, len(pts_src) // 32))
    coarse_s = pts_src[::stride_s]
    coarse_exact = math.sqrt(float(np.max(_pairwise_min_sq(coarse_s, pts_dst))))
    if coarse_exact >= threshold_m:
        return coarse_exact
    return _directed_hausdorff(pts_src, pts_dst)


def _resolve_reference_geometry(
    *,
    result: dict[str, Any],
    scene_path: Path | None,
    session_path: Path | None,
    obstacle_scene_path: Path | None,
) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Resolve authoritative bounds and obstacle geometry without touching navagent."""
    if session_path is not None and session_path.is_file():
        sess = _load_json_strict(session_path)
        if isinstance(sess, dict) and isinstance(sess.get("constraints"), dict):
            cons = sess["constraints"]
            if "bounds" in cons and "obstacles" in cons:
                return cons["bounds"], cons["obstacles"]

    if scene_path is None:
        raise ValueError("Either --scene or --session is required for non-error results.")

    base_scene = _load_json_strict(scene_path)
    bounds = base_scene["bounds"]

    if obstacle_scene_path is not None:
        obs_scene = _load_json_strict(obstacle_scene_path)
        return bounds, obs_scene["obstacles"]

    applied_ids = result["constraints_applied"]["obstacle_ids"]
    base_obs_by_id = {obs["id"]: obs for obs in base_scene.get("obstacles", [])}
    if (
        result["scene_id"] == base_scene.get("id")
        and all(oid in base_obs_by_id for oid in applied_ids)
    ):
        return bounds, base_scene.get("obstacles", [])

    # Look in sibling scenes under scene_path.parent for matching scene_id (e.g. "B" -> case_b.json).
    target_id = result["scene_id"]
    for candidate in sorted(scene_path.parent.glob("*.json")):
        try:
            cand_data = _load_json_strict(candidate)
        except Exception:
            continue
        if isinstance(cand_data, dict) and cand_data.get("id") == target_id:
            cand_obs_by_id = {obs["id"]: obs for obs in cand_data.get("obstacles", [])}
            if all(oid in cand_obs_by_id for oid in applied_ids):
                return bounds, cand_data.get("obstacles", [])

    # Final fallback: if all IDs exist in base_scene even if scene_id changed, use base_scene.
    if all(oid in base_obs_by_id for oid in applied_ids):
        return bounds, base_scene.get("obstacles", [])

    raise ValueError(
        f"Could not resolve obstacle geometries for scene_id={target_id!r}, "
        f"obstacle_ids={applied_ids!r}. Pass --session or --obstacle-scene."
    )


def _check_ranking_order(routes: list[dict[str, Any]], preference: str) -> list[str]:
    """Verify sequential ranks, recommended_route_id, and PDF tie-breaking order."""
    errors: list[str] = []
    if not routes:
        return errors

    expected_ranks = list(range(1, len(routes) + 1))
    actual_ranks = [r.get("rank") for r in routes]
    if actual_ranks != expected_ranks:
        errors.append(f"Ranks must be {expected_ranks}, got {actual_ranks}.")

    def _primary(r: dict[str, Any]) -> float:
        return float(r["length_m"]) if preference == "shortest" else float(r["min_clearance_m"])

    def _beats_strictly(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if preference == "shortest":
            return float(a["length_m"]) < float(b["length_m"]) - PRIMARY_TIE_TOL_M - 1e-9
        return float(a["min_clearance_m"]) > float(b["min_clearance_m"]) + PRIMARY_TIE_TOL_M + 1e-9

    def _tie_key(r: dict[str, Any]) -> tuple[float, int, tuple[tuple[float, float, float], ...]]:
        sec = (
            -float(r["min_clearance_m"])
            if preference == "shortest"
            else float(r["length_m"])
        )
        wps = tuple((float(p[0]), float(p[1]), float(p[2])) for p in r["waypoints"])
        return (sec, len(r["waypoints"]), wps)

    # Check consecutive pairs and full pairwise primary dominance.
    for i in range(len(routes)):
        for j in range(i + 1, len(routes)):
            ri = routes[i]
            rj = routes[j]
            if _beats_strictly(rj, ri):
                errors.append(
                    f"Ranking inversion between {ri['id']} and {rj['id']} for {preference!r}: "
                    f"({ri['length_m']}, {ri['min_clearance_m']}) before "
                    f"({rj['length_m']}, {rj['min_clearance_m']})."
                )
            elif abs(_primary(ri) - _primary(rj)) <= PRIMARY_TIE_TOL_M - 1e-9:
                # Clearly within the 0.001 m tie band: verify secondary/waypoint/lex ordering.
                if _tie_key(rj) < _tie_key(ri):
                    # Allow up to 0.001 rounding jitter if raw pre-rounding secondary metrics differed within 0.001.
                    sec_i = _tie_key(ri)[0]
                    sec_j = _tie_key(rj)[0]
                    if abs(sec_i - sec_j) > 0.002 + 1e-9:
                        errors.append(
                            f"Tie-break inversion between {ri['id']} and {rj['id']}: "
                            f"{_tie_key(ri)[:2]} before {_tie_key(rj)[:2]}."
                        )
    return errors


def _audit_single_route(
    *,
    route: dict[str, Any],
    bmin: np.ndarray,
    bmax: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    max_alt: float,
    max_dist: float,
    req_clearance: float,
    obs_mins: np.ndarray,
    obs_maxs: np.ndarray,
    no_obs_diag: float,
    sample_step: float,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    rid = route.get("id", "<unknown>")
    wps_raw = route.get("waypoints", [])
    if not isinstance(wps_raw, list) or not (2 <= len(wps_raw) <= 30):
        errors.append(f"Route {rid}: invalid waypoint count {len(wps_raw) if isinstance(wps_raw, list) else 'N/A'}.")
        return errors, {}

    wps = np.asarray([_ensure_finite_point(w, f"{rid}.wp[{k}]") for k, w in enumerate(wps_raw)], dtype=np.float64)

    start_err = float(np.linalg.norm(wps[0] - start))
    goal_err = float(np.linalg.norm(wps[-1] - goal))
    if start_err > TOLERANCE_M:
        errors.append(f"Route {rid}: first waypoint differs from start by {start_err:.6g} m.")
    if goal_err > TOLERANCE_M:
        errors.append(f"Route {rid}: last waypoint differs from goal by {goal_err:.6g} m.")

    diffs = wps[1:] - wps[:-1]
    seg_lengths = np.linalg.norm(diffs, axis=1)
    computed_len = float(np.sum(seg_lengths))
    if computed_len > max_dist + TOLERANCE_M:
        errors.append(f"Route {rid}: length {computed_len:.6f} m exceeds max_distance {max_dist:.6f} m.")

    reported_len = float(route["length_m"])
    if abs(computed_len - reported_len) > METRIC_REPORT_TOL_M:
        errors.append(
            f"Route {rid}: reported length_m={reported_len} differs from computed {computed_len:.6f} by "
            f">{METRIC_REPORT_TOL_M} m."
        )

    dense_pts = _sample_route_dense(wps_raw, step_m=sample_step)

    out_low = np.min(dense_pts - bmin[None, :])
    out_high = np.min(bmax[None, :] - dense_pts)
    if out_low < -TOLERANCE_M or out_high < -TOLERANCE_M:
        errors.append(f"Route {rid}: sampled point falls outside bounds (margin low={out_low:.6g}, high={out_high:.6g}).")

    max_z = float(np.max(dense_pts[:, 2]))
    if max_z > max_alt + TOLERANCE_M:
        errors.append(f"Route {rid}: sampled max altitude {max_z:.6f} m exceeds max_altitude {max_alt:.6f} m.")

    if len(obs_mins) == 0:
        computed_clr = no_obs_diag
    else:
        computed_clr = _dense_min_point_to_boxes(dense_pts, obs_mins, obs_maxs)
        if computed_clr < req_clearance - TOLERANCE_M:
            errors.append(
                f"Route {rid}: dense-sampled clearance {computed_clr:.6f} m < required {req_clearance:.6f} m."
            )
        if _dense_enters_interior(dense_pts, obs_mins, obs_maxs):
            errors.append(
                f"Route {rid}: dense-sampled point penetrates strict interior of a solid obstacle."
            )

    reported_clr = float(route["min_clearance_m"])
    if abs(computed_clr - reported_clr) > METRIC_REPORT_TOL_M:
        errors.append(
            f"Route {rid}: reported min_clearance_m={reported_clr} differs from computed {computed_clr:.6f} by "
            f">{METRIC_REPORT_TOL_M} m."
        )

    return errors, {
        "id": rid,
        "computed_length_m": round(computed_len, 6),
        "reported_length_m": reported_len,
        "computed_min_clearance_m": round(computed_clr, 6),
        "reported_min_clearance_m": reported_clr,
        "waypoints_count": len(wps_raw),
    }


def _audit_rejected_routes(
    *,
    rejected_routes: list[dict[str, Any]],
    bmin: np.ndarray,
    bmax: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    max_alt: float,
    max_dist: float,
    req_clearance: float,
    obs_mins: np.ndarray,
    obs_maxs: np.ndarray,
    sample_step: float,
) -> list[str]:
    """Verify each reported rejected route honestly fails the checks claimed."""
    errors: list[str] = []
    for idx, item in enumerate(rejected_routes):
        wps_raw = item.get("waypoints", [])
        claimed = set(item.get("failed_checks", []))
        if not isinstance(wps_raw, list) or not (2 <= len(wps_raw) <= 30):
            errors.append(f"rejected_routes[{idx}]: invalid waypoint count.")
            continue
        wps = np.asarray([_ensure_finite_point(w, f"rejected[{idx}].wp[{k}]") for k, w in enumerate(wps_raw)], dtype=np.float64)
        dense_pts = _sample_route_dense(wps_raw, step_m=sample_step)

        actual_failed: set[str] = set()
        if (
            float(np.min(dense_pts - bmin[None, :])) < -TOLERANCE_M
            or float(np.min(bmax[None, :] - dense_pts)) < -TOLERANCE_M
        ):
            actual_failed.add("bounds")
        if float(np.max(dense_pts[:, 2])) > max_alt + TOLERANCE_M:
            actual_failed.add("altitude")
        total_len = float(np.sum(np.linalg.norm(wps[1:] - wps[:-1], axis=1)))
        if total_len > max_dist + TOLERANCE_M:
            actual_failed.add("distance")
        if len(obs_mins) > 0:
            # Coarse check: sample more finely if claimed obstacle_clearance to catch thin crossings.
            obs_pts = _sample_route_dense(wps_raw, step_m=min(sample_step, 0.001))
            if (
                _dense_min_point_to_boxes(obs_pts, obs_mins, obs_maxs) < req_clearance - TOLERANCE_M
                or _dense_enters_interior(obs_pts, obs_mins, obs_maxs)
            ):
                actual_failed.add("obstacle_clearance")

        missing = claimed - actual_failed
        if missing:
            errors.append(
                f"rejected_routes[{idx}]: claimed failed_checks {sorted(claimed)} not confirmed "
                f"(unconfirmed: {sorted(missing)}, actual dense: {sorted(actual_failed)})."
            )
    return errors


def audit_result(
    *,
    result_path: Path,
    scene_path: Path | None = None,
    session_path: Path | None = None,
    obstacle_scene_path: Path | None = None,
    schema_path: Path | None = None,
    sample_step: float = DENSE_STEP_M,
    distinct_step: float = DISTINCT_STEP_M,
) -> AuditReport:
    """Independently audit one result JSON file and return an AuditReport."""
    errors: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}

    resolved_schema = schema_path or (_repo_root() / "schema" / "result.schema.json")
    try:
        schema = _load_json_strict(resolved_schema)
        result = _load_json_strict(result_path)
    except Exception as exc:
        return AuditReport(
            result_path=str(result_path),
            passed=False,
            errors=[f"Failed to load JSON/schema strictly: {exc}"],
        )

    # 1. JSON Schema validation (Draft 2020-12)
    try:
        validator = jsonschema.Draft202012Validator(schema)
        schema_errs = sorted(validator.iter_errors(result), key=lambda e: list(e.path))
        for err in schema_errs:
            loc = ".".join(str(p) for p in err.path) or "<root>"
            errors.append(f"Schema error at {loc}: {err.message}")
    except Exception as exc:
        errors.append(f"Schema validator crash: {exc}")

    if not isinstance(result, dict):
        return AuditReport(result_path=str(result_path), passed=False, errors=errors)

    status = result.get("status")
    attempts = result.get("attempts")
    routes = result.get("routes", [])
    rec_id = result.get("recommended_route_id")
    details["status"] = status
    details["attempts"] = attempts
    details["num_routes"] = len(routes) if isinstance(routes, list) else None

    # 2. Status rule checks
    if result.get("max_attempts") != 12:
        errors.append(f"max_attempts must be 12, got {result.get('max_attempts')!r}.")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or not (0 <= attempts <= 12):
        errors.append(f"attempts must be int in 0..12, got {attempts!r}.")

    if status == "ok":
        if len(routes) != 3:
            errors.append(f"status 'ok' requires exactly 3 routes, got {len(routes)}.")
        if "shortfall" in result and result["shortfall"] is not None:
            errors.append("status 'ok' must not include shortfall.")
        if not routes or rec_id != routes[0].get("id"):
            errors.append(f"recommended_route_id ({rec_id!r}) must match Rank-1 route id.")
    elif status == "partial":
        if not (1 <= len(routes) <= 2):
            errors.append(f"status 'partial' requires 1 or 2 routes, got {len(routes)}.")
        sf = result.get("shortfall")
        if not isinstance(sf, dict):
            errors.append("status 'partial' requires shortfall.")
        elif sf.get("kind") == "budget_exhausted" and attempts != 12:
            errors.append(
                f"partial with shortfall.kind='budget_exhausted' expected attempts=12, got {attempts}."
            )
        if not routes or rec_id != routes[0].get("id"):
            errors.append(f"recommended_route_id ({rec_id!r}) must match Rank-1 route id.")
    elif status == "infeasible":
        if len(routes) != 0 or rec_id is not None:
            errors.append("status 'infeasible' must have empty routes and null recommended_route_id.")
        sf = result.get("shortfall")
        if not isinstance(sf, dict) or sf.get("kind") != "proven":
            errors.append("status 'infeasible' requires shortfall.kind == 'proven'.")
    elif status == "not_found":
        if len(routes) != 0 or rec_id is not None:
            errors.append("status 'not_found' must have empty routes and null recommended_route_id.")
        sf = result.get("shortfall")
        if not isinstance(sf, dict) or sf.get("kind") != "budget_exhausted":
            errors.append("status 'not_found' requires shortfall.kind == 'budget_exhausted'.")
        if attempts != 12:
            errors.append(f"status 'not_found' requires attempts == 12, got {attempts}.")
    elif status == "error":
        if len(routes) != 0 or rec_id is not None:
            errors.append("status 'error' must have empty routes and null recommended_route_id.")
        if result.get("constraints_applied") is not None or result.get("preference") is not None:
            errors.append("status 'error' must set constraints_applied and preference to null.")
        if not isinstance(result.get("error"), dict):
            errors.append("status 'error' requires error object.")
        return AuditReport(
            result_path=str(result_path),
            passed=(len(errors) == 0),
            errors=errors,
            warnings=warnings,
            details=details,
        )
    else:
        errors.append(f"Unknown status {status!r}.")
        return AuditReport(
            result_path=str(result_path),
            passed=False,
            errors=errors,
            warnings=warnings,
            details=details,
        )

    # 3. Geometry, dense-sampled checks, distinctness, ranking
    try:
        bounds, raw_obstacles = _resolve_reference_geometry(
            result=result,
            scene_path=scene_path,
            session_path=session_path,
            obstacle_scene_path=obstacle_scene_path,
        )
        bmin = _ensure_finite_point(bounds["min"], "bounds.min")
        bmax = _ensure_finite_point(bounds["max"], "bounds.max")
        cons = result["constraints_applied"]
        start = _ensure_finite_point(cons["start"], "constraints.start")
        goal = _ensure_finite_point(cons["goal"], "constraints.goal")
        max_alt = float(cons["max_altitude"])
        max_dist = float(cons["max_distance"])
        req_clr = float(cons["clearance"])
        obs_by_id = {obs["id"]: obs for obs in raw_obstacles}
        active_obs = [obs_by_id[oid] for oid in cons["obstacle_ids"]]
        obs_mins = (
            np.asarray([_ensure_finite_point(o["min"], f"obs[{o['id']}].min") for o in active_obs], dtype=np.float64)
            if active_obs
            else np.zeros((0, 3), dtype=np.float64)
        )
        obs_maxs = (
            np.asarray([_ensure_finite_point(o["max"], f"obs[{o['id']}].max") for o in active_obs], dtype=np.float64)
            if active_obs
            else np.zeros((0, 3), dtype=np.float64)
        )
        no_obs_diag = float(np.linalg.norm(bmax - bmin))
    except Exception as exc:
        errors.append(f"Failed to resolve geometry constraints: {exc}")
        return AuditReport(
            result_path=str(result_path),
            passed=False,
            errors=errors,
            warnings=warnings,
            details=details,
        )

    route_metrics: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sampled_distinct: list[np.ndarray] = []

    for r in routes:
        rid = r.get("id")
        if rid in seen_ids:
            errors.append(f"Duplicate route id {rid!r}.")
        seen_ids.add(str(rid))

        r_errs, r_info = _audit_single_route(
            route=r,
            bmin=bmin,
            bmax=bmax,
            start=start,
            goal=goal,
            max_alt=max_alt,
            max_dist=max_dist,
            req_clearance=req_clr,
            obs_mins=obs_mins,
            obs_maxs=obs_maxs,
            no_obs_diag=no_obs_diag,
            sample_step=sample_step,
        )
        errors.extend(r_errs)
        route_metrics.append(r_info)
        sampled_distinct.append(_sample_route_dense(r["waypoints"], step_m=distinct_step))

    details["route_metrics"] = route_metrics

    # 4. Pairwise 0.02 m symmetric distinctness check
    pair_hausdorff: list[dict[str, Any]] = []
    for i in range(len(routes)):
        for j in range(i + 1, len(routes)):
            d_ab = _one_way_lower_bound(
                sampled_distinct[i],
                sampled_distinct[j],
                DISTINCT_THRESHOLD_M - TOLERANCE_M,
            )
            d_ba = _one_way_lower_bound(
                sampled_distinct[j],
                sampled_distinct[i],
                DISTINCT_THRESHOLD_M - TOLERANCE_M,
            )
            pair_hausdorff.append(
                {
                    "pair": f"{routes[i]['id']}-{routes[j]['id']}",
                    "d_ab": round(d_ab, 4),
                    "d_ba": round(d_ba, 4),
                }
            )
            if d_ab < DISTINCT_THRESHOLD_M - TOLERANCE_M or d_ba < DISTINCT_THRESHOLD_M - TOLERANCE_M:
                errors.append(
                    f"Routes {routes[i]['id']} and {routes[j]['id']} fail symmetric 0.02 m distinctness "
                    f"(>= {DISTINCT_THRESHOLD_M} m): d_AB={d_ab:.4f} m, d_BA={d_ba:.4f} m."
                )
    details["distinctness"] = pair_hausdorff

    # 5. Ranking order check
    preference = result.get("preference")
    if preference in ("shortest", "clearance"):
        errors.extend(_check_ranking_order(routes, preference))
    else:
        errors.append(f"Invalid preference {preference!r} for non-error status.")

    # 6. Rejected routes honesty check
    rejected = result.get("rejected_routes")
    if isinstance(rejected, list) and rejected:
        errors.extend(
            _audit_rejected_routes(
                rejected_routes=rejected,
                bmin=bmin,
                bmax=bmax,
                start=start,
                goal=goal,
                max_alt=max_alt,
                max_dist=max_dist,
                req_clearance=req_clr,
                obs_mins=obs_mins,
                obs_maxs=obs_maxs,
                sample_step=sample_step,
            )
        )

    return AuditReport(
        result_path=str(result_path),
        passed=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        details=details,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent auditor for navigation agent result JSON files.",
    )
    parser.add_argument("--result", required=True, help="Path to result JSON file.")
    parser.add_argument("--scene", default=None, help="Path to scene JSON file.")
    parser.add_argument("--session", default=None, help="Optional session JSON file.")
    parser.add_argument(
        "--obstacle-scene",
        default=None,
        help="Optional scene JSON holding the active obstacle geometries.",
    )
    parser.add_argument("--schema", default=None, help="Path to result.schema.json.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full AuditReport as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    assert "navagent" not in sys.modules, "scripts/audit.py must not import navagent."
    args = _build_parser().parse_args(argv)
    report = audit_result(
        result_path=Path(args.result),
        scene_path=Path(args.scene) if args.scene else None,
        session_path=Path(args.session) if args.session else None,
        obstacle_scene_path=Path(args.obstacle_scene) if args.obstacle_scene else None,
        schema_path=Path(args.schema) if args.schema else None,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        tag = "PASS" if report.passed else "FAIL"
        print(
            f"[{tag}] {report.result_path} | status={report.details.get('status')} "
            f"| routes={report.details.get('num_routes')} | attempts={report.details.get('attempts')}"
        )
        for err in report.errors:
            print(f"  ERROR: {err}")
        for warn in report.warnings:
            print(f"  WARN: {warn}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
