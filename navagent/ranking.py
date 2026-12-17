"""Deterministic route ranking, tie-breaking, and up-to-3 distinct selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from navagent.distinct import (
    DISTINCT_STEP_M,
    DISTINCT_THRESHOLD_M,
    FloatArray,
    sample_route_points,
    samples_are_distinct,
)
from navagent.models import Preference, Route, VALID_PREFERENCES

PRIMARY_TIE_TOLERANCE_M: float = 0.001
_FLOAT_EPS: float = 1e-9


def _require_evaluated_valid_routes(routes: Sequence[Route]) -> None:
    """Enforce that only validated valid routes with computed metrics are ranked."""
    for idx, route in enumerate(routes):
        if not route.is_validated_valid:
            raise ValueError(
                f"Cannot rank unvalidated or invalid route at index {idx} ({route.id!r})."
            )
        if route.length_m is None or route.min_clearance_m is None:
            raise ValueError(
                f"Validated route at index {idx} ({route.id!r}) is missing metrics."
            )


def _primary_sort_value(route: Route, preference: Preference) -> float:
    """Return ascending sort key for primary metric (negated clearance for descending)."""
    assert route.length_m is not None and route.min_clearance_m is not None
    if preference == "shortest":
        return route.length_m
    return -route.min_clearance_m


def _tie_break_key(
    route: Route,
    preference: Preference,
) -> tuple[float, int, tuple[tuple[float, float, float], ...]]:
    """Return full tie-breaking key within a 0.001 m primary tie group."""
    assert route.length_m is not None and route.min_clearance_m is not None
    secondary = (
        -route.min_clearance_m if preference == "shortest" else route.length_m
    )
    waypoint_coords = tuple(wp.as_tuple() for wp in route.waypoints)
    return (secondary, len(route.waypoints), waypoint_coords)


def sort_valid_routes(
    routes: Sequence[Route],
    preference: Preference,
) -> list[Route]:
    """Sort valid routes deterministically using exact 0.001 m tie clustering."""
    if preference not in VALID_PREFERENCES:
        raise ValueError(f"Unknown ranking preference: {preference!r}.")
    _require_evaluated_valid_routes(routes)
    if not routes:
        return []

    by_primary = sorted(
        routes,
        key=lambda r: (
            _primary_sort_value(r, preference),
            *_tie_break_key(r, preference),
        ),
    )

    clusters: list[list[Route]] = []
    current_cluster: list[Route] = [by_primary[0]]
    anchor = _primary_sort_value(by_primary[0], preference)

    for route in by_primary[1:]:
        primary_val = _primary_sort_value(route, preference)
        if abs(primary_val - anchor) <= PRIMARY_TIE_TOLERANCE_M + _FLOAT_EPS:
            current_cluster.append(route)
        else:
            clusters.append(current_cluster)
            current_cluster = [route]
            anchor = primary_val
    clusters.append(current_cluster)

    ordered: list[Route] = []
    for cluster in clusters:
        cluster.sort(key=lambda r: _tie_break_key(r, preference))
        ordered.extend(cluster)
    return ordered


def _find_best_distinct_indices(
    samples: list[FloatArray],
    max_routes: int,
    threshold_m: float,
) -> list[int]:
    """Keep index 0 first, then select the best mutually distinct subset up to max_routes.

    Attempts greedy selection first; if an early choice blocks reaching
    ``max_routes`` distinct routes, searches in ranked order for the earliest
    compatible combination so a greedy step never blocks finding three.
    """
    n = len(samples)
    if n == 0 or max_routes <= 0:
        return []
    if max_routes == 1:
        return [0]

    distinct_cache: dict[tuple[int, int], bool] = {}

    def is_distinct(i: int, j: int) -> bool:
        pair = (i, j) if i < j else (j, i)
        cached = distinct_cache.get(pair)
        if cached is not None:
            return cached
        result = samples_are_distinct(
            samples[pair[0]],
            samples[pair[1]],
            threshold_m=threshold_m,
        )
        distinct_cache[pair] = result
        return result

    pool = [idx for idx in range(1, n) if is_distinct(0, idx)]
    if not pool:
        return [0]

    best_selection: list[int] = [0]

    def backtrack(start_pos: int, chosen: list[int]) -> bool:
        nonlocal best_selection
        if len(chosen) > len(best_selection):
            best_selection = list(chosen)
        if len(chosen) == max_routes:
            return True

        if len(chosen) + (len(pool) - start_pos) <= len(best_selection):
            return False

        for pos in range(start_pos, len(pool)):
            cand = pool[pos]
            if all(is_distinct(prev, cand) for prev in chosen[1:]):
                chosen.append(cand)
                if backtrack(pos + 1, chosen):
                    return True
                chosen.pop()
        return False

    backtrack(0, [0])
    return best_selection


def select_top_distinct_routes(
    routes: Sequence[Route],
    preference: Preference,
    *,
    max_routes: int = 3,
    threshold_m: float = DISTINCT_THRESHOLD_M,
    step_m: float = DISTINCT_STEP_M,
    id_prefix: str = "R",
) -> list[Route]:
    """Rank valid routes and select up to ``max_routes`` mutually distinct routes.

    Keeps the Rank 1 best valid route first, selects up to ``max_routes``
    mutually distinct routes without letting a greedy intermediate choice block
    reaching 3 routes, and assigns ``id`` (``R1..R3``) and ``rank`` (``1..3``).
    """
    ranked = sort_valid_routes(routes, preference)
    if not ranked or max_routes <= 0:
        return []

    sampled = [sample_route_points(route, step_m=step_m) for route in ranked]
    chosen_indices = _find_best_distinct_indices(sampled, max_routes, threshold_m)

    selected: list[Route] = []
    for rank_num, idx in enumerate(chosen_indices, start=1):
        selected.append(
            replace(
                ranked[idx],
                id=f"{id_prefix}{rank_num}",
                rank=rank_num,
            )
        )
    return selected
