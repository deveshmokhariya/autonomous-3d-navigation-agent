"""Unit tests for navagent.feasibility and deterministic status decisions."""

from __future__ import annotations

from pathlib import Path
import unittest

from navagent.feasibility import (
    decide_status,
    prove_infeasibility,
    prove_no_more_distinct_routes,
)
from navagent.models import Box, Constraints, ErrorInfo, Point, Route
from navagent.planner import generate_routes
from navagent.scene import load_scene
from navagent.validator import evaluate_route

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_dataset(filename: str) -> Path:
    """Locate a provided dataset file in datasets/."""
    path = PROJECT_ROOT / "datasets" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Could not find dataset {filename!r} in datasets/.")
    return path


def _base_constraints(
    *,
    bounds: Box | None = None,
    start: Point | None = None,
    goal: Point | None = None,
    max_altitude: float = 9.0,
    max_distance: float = 30.0,
    clearance: float = 0.5,
    obstacles: tuple[Box, ...] = (),
) -> Constraints:
    """Construct clean constraints for feasibility unit tests."""
    return Constraints(
        bounds=Box(Point(0, 0, 0), Point(10, 10, 10)) if bounds is None else bounds,
        start=Point(1, 5, 2) if start is None else start,
        goal=Point(9, 5, 2) if goal is None else goal,
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=obstacles,
        preference="shortest",
    )


class TestFeasibilityProofs(unittest.TestCase):
    """Tests for sound infeasibility proofs and non-false-positive guarantees."""

    def test_case_c_is_proven_infeasible(self) -> None:
        constraints = load_scene(_resolve_dataset("case_c.json")).to_constraints()
        proof = prove_infeasibility(constraints)
        self.assertIsNotNone(proof)
        assert proof is not None
        self.assertEqual(proof.code, "WALL_SEPARATES_START_GOAL")

        decision = decide_status(constraints, [], attempts=1, proof=proof)
        self.assertEqual(decision.status, "infeasible")
        assert decision.shortfall is not None
        self.assertEqual(decision.shortfall.kind, "proven")
        self.assertEqual(decision.shortfall.code, "WALL_SEPARATES_START_GOAL")

    def test_wall_with_hole_is_not_infeasible_and_failed_search_yields_not_found(self) -> None:
        # Four slabs at x in [4, 6] framing an open hole y in [3.5, 6.5], z in [3.5, 6.5].
        obstacles = (
            Box(Point(4, 0, 0), Point(6, 3.5, 10), id="bottom_y"),
            Box(Point(4, 6.5, 0), Point(6, 10, 10), id="top_y"),
            Box(Point(4, 3.5, 0), Point(6, 6.5, 3.5), id="low_z"),
            Box(Point(4, 3.5, 6.5), Point(6, 6.5, 10), id="high_z"),
        )
        constraints = _base_constraints(obstacles=obstacles)
        self.assertIsNone(prove_infeasibility(constraints))

        # A failed search (0 valid routes after 12 attempts) must NEVER yield infeasible.
        decision = decide_status(constraints, [], attempts=12)
        self.assertEqual(decision.status, "not_found")
        assert decision.shortfall is not None
        self.assertEqual(decision.shortfall.kind, "budget_exhausted")

        # Planner actually finds a valid route through the hole.
        routes = generate_routes(constraints, strategy="shortest", max_candidates=1)
        self.assertGreaterEqual(len(routes), 1)
        evaluated = evaluate_route(routes[0], constraints)
        self.assertTrue(evaluated.is_validated_valid)

    def test_two_half_walls_that_together_block_are_proven_infeasible(self) -> None:
        # Overlapping two half-walls in y (neither alone spans y=0..10).
        overlapping = _base_constraints(
            obstacles=(
                Box(Point(4, 0, 0), Point(6, 5.2, 10), id="H1"),
                Box(Point(4, 4.8, 0), Point(6, 10, 10), id="H2"),
            )
        )
        proof_overlap = prove_infeasibility(overlapping)
        self.assertIsNotNone(proof_overlap)
        assert proof_overlap is not None
        self.assertEqual(proof_overlap.code, "WALL_SEPARATES_START_GOAL")

        # Non-touching boxes whose clearance buffers overlap (gap 0.8 m < 2 * 0.5 m).
        clearance_overlap = _base_constraints(
            obstacles=(
                Box(Point(4, 0, 0), Point(6, 4.6, 10), id="G1"),
                Box(Point(4, 5.4, 0), Point(6, 10, 10), id="G2"),
            )
        )
        proof_clr = prove_infeasibility(clearance_overlap)
        self.assertIsNotNone(proof_clr)
        assert proof_clr is not None
        self.assertEqual(proof_clr.code, "WALL_SEPARATES_START_GOAL")

    def test_zero_width_gap_stays_feasible(self) -> None:
        # Case B has an exact zero-width valid passage at y = 2.5.
        case_b = load_scene(_resolve_dataset("case_b.json")).to_constraints()
        self.assertIsNone(prove_infeasibility(case_b))

        # Two full-height half-walls separated by exactly 2 * clearance (gap at y = 5.0).
        zero_width_wall = _base_constraints(
            obstacles=(
                Box(Point(4, 0, 0), Point(6, 4.5, 10), id="W_low"),
                Box(Point(4, 5.5, 0), Point(6, 10, 10), id="W_high"),
            )
        )
        self.assertIsNone(prove_infeasibility(zero_width_wall))
        routes = generate_routes(zero_width_wall, strategy="shortest", max_candidates=1)
        self.assertEqual(len(routes), 1)
        evaluated = evaluate_route(routes[0], zero_width_wall)
        self.assertTrue(evaluated.is_validated_valid)

    def test_distance_limit_too_small_is_proven_infeasible(self) -> None:
        # Straight distance from (1,5,2) to (9,5,2) is 8.0 m.
        constraints = _base_constraints(max_distance=7.9)
        proof = prove_infeasibility(constraints)
        self.assertIsNotNone(proof)
        assert proof is not None
        self.assertEqual(proof.code, "DISTANCE_LIMIT")

        decision = decide_status(constraints, [], attempts=0, proof=proof)
        self.assertEqual(decision.status, "infeasible")
        assert decision.shortfall is not None
        self.assertEqual(decision.shortfall.kind, "proven")

    def test_start_inside_obstacle_and_invalid_endpoints(self) -> None:
        start_in_obs = _base_constraints(
            start=Point(5, 5, 2),
            obstacles=(Box(Point(4, 3, 0), Point(6, 7, 5), id="O1"),),
        )
        proof_obs = prove_infeasibility(start_in_obs)
        self.assertIsNotNone(proof_obs)
        assert proof_obs is not None
        self.assertEqual(proof_obs.code, "START_OR_GOAL_INVALID")

        goal_out_bounds = _base_constraints(goal=Point(10.5, 5, 2))
        proof_bnd = prove_infeasibility(goal_out_bounds)
        self.assertIsNotNone(proof_bnd)
        assert proof_bnd is not None
        self.assertEqual(proof_bnd.code, "START_OR_GOAL_INVALID")

        start_above_alt = _base_constraints(start=Point(1, 5, 9.5), max_altitude=9.0)
        proof_alt = prove_infeasibility(start_above_alt)
        self.assertIsNotNone(proof_alt)
        assert proof_alt is not None
        self.assertEqual(proof_alt.code, "START_OR_GOAL_INVALID")


class TestStatusDecision(unittest.TestCase):
    """Tests for ok, partial (proven vs budget_exhausted), not_found, error, and honesty."""

    def test_partial_proven_in_narrow_tunnel(self) -> None:
        # 1.2 m x 1.2 m tunnel around y=5, z=2: max distance from R1 anywhere inside is ~0.85 m < 1.5 m.
        tunnel = _base_constraints(
            bounds=Box(Point(0, 4.4, 1.4), Point(10, 5.6, 2.6)),
            max_altitude=3.0,
            max_distance=15.0,
            obstacles=(),
        )
        r1 = evaluate_route(
            Route(waypoints=(tunnel.start, tunnel.goal), id="R1", rank=1),
            tunnel,
        )
        self.assertTrue(r1.is_validated_valid)
        self.assertIsNotNone(prove_no_more_distinct_routes(tunnel, [r1]))

        decision = decide_status(tunnel, [r1], attempts=2)
        self.assertEqual(decision.status, "partial")
        assert decision.shortfall is not None
        self.assertEqual(decision.shortfall.kind, "proven")
        self.assertEqual(decision.shortfall.code, "FEWER_DISTINCT_ROUTES_EXIST")

    def test_partial_budget_exhausted_when_more_routes_could_exist(self) -> None:
        constraints = load_scene(_resolve_dataset("case_a.json")).to_constraints()
        raw = generate_routes(constraints, strategy="shortest", max_candidates=1)
        r1 = evaluate_route(raw[0], constraints)
        self.assertIsNone(prove_no_more_distinct_routes(constraints, [r1]))

        decision = decide_status(constraints, [r1], attempts=12)
        self.assertEqual(decision.status, "partial")
        assert decision.shortfall is not None
        self.assertEqual(decision.shortfall.kind, "budget_exhausted")

    def test_ok_error_and_honesty_guard(self) -> None:
        constraints = load_scene(_resolve_dataset("case_a.json")).to_constraints()
        raw3 = generate_routes(constraints, strategy="shortest", max_candidates=3)
        eval3 = [evaluate_route(r, constraints) for r in raw3]

        ok_decision = decide_status(constraints, eval3, attempts=1)
        self.assertEqual(ok_decision.status, "ok")
        self.assertIsNone(ok_decision.shortfall)

        err_decision = decide_status(
            None,
            [],
            attempts=0,
            error=ErrorInfo(code="MALFORMED_INPUT", message="Bad JSON."),
        )
        self.assertEqual(err_decision.status, "error")
        assert err_decision.error is not None
        self.assertEqual(err_decision.error.code, "MALFORMED_INPUT")

        unvalidated = Route(waypoints=(constraints.start, constraints.goal))
        with self.assertRaises(ValueError):
            decide_status(constraints, [unvalidated], attempts=1)


if __name__ == "__main__":
    unittest.main()
