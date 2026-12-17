"""Unit tests for navagent.geometry and navagent.validator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import unittest

from navagent.geometry import (
    interpolate_segment,
    point_distance,
    point_to_box_distance,
    route_length,
    route_min_clearance,
    segment_to_box_distance,
)
from navagent.models import Box, Constraints, Point, Route
from navagent.scene import load_scene
from navagent.validator import evaluate_route, validate

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_file(subdir: str, filename: str) -> Path:
    """Locate a provided file in its required subdirectory."""
    path = PROJECT_ROOT / subdir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Could not find {filename!r} in {subdir}/.")
    return path


def _make_constraints(
    *,
    max_altitude: float = 9.0,
    max_distance: float = 30.0,
    clearance: float = 0.5,
    obstacles: tuple[Box, ...] | None = None,
) -> Constraints:
    """Construct clean generic constraints for isolated validator checks."""
    default_obs = (Box(Point(4, 3, 0), Point(6, 7, 5), id="O1"),)
    return Constraints(
        bounds=Box(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=default_obs if obstacles is None else obstacles,
        preference="shortest",
    )


class TestGeometry(unittest.TestCase):
    """Tests for exact segment-to-box distance, length, and clearance."""

    def setUp(self) -> None:
        self.box = Box(Point(4, 3, 0), Point(6, 7, 5), id="B1")

    def test_segment_passing_through_box_with_both_ends_outside(self) -> None:
        dist = segment_to_box_distance(Point(1, 5, 2), Point(9, 5, 2), self.box)
        self.assertEqual(dist, 0.0)

        diag_dist = segment_to_box_distance(Point(2, 1, -1), Point(8, 9, 6), self.box)
        self.assertEqual(diag_dist, 0.0)

    def test_face_edge_and_corner_hand_computed_distances(self) -> None:
        # Face case: parallel to +y face at y = 7.6 (distance 0.6 m).
        face_dist = segment_to_box_distance(Point(3.4, 7.6, 2), Point(6.6, 7.6, 2), self.box)
        self.assertAlmostEqual(face_dist, 0.6, places=12)

        # Edge case: P(t) = (2+2t, 5, 5+2t), closest to edge (x=4, z=5) at t=0.5 -> sqrt(2).
        edge_dist = segment_to_box_distance(Point(2, 5, 5), Point(4, 5, 7), self.box)
        self.assertAlmostEqual(edge_dist, math.sqrt(2.0), places=12)

        # Corner case: P(t) = (2+2t, 9-2t, 6+2t), closest to corner (4,7,5) at t=0.5 -> sqrt(6).
        corner_dist = segment_to_box_distance(Point(2, 9, 6), Point(4, 7, 8), self.box)
        self.assertAlmostEqual(corner_dist, math.sqrt(6.0), places=12)

        # Crossing planes without entering box: P(t) = (2+6t, 8, 6-2t), min dist = 1.0.
        cross_dist = segment_to_box_distance(Point(2, 8, 6), Point(8, 8, 4), self.box)
        self.assertAlmostEqual(cross_dist, 1.0, places=12)

    def test_zero_length_segment(self) -> None:
        outside = Point(1, 8, 6)
        # dx = 3, dy = 1, dz = 1 -> sqrt(11)
        expected = math.sqrt(3.0**2 + 1.0**2 + 1.0**2)
        self.assertAlmostEqual(
            segment_to_box_distance(outside, outside, self.box),
            expected,
            places=12,
        )
        inside = Point(5, 5, 2)
        self.assertEqual(segment_to_box_distance(inside, inside, self.box), 0.0)

    def test_empty_obstacles_min_clearance_is_bounds_diagonal(self) -> None:
        bounds = Box(Point(0, 0, 0), Point(10, 10, 10))
        waypoints = (Point(1, 5, 2), Point(9, 5, 2))
        expected_diag = math.sqrt(300.0)
        self.assertAlmostEqual(
            route_min_clearance(waypoints, bounds, ()),
            expected_diag,
            places=12,
        )

    def test_analytic_vs_dense_sampling_1000_random_pairs(self) -> None:
        rng = random.Random(20261214)
        samples = 4000

        for idx in range(1000):
            x0, x1 = sorted((rng.uniform(-10, 10), rng.uniform(-10, 10)))
            y0, y1 = sorted((rng.uniform(-10, 10), rng.uniform(-10, 10)))
            z0, z1 = sorted((rng.uniform(-10, 10), rng.uniform(-10, 10)))
            # Include occasional zero-thickness faces in deterministic test mix.
            if idx % 20 == 0:
                x1 = x0
            box = Box(Point(x0, y0, z0), Point(x1, y1, z1), id=f"R{idx}")

            p_start = Point(rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(-15, 15))
            if idx % 25 == 0:
                p_end = p_start
            else:
                p_end = Point(rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(-15, 15))

            analytic = segment_to_box_distance(p_start, p_end, box)
            seg_len = point_distance(p_start, p_end)
            sampled_min = min(
                point_to_box_distance(interpolate_segment(p_start, p_end, i / samples), box)
                for i in range(samples + 1)
            )
            max_discretization_gap = (seg_len / (2.0 * samples)) + 1e-11
            self.assertLessEqual(analytic, sampled_min + 1e-11)
            self.assertLessEqual(sampled_min - analytic, max_discretization_gap)


class TestValidator(unittest.TestCase):
    """Tests for deterministic route validation and sample_result_case_a.json parity."""

    def test_clearance_boundary_touching_and_inside_tolerance(self) -> None:
        constraints = _make_constraints(clearance=0.5)
        exact_touch = Route(
            waypoints=(
                Point(1, 5, 2),
                Point(3.5, 7.5, 2),
                Point(6.5, 7.5, 2),
                Point(9, 5, 2),
            )
        )
        res_exact = validate(exact_touch, constraints)
        self.assertTrue(res_exact.is_valid)
        self.assertTrue(res_exact.checks["obstacle_clearance"])

        slightly_inside = Route(
            waypoints=(
                Point(1, 5, 2),
                Point(3.5, 7.5 - 1e-4, 2),
                Point(6.5, 7.5 - 1e-4, 2),
                Point(9, 5, 2),
            )
        )
        res_inside = validate(slightly_inside, constraints)
        self.assertFalse(res_inside.is_valid)
        self.assertFalse(res_inside.checks["obstacle_clearance"])
        self.assertEqual(res_inside.failed_checks, ("obstacle_clearance",))

    def test_zero_clearance_allows_touching_obstacle_face(self) -> None:
        constraints = _make_constraints(clearance=0.0)
        touching_face = Route(
            waypoints=(
                Point(1, 5, 2),
                Point(4, 7, 2),
                Point(6, 7, 2),
                Point(9, 5, 2),
            )
        )
        evaluated = evaluate_route(touching_face, constraints)
        self.assertIsNotNone(evaluated.validation)
        assert evaluated.validation is not None
        self.assertTrue(evaluated.validation.is_valid)
        self.assertEqual(evaluated.min_clearance_m, 0.0)

    def test_each_geometric_check_failing_on_its_own(self) -> None:
        # 1. Only obstacle_clearance fails.
        c1 = _make_constraints()
        r_obs = Route(waypoints=(Point(1, 5, 2), Point(9, 5, 2)))
        v_obs = validate(r_obs, c1)
        self.assertFalse(v_obs.is_valid)
        self.assertEqual(v_obs.failed_checks, ("obstacle_clearance",))

        # 2. Only bounds fails (y = 10.1 > 10).
        c2 = _make_constraints(obstacles=())
        r_bnd = Route(waypoints=(Point(1, 5, 2), Point(5, 10.1, 2), Point(9, 5, 2)))
        v_bnd = validate(r_bnd, c2)
        self.assertFalse(v_bnd.is_valid)
        self.assertEqual(v_bnd.failed_checks, ("bounds",))

        # 3. Only altitude fails (z = 9.1 > 9 while still <= bounds.max.z 10).
        r_alt = Route(waypoints=(Point(1, 5, 2), Point(5, 5, 9.1), Point(9, 5, 2)))
        v_alt = validate(r_alt, c2)
        self.assertFalse(v_alt.is_valid)
        self.assertEqual(v_alt.failed_checks, ("altitude",))

        # 4. Only distance fails (length 8.0 > max_distance 7.5).
        c4 = _make_constraints(obstacles=(), max_distance=7.5)
        r_dist = Route(waypoints=(Point(1, 5, 2), Point(9, 5, 2)))
        v_dist = validate(r_dist, c4)
        self.assertFalse(v_dist.is_valid)
        self.assertEqual(v_dist.failed_checks, ("distance",))

    def test_bounds_inclusive_and_zero_length_valid_route(self) -> None:
        constraints = Constraints(
            bounds=Box(Point(0, 0, 0), Point(10, 10, 10)),
            start=Point(0, 10, 9),
            goal=Point(0, 10, 9),
            max_altitude=9.0,
            max_distance=30.0,
            clearance=0.5,
            obstacles=(),
            preference="shortest",
        )
        route = Route(waypoints=(Point(0, 10, 9), Point(0, 10, 9)))
        evaluated = evaluate_route(route, constraints)
        assert evaluated.validation is not None
        self.assertTrue(evaluated.validation.is_valid)
        self.assertEqual(evaluated.length_m, 0.0)
        self.assertAlmostEqual(
            evaluated.min_clearance_m or 0.0,
            round(math.sqrt(300.0), 3),
            places=3,
        )

    def test_structural_checks_waypoints_and_start_goal(self) -> None:
        constraints = _make_constraints(obstacles=())

        # Fewer than 2 waypoints.
        v_one = validate(Route(waypoints=(Point(1, 5, 2),)), constraints)
        self.assertFalse(v_one.is_valid)

        # More than 30 waypoints (31 points along valid straight line).
        wps_31 = tuple(Point(1.0 + 8.0 * i / 30.0, 5.0, 2.0) for i in range(31))
        v_31 = validate(Route(waypoints=wps_31), constraints)
        self.assertFalse(v_31.is_valid)
        self.assertEqual(v_31.failed_checks, ())
        self.assertTrue(any("30" in r for r in v_31.reasons))

        # Exactly 30 waypoints is valid.
        wps_30 = tuple(Point(1.0 + 8.0 * i / 29.0, 5.0, 2.0) for i in range(30))
        v_30 = validate(Route(waypoints=wps_30), constraints)
        self.assertTrue(v_30.is_valid)

        # Wrong start.
        v_start = validate(Route(waypoints=(Point(1.1, 5, 2), Point(9, 5, 2))), constraints)
        self.assertFalse(v_start.is_valid)
        self.assertEqual(v_start.failed_checks, ())

        # Wrong goal.
        v_goal = validate(Route(waypoints=(Point(1, 5, 2), Point(8.9, 5, 2))), constraints)
        self.assertFalse(v_goal.is_valid)
        self.assertEqual(v_goal.failed_checks, ())

    def test_recompute_sample_result_case_a_metrics(self) -> None:
        scene_a = load_scene(_resolve_file("datasets", "case_a.json"))
        constraints = scene_a.to_constraints()

        sample_path = _resolve_file("examples", "sample_result_case_a.json")
        sample = json.loads(sample_path.read_text(encoding="utf-8"))

        for route_entry in sample["routes"]:
            waypoints = tuple(Point(*pt) for pt in route_entry["waypoints"])
            evaluated = evaluate_route(Route(waypoints=waypoints, id=route_entry["id"]), constraints)
            assert evaluated.validation is not None
            self.assertTrue(evaluated.validation.is_valid)
            self.assertEqual(evaluated.validation.to_schema_dict(), route_entry["validation"])

            computed_len = route_length(waypoints)
            computed_clr = route_min_clearance(
                waypoints,
                constraints.bounds,
                constraints.obstacles,
            )
            self.assertAlmostEqual(computed_len, route_entry["length_m"], delta=0.01)
            self.assertAlmostEqual(computed_clr, route_entry["min_clearance_m"], delta=0.01)
            self.assertEqual(evaluated.length_m, route_entry["length_m"])
            self.assertEqual(evaluated.min_clearance_m, route_entry["min_clearance_m"])

        for rejected_entry in sample["rejected_routes"]:
            waypoints = tuple(Point(*pt) for pt in rejected_entry["waypoints"])
            evaluated = evaluate_route(Route(waypoints=waypoints, id=rejected_entry["id"]), constraints)
            assert evaluated.validation is not None
            self.assertFalse(evaluated.validation.is_valid)
            self.assertEqual(
                list(evaluated.validation.failed_checks),
                rejected_entry["failed_checks"],
            )


if __name__ == "__main__":
    unittest.main()
