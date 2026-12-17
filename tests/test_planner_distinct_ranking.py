"""Unit tests for navagent.planner, navagent.distinct, and navagent.ranking."""

from __future__ import annotations

from pathlib import Path
import unittest

from navagent.distinct import are_routes_distinct, directed_separation
from navagent.models import Box, Constraints, Point, Route, ValidationResult
from navagent.planner import generate_routes
from navagent.ranking import select_top_distinct_routes, sort_valid_routes
from navagent.scene import load_scene
from navagent.validator import evaluate_route

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_dataset(filename: str) -> Path:
    """Locate a provided dataset file in datasets/."""
    path = PROJECT_ROOT / "datasets" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Could not find dataset {filename!r} in datasets/.")
    return path


def _make_evaluated_route(
    waypoints: tuple[Point, ...],
    *,
    length_m: float,
    min_clearance_m: float,
    route_id: str = "C",
) -> Route:
    """Create a validated Route with explicit metrics for deterministic ranking tests."""
    return Route(
        waypoints=waypoints,
        id=route_id,
        length_m=length_m,
        min_clearance_m=min_clearance_m,
        validation=ValidationResult.valid(),
    )


def _format_routes(label: str, routes: list[Route]) -> str:
    """Format evaluated routes and metrics for readable test output."""
    lines = [f"\n=== {label} ({len(routes)} routes) ==="]
    for r in routes:
        wps = [wp.to_list() for wp in r.waypoints]
        lines.append(
            f"  {r.id or '-'} (rank={r.rank}, strategy={r.strategy}): "
            f"length_m={r.length_m}, min_clearance_m={r.min_clearance_m}, "
            f"waypoints={wps}"
        )
    return "\n".join(lines)


class TestDistinctness(unittest.TestCase):
    """Tests for vectorized 0.02 m sampling and strict bidirectional distinctness."""

    def test_wiggled_copy_and_one_sided_excursion_are_not_distinct(self) -> None:
        base = Route(waypoints=(Point(1, 5, 2), Point(9, 5, 2)))
        # Wiggle of 0.8 m around base (< 1.5 m).
        wiggled = Route(
            waypoints=(
                Point(1, 5, 2),
                Point(3, 5.8, 2),
                Point(5, 4.2, 2),
                Point(7, 5.7, 2),
                Point(9, 5, 2),
            )
        )
        self.assertFalse(are_routes_distinct(base, wiggled))
        self.assertLess(directed_separation(base, wiggled), 1.5)

        # One-sided sharp spike: spike apex is 1.6 m from base,
        # but base points stay within < 1.5 m of the spike legs.
        one_sided_spike = Route(
            waypoints=(
                Point(1, 5, 2),
                Point(4.8, 5, 2),
                Point(5.0, 6.6, 2),
                Point(5.2, 5, 2),
                Point(9, 5, 2),
            )
        )
        self.assertFalse(are_routes_distinct(base, one_sided_spike))

    def test_clearly_separated_routes_are_distinct(self) -> None:
        plus_y = Route(
            waypoints=(Point(1, 5, 2), Point(3.5, 7.5, 2), Point(6.5, 7.5, 2), Point(9, 5, 2))
        )
        minus_y = Route(
            waypoints=(Point(1, 5, 2), Point(3.5, 2.5, 2), Point(6.5, 2.5, 2), Point(9, 5, 2))
        )
        self.assertTrue(are_routes_distinct(plus_y, minus_y))
        self.assertGreaterEqual(directed_separation(plus_y, minus_y), 1.5)


class TestRanking(unittest.TestCase):
    """Tests for 0.001 m tie-breaking levels and non-blocking distinct selection."""

    def test_all_tie_break_levels_for_shortest_and_clearance(self) -> None:
        # Level 1 (primary difference > 0.001): ascending length / descending clearance.
        r_short = _make_evaluated_route(
            (Point(1, 5, 2), Point(9, 5, 2)),
            length_m=10.000,
            min_clearance_m=0.500,
            route_id="short",
        )
        r_long = _make_evaluated_route(
            (Point(1, 5, 2), Point(5, 8, 2), Point(9, 5, 2)),
            length_m=10.005,
            min_clearance_m=2.000,
            route_id="long",
        )
        self.assertEqual(
            [r.id for r in sort_valid_routes([r_long, r_short], "shortest")],
            ["short", "long"],
        )
        self.assertEqual(
            [r.id for r in sort_valid_routes([r_short, r_long], "clearance")],
            ["long", "short"],
        )

        # Level 2 (primary within 0.001 m): tie broken by secondary metric.
        tie_low_clr = _make_evaluated_route(
            (Point(1, 5, 2), Point(9, 5, 2)),
            length_m=10.000,
            min_clearance_m=0.600,
            route_id="low_clr",
        )
        tie_high_clr = _make_evaluated_route(
            (Point(1, 5, 2), Point(5, 5.1, 2), Point(9, 5, 2)),
            length_m=10.001,
            min_clearance_m=1.200,
            route_id="high_clr",
        )
        self.assertEqual(
            [r.id for r in sort_valid_routes([tie_low_clr, tie_high_clr], "shortest")],
            ["high_clr", "low_clr"],
        )

        clr_tie_long = _make_evaluated_route(
            (Point(1, 5, 2), Point(9, 5, 2)),
            length_m=12.000,
            min_clearance_m=1.500,
            route_id="clr_long",
        )
        clr_tie_short = _make_evaluated_route(
            (Point(1, 5, 2), Point(5, 5.1, 2), Point(9, 5, 2)),
            length_m=11.000,
            min_clearance_m=1.499,
            route_id="clr_short",
        )
        self.assertEqual(
            [r.id for r in sort_valid_routes([clr_tie_long, clr_tie_short], "clearance")],
            ["clr_short", "clr_long"],
        )

        # Level 3 (primary & secondary tied): fewer waypoints wins.
        many_wps = _make_evaluated_route(
            (Point(1, 5, 2), Point(3, 5, 2), Point(6, 5, 2), Point(9, 5, 2)),
            length_m=10.000,
            min_clearance_m=1.000,
            route_id="4wps",
        )
        fewer_wps = _make_evaluated_route(
            (Point(1, 5, 2), Point(5, 5, 2), Point(9, 5, 2)),
            length_m=10.000,
            min_clearance_m=1.000,
            route_id="3wps",
        )
        self.assertEqual(
            [r.id for r in sort_valid_routes([many_wps, fewer_wps], "shortest")],
            ["3wps", "4wps"],
        )

        # Level 4 (all metrics & waypoint count tied): lexicographic waypoint order.
        lex_hi = _make_evaluated_route(
            (Point(1, 5, 2), Point(5, 7.5, 2), Point(9, 5, 2)),
            length_m=10.071,
            min_clearance_m=0.500,
            route_id="lex_hi",
        )
        lex_lo = _make_evaluated_route(
            (Point(1, 5, 2), Point(5, 2.5, 2), Point(9, 5, 2)),
            length_m=10.071,
            min_clearance_m=0.500,
            route_id="lex_lo",
        )
        self.assertEqual(
            [r.id for r in sort_valid_routes([lex_hi, lex_lo], "shortest")],
            ["lex_lo", "lex_hi"],
        )

    def test_greedy_second_choice_does_not_block_finding_three(self) -> None:
        # r0 at y=2.0 (best), r_blocker at y=7.0 (2nd shortest), r_a at y=8.2, r_b at y=5.8.
        # r_blocker is < 1.5 m from BOTH r_a (1.2 m) and r_b (1.2 m), whereas
        # r_a and r_b are 2.4 m apart! Naive greedy picks [r0, r_blocker] and gets stuck at 2.
        r0 = _make_evaluated_route(
            (Point(1, 5, 2), Point(2, 2.0, 2), Point(8, 2.0, 2), Point(9, 5, 2)),
            length_m=10.0,
            min_clearance_m=1.0,
            route_id="r0",
        )
        r_blocker = _make_evaluated_route(
            (Point(1, 5, 2), Point(2, 7.0, 2), Point(8, 7.0, 2), Point(9, 5, 2)),
            length_m=10.1,
            min_clearance_m=1.0,
            route_id="r_blocker",
        )
        r_a = _make_evaluated_route(
            (Point(1, 5, 2), Point(2, 8.2, 2), Point(8, 8.2, 2), Point(9, 5, 2)),
            length_m=10.2,
            min_clearance_m=1.0,
            route_id="r_a",
        )
        r_b = _make_evaluated_route(
            (Point(1, 5, 2), Point(2, 5.8, 2), Point(8, 5.8, 2), Point(9, 5, 2)),
            length_m=10.3,
            min_clearance_m=1.0,
            route_id="r_b",
        )

        selected = select_top_distinct_routes(
            [r_b, r_blocker, r_a, r0],
            "shortest",
            max_routes=3,
        )
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected[0].waypoints, r0.waypoints)
        self.assertEqual([r.id for r in selected], ["R1", "R2", "R3"])
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                self.assertTrue(are_routes_distinct(selected[i], selected[j]))


class TestPlanner(unittest.TestCase):
    """Tests for generic non-uniform lattice A* planning across cases and strategies."""

    def test_case_a_finds_three_distinct_valid_routes_deterministically(self) -> None:
        constraints = load_scene(_resolve_dataset("case_a.json")).to_constraints()

        raw1 = generate_routes(constraints, strategy="shortest", max_candidates=3)
        raw2 = generate_routes(constraints, strategy="shortest", max_candidates=3)
        self.assertEqual(
            [[wp.as_tuple() for wp in r.waypoints] for r in raw1],
            [[wp.as_tuple() for wp in r.waypoints] for r in raw2],
        )

        evaluated = [evaluate_route(r, constraints) for r in raw1]
        selected = select_top_distinct_routes(evaluated, constraints.preference)
        print(_format_routes("Case A (shortest)", selected))

        self.assertEqual(len(selected), 3)
        for route in selected:
            assert route.validation is not None
            self.assertTrue(route.validation.is_valid)
            self.assertLessEqual(len(route.waypoints), 30)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertTrue(are_routes_distinct(selected[i], selected[j]))

    def test_case_b_discovers_narrow_passage_and_all_routes(self) -> None:
        constraints = load_scene(_resolve_dataset("case_b.json")).to_constraints()

        candidates: list[Route] = []
        candidates.extend(generate_routes(constraints, strategy="shortest", max_candidates=3))
        candidates.extend(generate_routes(constraints, strategy="side_detour", side="auto", max_candidates=6))
        evaluated = [evaluate_route(r, constraints) for r in candidates]
        valid = [r for r in evaluated if r.is_validated_valid]
        print(_format_routes("Case B (all valid candidates)", valid))

        # Verify the narrow y = 2.5 passage between O1 (y=3..7) and O2 (y=0..2) is discovered.
        uses_narrow_passage = any(
            any(
                abs(wp.y - 2.5) <= 0.05 and 3.0 <= wp.x <= 7.0 and wp.z <= 4.0 + 1e-6
                for wp in route.waypoints
            )
            for route in valid
        )
        self.assertTrue(uses_narrow_passage)

        top3 = select_top_distinct_routes(valid, constraints.preference, max_routes=3)
        print(_format_routes("Case B (top 3 selected shortest)", top3))
        self.assertEqual(len(top3), 3)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertTrue(are_routes_distinct(top3[i], top3[j]))

    def test_case_b_clearance_preference_reaches_three_meters(self) -> None:
        base_constraints = load_scene(_resolve_dataset("case_b.json")).to_constraints()
        clearance_constraints = base_constraints.with_updates(preference="clearance")

        raw = generate_routes(clearance_constraints, strategy="clearance", max_candidates=3)
        evaluated = [evaluate_route(r, clearance_constraints) for r in raw]
        valid = [r for r in evaluated if r.is_validated_valid]
        selected = select_top_distinct_routes(valid, "clearance", max_routes=3)
        print(_format_routes("Case B (clearance preference)", selected))

        self.assertEqual(len(selected), 3)
        assert selected[0].min_clearance_m is not None
        self.assertAlmostEqual(selected[0].min_clearance_m, 3.0, delta=0.02)

    def test_non_integer_start_goal_and_shifted_bounds(self) -> None:
        constraints = Constraints(
            bounds=Box(Point(-5.0, -4.0, -1.0), Point(15.0, 14.0, 11.0)),
            start=Point(-2.35, 3.47, 1.85),
            goal=Point(12.63, 4.19, 2.15),
            max_altitude=8.5,
            max_distance=45.0,
            clearance=0.6,
            obstacles=(
                Box(Point(3.2, 1.1, -1.0), Point(5.8, 6.4, 5.5), id="BLK_1"),
            ),
            preference="shortest",
        )
        raw = generate_routes(constraints, strategy="shortest", max_candidates=3)
        evaluated = [evaluate_route(r, constraints) for r in raw]
        selected = select_top_distinct_routes(evaluated, constraints.preference)
        print(_format_routes("Generic non-integer scene", selected))

        self.assertEqual(len(selected), 3)
        for route in selected:
            assert route.validation is not None
            self.assertTrue(route.validation.is_valid)
            self.assertEqual(route.waypoints[0], constraints.start)
            self.assertEqual(route.waypoints[-1], constraints.goal)


if __name__ == "__main__":
    unittest.main()
