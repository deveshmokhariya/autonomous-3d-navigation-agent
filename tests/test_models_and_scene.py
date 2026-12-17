"""Unit tests for navagent.models and navagent.scene."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from navagent.models import (
    Box,
    Constraints,
    MalformedInputError,
    Point,
    Route,
    Scene,
    ValidationResult,
)
from navagent.scene import load_scene, parse_scene, parse_scene_dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_dataset(filename: str) -> Path:
    """Locate a provided dataset file in datasets/."""
    path = PROJECT_ROOT / "datasets" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Could not find dataset {filename!r} in datasets/.")
    return path


def _valid_scene_dict() -> dict[str, object]:
    """Return a minimal valid scene dictionary for mutation-based negative tests."""
    return {
        "id": "S1",
        "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
        "start": [1, 5, 2],
        "goal": [9, 5, 2],
        "max_altitude": 9,
        "max_distance": 30,
        "clearance": 0.5,
        "obstacles": [
            {"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]},
        ],
        "preference": "shortest",
    }


class TestModels(unittest.TestCase):
    """Tests for immutable domain models and validation invariants."""

    def test_point_normalizes_numbers_and_rejects_invalid(self) -> None:
        pt = Point(1, 2.5, 3)
        self.assertEqual(pt.as_tuple(), (1.0, 2.5, 3.0))
        self.assertEqual(pt.to_list(), [1.0, 2.5, 3.0])

        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "1"):
            with self.assertRaises(MalformedInputError):
                Point(bad, 0, 0)  # type: ignore[arg-type]

    def test_box_invariants(self) -> None:
        box = Box(Point(0, 0, 0), Point(0, 5, 5), id="thin_wall")
        self.assertEqual(box.to_dict()["id"], "thin_wall")

        with self.assertRaises(MalformedInputError):
            Box(Point(5, 0, 0), Point(4, 5, 5), id="bad_x")

        with self.assertRaises(MalformedInputError):
            Box(Point(0, 0, 0), Point(1, 1, 1), id="   ")

    def test_constraints_updates_and_applied_dict(self) -> None:
        scene = load_scene(_resolve_dataset("case_a.json"))
        c1 = scene.to_constraints()
        self.assertEqual(c1.obstacle_ids, ("O1",))
        self.assertEqual(
            c1.to_applied_dict(),
            {
                "start": [1.0, 5.0, 2.0],
                "goal": [9.0, 5.0, 2.0],
                "max_altitude": 9.0,
                "max_distance": 30.0,
                "clearance": 0.5,
                "obstacle_ids": ["O1"],
            },
        )
        c2 = c1.with_updates(max_altitude=4, preference="clearance")
        self.assertEqual(c2.max_altitude, 4.0)
        self.assertEqual(c2.preference, "clearance")
        self.assertEqual(c2.clearance, 0.5)
        self.assertEqual(c1.max_altitude, 9.0)

        with self.assertRaises(MalformedInputError):
            c1.with_updates(max_distance=0)
        with self.assertRaises(MalformedInputError):
            c1.with_updates(clearance=-0.1)

    def test_route_validation_serialization_honesty_rule(self) -> None:
        waypoints = (Point(1, 5, 2), Point(9, 5, 2))
        unvalidated = Route(waypoints=waypoints, id="R1", rank=1, length_m=8.0, min_clearance_m=1.0)
        self.assertFalse(unvalidated.is_validated_valid)
        with self.assertRaises(ValueError):
            unvalidated.to_route_dict()

        invalid_val = ValidationResult.from_checks(
            {
                "obstacle_clearance": False,
                "bounds": True,
                "altitude": True,
                "distance": True,
            },
            reasons=("Passes through O1",),
        )
        rejected = Route(waypoints=waypoints, id="X1", validation=invalid_val)
        self.assertFalse(rejected.is_validated_valid)
        with self.assertRaises(ValueError):
            rejected.to_route_dict()
        self.assertEqual(
            rejected.to_rejected_dict(),
            {
                "id": "X1",
                "waypoints": [[1.0, 5.0, 2.0], [9.0, 5.0, 2.0]],
                "failed_checks": ["obstacle_clearance"],
            },
        )

        valid_route = Route(
            waypoints=waypoints,
            id="R1",
            rank=1,
            length_m=8.0,
            min_clearance_m=1.0,
            validation=ValidationResult.valid(),
        )
        self.assertTrue(valid_route.is_validated_valid)
        self.assertEqual(valid_route.to_route_dict()["validation"]["status"], "valid")


class TestSceneLoading(unittest.TestCase):
    """Tests for loading public datasets and rejecting all malformed inputs."""

    def test_load_all_three_public_datasets(self) -> None:
        scene_a = load_scene(_resolve_dataset("case_a.json"))
        self.assertIsInstance(scene_a, Scene)
        self.assertEqual(scene_a.id, "A")
        self.assertEqual(scene_a.bounds.min_point, Point(0, 0, 0))
        self.assertEqual(scene_a.bounds.max_point, Point(10, 10, 10))
        self.assertEqual(scene_a.start, Point(1, 5, 2))
        self.assertEqual(scene_a.goal, Point(9, 5, 2))
        self.assertEqual(scene_a.max_altitude, 9.0)
        self.assertEqual(scene_a.max_distance, 30.0)
        self.assertEqual(scene_a.clearance, 0.5)
        self.assertEqual(scene_a.preference, "shortest")
        self.assertEqual([obs.id for obs in scene_a.obstacles], ["O1"])

        scene_b = load_scene(_resolve_dataset("case_b.json"))
        self.assertEqual(scene_b.id, "B")
        self.assertEqual(scene_b.max_altitude, 4.0)
        self.assertEqual([obs.id for obs in scene_b.obstacles], ["O1", "O2"])
        self.assertEqual(scene_b.obstacles[1].min_point, Point(4, 0, 0))
        self.assertEqual(scene_b.obstacles[1].max_point, Point(6, 2, 9))

        scene_c = load_scene(_resolve_dataset("case_c.json"))
        self.assertEqual(scene_c.id, "C")
        self.assertEqual(scene_c.max_altitude, 9.0)
        self.assertEqual([obs.id for obs in scene_c.obstacles], ["wall"])
        self.assertEqual(scene_c.obstacles[0].min_point, Point(4, 0, 0))
        self.assertEqual(scene_c.obstacles[0].max_point, Point(6, 10, 10))

    def test_empty_obstacles_and_zero_clearance_are_valid(self) -> None:
        payload = _valid_scene_dict()
        payload["obstacles"] = []
        payload["clearance"] = 0
        payload["preference"] = "clearance"
        scene = parse_scene_dict(payload)
        self.assertEqual(scene.obstacles, ())
        self.assertEqual(scene.clearance, 0.0)
        self.assertEqual(scene.preference, "clearance")

    def test_out_of_bounds_start_or_goal_is_not_malformed_input(self) -> None:
        payload = _valid_scene_dict()
        payload["start"] = [-5, 5, 2]
        scene = parse_scene_dict(payload)
        self.assertEqual(scene.start, Point(-5, 5, 2))

    def test_reject_invalid_json_and_missing_files(self) -> None:
        for bad_text in ("", "   ", "{bad json", "[1, 2, 3]", "null", '"hello"'):
            with self.subTest(bad_text=bad_text):
                with self.assertRaises(MalformedInputError):
                    parse_scene(bad_text)

        with self.assertRaises(MalformedInputError):
            load_scene(PROJECT_ROOT / "nonexistent_scene_file.json")

        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_file = Path(tmp_dir) / "bad_utf8.json"
            bad_file.write_bytes(b"\xff\xfe\xfd")
            with self.assertRaises(MalformedInputError):
                load_scene(bad_file)

    def test_reject_missing_required_fields(self) -> None:
        required_top = (
            "id",
            "bounds",
            "start",
            "goal",
            "max_altitude",
            "max_distance",
            "clearance",
            "obstacles",
            "preference",
        )
        for field in required_top:
            with self.subTest(missing_top=field):
                payload = _valid_scene_dict()
                del payload[field]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

        for bounds_key in ("min", "max"):
            with self.subTest(missing_bounds=bounds_key):
                payload = _valid_scene_dict()
                del payload["bounds"][bounds_key]  # type: ignore[index]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

        for obs_key in ("id", "min", "max"):
            with self.subTest(missing_obs=obs_key):
                payload = _valid_scene_dict()
                del payload["obstacles"][0][obs_key]  # type: ignore[index]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

    def test_reject_wrong_types(self) -> None:
        mutations: list[tuple[str, object]] = [
            ("id", 123),
            ("id", ""),
            ("id", "   "),
            ("bounds", [0, 0, 0, 10, 10, 10]),
            ("start", {"x": 1, "y": 5, "z": 2}),
            ("goal", "9,5,2"),
            ("max_altitude", "9"),
            ("max_distance", "30"),
            ("clearance", "0.5"),
            ("obstacles", {"O1": {}}),
            ("obstacles", ["not_a_dict"]),
            ("preference", 1),
            ("preference", None),
        ]
        for key, bad_val in mutations:
            with self.subTest(key=key, bad_val=bad_val):
                payload = _valid_scene_dict()
                payload[key] = bad_val
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

        payload_bad_tuple = _valid_scene_dict()
        payload_bad_tuple["start"] = (1, 5, 2)
        with self.assertRaises(MalformedInputError):
            parse_scene_dict(payload_bad_tuple)

        payload_bad_obs_id = _valid_scene_dict()
        payload_bad_obs_id["obstacles"][0]["id"] = ""  # type: ignore[index]
        with self.assertRaises(MalformedInputError):
            parse_scene_dict(payload_bad_obs_id)

    def test_reject_booleans_used_as_numbers(self) -> None:
        scalar_bools = (
            ("max_altitude", True),
            ("max_altitude", False),
            ("max_distance", True),
            ("clearance", False),
        )
        for key, val in scalar_bools:
            with self.subTest(field=key, val=val):
                payload = _valid_scene_dict()
                payload[key] = val
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

        point_paths = (
            ("start", [True, 5, 2]),
            ("goal", [9, False, 2]),
        )
        for key, val in point_paths:
            with self.subTest(field=key, val=val):
                payload = _valid_scene_dict()
                payload[key] = val
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

        payload_bounds = _valid_scene_dict()
        payload_bounds["bounds"]["min"] = [False, 0, 0]  # type: ignore[index]
        with self.assertRaises(MalformedInputError):
            parse_scene_dict(payload_bounds)

        payload_obs = _valid_scene_dict()
        payload_obs["obstacles"][0]["max"] = [6, 7, True]  # type: ignore[index]
        with self.assertRaises(MalformedInputError):
            parse_scene_dict(payload_obs)

    def test_reject_nan_and_infinity(self) -> None:
        for token in ("NaN", "Infinity", "-Infinity", "1e500"):
            with self.subTest(json_token=token):
                raw_obj = copy.deepcopy(_valid_scene_dict())
                raw_text = json.dumps(raw_obj).replace('"max_altitude": 9', f'"max_altitude": {token}')
                with self.assertRaises(MalformedInputError):
                    parse_scene(raw_text)

                raw_pt_text = json.dumps(raw_obj).replace("[1, 5, 2]", f"[1, {token}, 2]")
                with self.assertRaises(MalformedInputError):
                    parse_scene(raw_pt_text)

        for bad_float in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(python_float=bad_float):
                payload = _valid_scene_dict()
                payload["clearance"] = bad_float
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

                payload_pt = _valid_scene_dict()
                payload_pt["goal"] = [9, 5, bad_float]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload_pt)

    def test_reject_points_without_three_values(self) -> None:
        bad_points = ([], [1], [1, 2], [1, 2, 3, 4])
        for pt in bad_points:
            for field in ("start", "goal"):
                with self.subTest(field=field, pt=pt):
                    payload = _valid_scene_dict()
                    payload[field] = pt
                    with self.assertRaises(MalformedInputError):
                        parse_scene_dict(payload)

            with self.subTest(field="bounds.min", pt=pt):
                payload = _valid_scene_dict()
                payload["bounds"]["min"] = pt  # type: ignore[index]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

            with self.subTest(field="obstacles[0].max", pt=pt):
                payload = _valid_scene_dict()
                payload["obstacles"][0]["max"] = pt  # type: ignore[index]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

    def test_reject_min_greater_than_max(self) -> None:
        for axis in range(3):
            with self.subTest(target="bounds", axis=axis):
                payload = _valid_scene_dict()
                payload["bounds"]["min"][axis] = 11  # type: ignore[index]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

            with self.subTest(target="obstacle", axis=axis):
                payload = _valid_scene_dict()
                payload["obstacles"][0]["min"][axis] = 8  # type: ignore[index]
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

    def test_reject_non_positive_max_distance(self) -> None:
        for bad_dist in (0, 0.0, -0.001, -30):
            with self.subTest(max_distance=bad_dist):
                payload = _valid_scene_dict()
                payload["max_distance"] = bad_dist
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

    def test_reject_negative_clearance(self) -> None:
        for bad_clr in (-1e-9, -0.5, -10):
            with self.subTest(clearance=bad_clr):
                payload = _valid_scene_dict()
                payload["clearance"] = bad_clr
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)

    def test_reject_duplicate_obstacle_ids(self) -> None:
        payload = _valid_scene_dict()
        payload["obstacles"] = [
            {"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]},
            {"id": "O1", "min": [1, 1, 0], "max": [2, 2, 2]},
        ]
        with self.assertRaises(MalformedInputError):
            parse_scene_dict(payload)

    def test_reject_unknown_preference(self) -> None:
        for bad_pref in ("fastest", "SHORTEST", "", "safe", "distance"):
            with self.subTest(preference=bad_pref):
                payload = _valid_scene_dict()
                payload["preference"] = bad_pref
                with self.assertRaises(MalformedInputError):
                    parse_scene_dict(payload)


if __name__ == "__main__":
    unittest.main()
