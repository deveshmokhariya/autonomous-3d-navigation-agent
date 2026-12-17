"""Unit tests for navagent.logger and navagent.session."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from navagent.logger import EventLogger
from navagent.models import MalformedInputError, Point, Route
from navagent.scene import load_scene
from navagent.session import (
    SessionState,
    load_case_scene,
    load_session,
    resolve_case_scene_path,
    revalidate_routes,
    save_session,
)
from navagent.validator import evaluate_route

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestLogger(unittest.TestCase):
    """Tests for JSONL event logging and secret scrubbing."""

    def test_writes_one_json_line_per_event_and_redacts_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "run.jsonl"
            logger = EventLogger(log_file)
            logger.log_request(
                scene_id="A",
                request="Find 3 routes",
                session_loaded=False,
                constraints={"clearance": 0.5},
            )
            logger.log_retry(
                source="llm",
                target="openai_compatible",
                retry_number=1,
                reason="Failed with Bearer sk-secret-12345",
            )
            logger.log(
                "custom",
                api_key="AIzaFakeKeyValue12345",
                headers={"Authorization": "Bearer abc"},
            )

            lines = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            records = [json.loads(line) for line in lines]
            self.assertEqual([r["event"] for r in records], ["request", "retry", "custom"])
            raw = log_file.read_text(encoding="utf-8")
            self.assertNotIn("sk-secret-12345", raw)
            self.assertNotIn("AIzaFakeKeyValue12345", raw)
            self.assertEqual(records[2]["api_key"], "[REDACTED]")
            self.assertEqual(records[2]["headers"], "[REDACTED]")


class TestSession(unittest.TestCase):
    """Tests for session persistence, atomic writes, case resolution, and revalidation."""

    def test_resolve_case_references_and_reject_traversal(self) -> None:
        base_scene = PROJECT_ROOT / "datasets" / "case_a.json"
        for ref in ("Case B", "case b", "case_b", "case_b.json", "B"):
            resolved = resolve_case_scene_path(ref, base_scene)
            self.assertEqual(resolved, (PROJECT_ROOT / "datasets" / "case_b.json").resolve())

        scene_b = load_case_scene("Case B", base_scene)
        self.assertEqual(scene_b.id, "B")

        with self.assertRaises(MalformedInputError):
            resolve_case_scene_path("../case_b.json", base_scene)
        with self.assertRaises(MalformedInputError):
            resolve_case_scene_path("Case Z", base_scene)

    def test_save_load_corrupt_and_revalidation(self) -> None:
        scene_a = load_scene(PROJECT_ROOT / "datasets" / "case_a.json")
        scene_b = load_scene(PROJECT_ROOT / "datasets" / "case_b.json")
        constraints_a = scene_a.to_constraints()
        constraints_b = scene_b.to_constraints()

        r_low = evaluate_route(
            Route(
                waypoints=(Point(1, 5, 2), Point(3.5, 7.5, 2), Point(6.5, 7.5, 2), Point(9, 5, 2)),
                id="R1",
            ),
            constraints_a,
        )
        r_high = evaluate_route(
            Route(
                waypoints=(Point(1, 5, 2), Point(3.5, 5, 5.5), Point(6.5, 5, 5.5), Point(9, 5, 2)),
                id="R2",
            ),
            constraints_a,
        )

        with tempfile.TemporaryDirectory() as tmp:
            sess_path = Path(tmp) / "session.json"
            self.assertIsNone(load_session(sess_path))

            save_session(
                sess_path,
                SessionState(
                    scene_id="A",
                    constraints=constraints_a,
                    cached_routes=(r_low, r_high),
                    history=({"request": "Find 3 routes"},),
                ),
            )
            # Atomic write leaves no stray temp files.
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["session.json"])

            loaded = load_session(sess_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.scene_id, "A")
            self.assertEqual(len(loaded.cached_routes), 2)
            # Loaded cached routes are unvalidated until explicitly revalidated.
            self.assertTrue(all(r.validation is None for r in loaded.cached_routes))

            valid, rejected = revalidate_routes(loaded.cached_routes, constraints_b)
            self.assertEqual(len(valid), 1)
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0].validation.failed_checks, ("altitude",))  # type: ignore[union-attr]

            # Corrupt session file raises MalformedInputError.
            sess_path.write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(MalformedInputError):
                load_session(sess_path)

            sess_path.write_text('{"scene_id": "A", "constraints": {"max_distance": NaN}}', encoding="utf-8")
            with self.assertRaises(MalformedInputError):
                load_session(sess_path)


if __name__ == "__main__":
    unittest.main()
