"""Regression tests covering every failure surfaced by the strict independent audit."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest

from navagent.agent import SYSTEM_PROMPT, run_agent
from navagent.distinct import sample_waypoints
from navagent.feasibility import prove_infeasibility
from navagent.geometry import segment_enters_box_interior
from navagent.logger import EventLogger
from navagent.models import Box, Constraints, Point, Route
from navagent.planner import _remove_collinear_waypoints, generate_routes
from navagent.ranking import select_top_distinct_routes
from navagent.scene import load_scene
from navagent.tools import AgentState, ToolExecutor
from navagent.validator import evaluate_route, validate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = PROJECT_ROOT / "tests" / "scenes"
AUDIT_SCRIPT = PROJECT_ROOT / "scripts" / "audit.py"


def _load_audit_module():
    spec = importlib.util.spec_from_file_location("independent_audit", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class AuditRegressionTests(unittest.TestCase):
    """Offline regressions for Failures 1-8 discovered in Prompt 10 evaluation."""

    def test_ranking_keeps_two_distinct_routes_when_three_unavailable(self) -> None:
        # Regression for ranking pruning bug that dropped valid 2-route partial sets to 1.
        scene = load_scene(SCENES_DIR / "09_tight_max_distance.json")
        constraints = scene.to_constraints()
        candidates = generate_routes(constraints, strategy="shortest")
        evaluated = [evaluate_route(r, constraints) for r in candidates]
        valid = [r for r in evaluated if r.is_validated_valid]
        self.assertEqual(len(valid), 2)

        selected = select_top_distinct_routes(valid, constraints.preference, max_routes=3)
        self.assertEqual(len(selected), 2)
        self.assertEqual([r.id for r in selected], ["R1", "R2"])

    def test_tight_max_distance_and_large_bounds_fast_and_audited(self) -> None:
        audit_mod = _load_audit_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. tight_max_distance: 2 valid distinct routes, fast completion (<< 60s).
            tight_scene = SCENES_DIR / "09_tight_max_distance.json"
            t0 = time.perf_counter()
            res_tight = run_agent(
                scene_path=tight_scene,
                request="Find three distinct valid routes.",
                log_path=tmp_dir / "tight.jsonl",
            )
            elapsed_tight = time.perf_counter() - t0
            self.assertLess(elapsed_tight, 20.0)
            self.assertEqual(res_tight["status"], "partial")
            self.assertEqual(len(res_tight["routes"]), 2)
            out_tight = tmp_dir / "tight_out.json"
            out_tight.write_text(json.dumps(res_tight), encoding="utf-8")
            rep_tight = audit_mod.audit_result(result_path=out_tight, scene_path=tight_scene)
            self.assertTrue(rep_tight.passed, rep_tight.errors)

            # 2. large_bounds: all 3 distinct routes found cleanly in << 60s.
            large_scene = SCENES_DIR / "14_large_bounds.json"
            t1 = time.perf_counter()
            res_large = run_agent(
                scene_path=large_scene,
                request="Find three distinct valid routes.",
                log_path=tmp_dir / "large.jsonl",
            )
            elapsed_large = time.perf_counter() - t1
            self.assertLess(elapsed_large, 20.0)
            self.assertEqual(res_large["status"], "ok")
            self.assertEqual(len(res_large["routes"]), 3)
            out_large = tmp_dir / "large_out.json"
            out_large.write_text(json.dumps(res_large), encoding="utf-8")
            rep_large = audit_mod.audit_result(result_path=out_large, scene_path=large_scene)
            self.assertTrue(rep_large.passed, rep_large.errors)

    def test_random_30_obstacles_fast_and_audited(self) -> None:
        audit_mod = _load_audit_module()
        scene_path = SCENES_DIR / "15_random_30_obstacles.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            t0 = time.perf_counter()
            result = run_agent(
                scene_path=scene_path,
                request="Find three distinct valid routes.",
                log_path=tmp_dir / "rand30.jsonl",
            )
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 20.0)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["routes"]), 3)
            out_path = tmp_dir / "rand30_out.json"
            out_path.write_text(json.dumps(result), encoding="utf-8")
            rep = audit_mod.audit_result(result_path=out_path, scene_path=scene_path)
            self.assertTrue(rep.passed, rep.errors)

    def test_zero_clearance_rejects_solid_interior_allows_face_touching(self) -> None:
        obs = Box(Point(4, 3, 0), Point(6, 7, 5), id="zero_obs")
        constraints = Constraints(
            bounds=Box(Point(0, 0, 0), Point(10, 10, 10)),
            start=Point(1, 5, 2),
            goal=Point(9, 5, 2),
            max_altitude=9.0,
            max_distance=30.0,
            clearance=0.0,
            obstacles=(obs,),
            preference="shortest",
        )

        # Direct line cuts right through the interior of zero_obs: must be invalid.
        through_interior = Route(waypoints=(Point(1, 5, 2), Point(9, 5, 2)))
        res_interior = validate(through_interior, constraints)
        self.assertFalse(res_interior.is_valid)
        self.assertFalse(res_interior.checks["obstacle_clearance"])

        # Sliding on exterior face y=7.0 touches boundary cleanly without interior entry: valid.
        along_face = Route(
            waypoints=(Point(1, 5, 2), Point(4, 7, 2), Point(6, 7, 2), Point(9, 5, 2))
        )
        res_face = validate(along_face, constraints)
        self.assertTrue(res_face.is_valid)

        # Starting strictly inside an obstacle at clearance=0 is proven START_OR_GOAL_INVALID.
        inside_constraints = load_scene(SCENES_DIR / "18_start_inside_clearance_zero.json").to_constraints()
        proof = prove_infeasibility(inside_constraints)
        self.assertIsNotNone(proof)
        assert proof is not None
        self.assertEqual(proof.code, "START_OR_GOAL_INVALID")

        # End-to-end on clearance-0 scene produces 3 valid non-penetrating routes.
        audit_mod = _load_audit_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scene_p = SCENES_DIR / "10_clearance_zero.json"
            result = run_agent(
                scene_path=scene_p,
                request="Find three distinct valid routes.",
                log_path=tmp_dir / "clr0.jsonl",
            )
            self.assertEqual(result["status"], "ok")
            for route_dict in result["routes"]:
                wps = [Point(*w) for w in route_dict["waypoints"]]
                for i in range(len(wps) - 1):
                    self.assertFalse(segment_enters_box_interior(wps[i], wps[i + 1], obs))
            out_path = tmp_dir / "clr0_out.json"
            out_path.write_text(json.dumps(result), encoding="utf-8")
            rep = audit_mod.audit_result(result_path=out_path, scene_path=scene_p)
            self.assertTrue(rep.passed, rep.errors)

    def test_start_equals_goal_loop_preservation_and_proven_partial(self) -> None:
        scene = load_scene(SCENES_DIR / "17_start_equals_goal.json")
        constraints = scene.to_constraints()
        loop = [Point(5, 5, 2), Point(5, 7, 2), Point(5, 5, 2)]
        cleaned = _remove_collinear_waypoints(loop, constraints, constraints.clearance)
        self.assertEqual(len(cleaned), 3)

        audit_mod = _load_audit_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            result = run_agent(
                scene_path=SCENES_DIR / "17_start_equals_goal.json",
                request="Find three distinct valid routes.",
                log_path=tmp_dir / "eq.jsonl",
            )
            self.assertEqual(result["status"], "partial")
            self.assertEqual(len(result["routes"]), 1)
            self.assertEqual(result["shortfall"]["kind"], "proven")
            self.assertEqual(result["shortfall"]["code"], "FEWER_DISTINCT_ROUTES_EXIST")
            out_path = tmp_dir / "eq_out.json"
            out_path.write_text(json.dumps(result), encoding="utf-8")
            rep = audit_mod.audit_result(
                result_path=out_path,
                scene_path=SCENES_DIR / "17_start_equals_goal.json",
            )
            self.assertTrue(rep.passed, rep.errors)

    def test_independent_audit_imports_no_navagent_and_catches_tampering(self) -> None:
        tree = ast.parse(AUDIT_SCRIPT.read_text(encoding="utf-8"), filename=str(AUDIT_SCRIPT))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("navagent"))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertFalse(node.module.startswith("navagent"))

        audit_mod = _load_audit_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scene_p = SCENES_DIR / "01_no_obstacles.json"
            good = json.loads(
                json.dumps(
                    run_agent(
                        scene_path=scene_p,
                        request="Find three distinct valid routes.",
                        log_path=tmp_dir / "good.jsonl",
                    )
                )
            )
            tampered = dict(good)
            tampered["routes"] = list(good["routes"])
            tampered["routes"][0] = dict(good["routes"][0], length_m=1.0)
            bad_path = tmp_dir / "bad.json"
            bad_path.write_text(json.dumps(tampered), encoding="utf-8")
            rep = audit_mod.audit_result(result_path=bad_path, scene_path=scene_p)
            self.assertFalse(rep.passed)

    def test_system_prompt_and_tool_reject_invalid_negative_constraints(self) -> None:
        self.assertIn("Never silently clamp", SYSTEM_PROMPT)
        scene = load_scene(SCENES_DIR / "07_force_over_top.json")
        state = AgentState(
            scene_id=scene.id,
            base_scene_path=SCENES_DIR / "07_force_over_top.json",
            constraints=scene.to_constraints(),
        )
        executor = ToolExecutor(state, EventLogger())
        bad_clr = executor.execute("update_constraints", {"clearance": -2.0})
        self.assertFalse(bad_clr["ok"])
        bad_dist = executor.execute("update_constraints", {"max_distance": 0.0})
        self.assertFalse(bad_dist["ok"])

    def test_no_api_keys_in_repo_and_readme_present(self) -> None:
        readme_path = PROJECT_ROOT / "README.md"
        self.assertTrue(readme_path.is_file())
        readme_text = readme_path.read_text(encoding="utf-8")
        for required_phrase in (
            "python -m pytest",
            "python run.py",
            "```mermaid",
            "Assumptions",
            "Known Limitations",
            "scene_id",
        ):
            self.assertIn(required_phrase, readme_text)

        secret_pattern = re.compile(r"(?:AQ\.[A-Za-z0-9_\-]{20,}|AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{20,})")
        files_to_scan = [
            PROJECT_ROOT / ".env.example",
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "AGENTS.md",
            PROJECT_ROOT / "requirements.txt",
            PROJECT_ROOT / "run.py",
        ]
        for folder in ("navagent", "scripts", "tests", "docs", "results", "logs"):
            for p in (PROJECT_ROOT / folder).rglob("*"):
                if p.is_file() and p.suffix in {".py", ".md", ".json", ".jsonl", ".txt", ".example"}:
                    files_to_scan.append(p)
        for p in files_to_scan:
            text = p.read_text(encoding="utf-8")
            for match in secret_pattern.finditer(text):
                token = match.group(0)
                if p.name == "test_llm_and_config.py" and "TestFake" in token:
                    continue
                self.fail(f"Secret-like token found in {p}: {token[:8]}...")
