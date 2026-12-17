"""End-to-end tests for navagent.result and run.py CLI subprocess behavior."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import jsonschema

from navagent.agent import run_agent
from navagent.llm import LLMResponse, StubLLMClient, ToolCall
from navagent.models import Box, Constraints, ErrorInfo, Point, Route, Shortfall, StatusDecision
from navagent.result import (
    build_error_result,
    build_result_payload,
    round_route_safely,
    validate_result_schema,
    write_result_atomic,
)
from navagent.scene import load_scene
from navagent.validator import evaluate_route
import run as cli_run

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_PY = PROJECT_ROOT / "run.py"
SCHEMA = json.loads(
    (PROJECT_ROOT / "schema" / "result.schema.json").read_text(encoding="utf-8")
)


def _subprocess_env(log_dir: Path) -> dict[str, str]:
    """Build an isolated offline environment for subprocess CLI tests."""
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "stub"
    env["NAVAGENT_LOG_DIR"] = str(log_dir)
    # Remove any live endpoint env vars so tests remain strictly offline.
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        env.pop(key, None)
    return env


def _run_cli_subprocess(
    args: list[str],
    *,
    cwd: Path,
    log_dir: Path,
) -> subprocess.CompletedProcess[str]:
    """Execute run.py as a real subprocess from an arbitrary working directory."""
    return subprocess.run(
        [sys.executable, str(RUN_PY), *args],
        cwd=str(cwd),
        env=_subprocess_env(log_dir),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class TestResultModuleAndAllStatuses(unittest.TestCase):
    """Tests for result.py rounding safety, schema validation, and all 5 statuses."""

    def test_safe_rounding_preserves_full_precision_if_rounding_breaks_clearance(self) -> None:
        constraints = Constraints(
            bounds=Box(Point(0, 0, 0), Point(10, 10, 10)),
            start=Point(1, 5, 2),
            goal=Point(9, 5, 2),
            max_altitude=9.0,
            max_distance=30.0,
            clearance=0.5004,
            obstacles=(Box(Point(4, 3, 0), Point(6, 7, 5), id="O1"),),
            preference="shortest",
        )
        # Interior y = 7.5004 is valid (clearance 0.5004 >= 0.5004),
        # but rounding to 3 decimals gives y = 7.500 (clearance 0.500 < 0.5004 - 1e-6 -> invalid).
        tight_route = evaluate_route(
            Route(
                waypoints=(
                    Point(1, 5, 2),
                    Point(3.5, 7.5004, 2),
                    Point(6.5, 7.5004, 2),
                    Point(9, 5, 2),
                ),
                id="R1",
                rank=1,
            ),
            constraints,
        )
        self.assertTrue(tight_route.is_validated_valid)
        kept = round_route_safely(tight_route, constraints)
        self.assertTrue(kept.is_validated_valid)
        self.assertEqual(kept.waypoints[1].y, 7.5004)

        # When clearance is 0.500, y = 7.5004 rounds safely to 7.5 and stays valid.
        relaxed = constraints.with_updates(clearance=0.5)
        tight_relaxed = evaluate_route(
            Route(waypoints=tight_route.waypoints, id="R1", rank=1),
            relaxed,
        )
        rounded = round_route_safely(tight_relaxed, relaxed)
        self.assertTrue(rounded.is_validated_valid)
        self.assertEqual(rounded.waypoints[1].y, 7.5)

    def test_schema_validation_for_all_five_statuses_and_invalid_fallback(self) -> None:
        constraints = load_scene(PROJECT_ROOT / "datasets" / "case_a.json").to_constraints()
        r1 = evaluate_route(
            Route(
                waypoints=(Point(1, 5, 2), Point(3.5, 2.5, 2), Point(6.5, 2.5, 2), Point(9, 5, 2)),
                id="R1",
                rank=1,
            ),
            constraints,
        )
        r2 = evaluate_route(
            Route(
                waypoints=(Point(1, 5, 2), Point(3.5, 7.5, 2), Point(6.5, 7.5, 2), Point(9, 5, 2)),
                id="R2",
                rank=2,
            ),
            constraints,
        )
        r3 = evaluate_route(
            Route(
                waypoints=(Point(1, 5, 2), Point(3.5, 5, 5.5), Point(6.5, 5, 5.5), Point(9, 5, 2)),
                id="R3",
                rank=3,
            ),
            constraints,
        )

        # 1. ok
        p_ok = build_result_payload(
            scene_id="A",
            request="Find three routes",
            constraints=constraints,
            selected_routes=[r1, r2, r3],
            rejected_routes=[],
            decision=StatusDecision(status="ok"),
            attempts=1,
            explanation="R1 is 10.071 m with clearance 0.500 m.",
        )
        validate_result_schema(p_ok)

        # 2. partial (via agent with narrow tunnel -> proven)
        tunnel = Constraints(
            bounds=Box(Point(0, 4.4, 1.4), Point(10, 5.6, 2.6)),
            start=Point(1, 5, 2),
            goal=Point(9, 5, 2),
            max_altitude=3.0,
            max_distance=15.0,
            clearance=0.5,
            obstacles=(),
            preference="shortest",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tunnel_scene = Path(tmp) / "tunnel.json"
            tunnel_scene.write_text(
                json.dumps(
                    {
                        "id": "TUNNEL",
                        "bounds": {"min": [0, 4.4, 1.4], "max": [10, 5.6, 2.6]},
                        "start": [1, 5, 2],
                        "goal": [9, 5, 2],
                        "max_altitude": 3.0,
                        "max_distance": 15.0,
                        "clearance": 0.5,
                        "obstacles": [],
                        "preference": "shortest",
                    }
                ),
                encoding="utf-8",
            )
            stub_partial = StubLLMClient(
                [
                    LLMResponse(tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                    LLMResponse(tool_calls=(ToolCall(id="2", name="check_feasibility", arguments={}),)),
                    LLMResponse(tool_calls=(ToolCall(id="3", name="finish", arguments={"explanation": "Only 1 route exists: 8.000 m, clearance 10.276 m."}),)),
                ]
            )
            res_partial = run_agent(
                scene_path=tunnel_scene,
                request="Find three routes.",
                llm_client=stub_partial,
                log_path=Path(tmp) / "partial.jsonl",
            )
            validate_result_schema(res_partial)
            self.assertEqual(res_partial["status"], "partial")
            self.assertEqual(res_partial["shortfall"]["kind"], "proven")

        # 3. infeasible & 4. not_found direct build_result_payload schema checks
        p_inf = build_result_payload(
            scene_id="C",
            request="Find three routes",
            constraints=load_scene(PROJECT_ROOT / "datasets" / "case_c.json").to_constraints(),
            selected_routes=[],
            rejected_routes=[],
            decision=StatusDecision(
                status="infeasible",
                shortfall=Shortfall(
                    kind="proven",
                    code="WALL_SEPARATES_START_GOAL",
                    reason="Obstacle wall spans cross-section between start and goal.",
                ),
            ),
            attempts=0,
            explanation="Wall separates start and goal.",
        )
        validate_result_schema(p_inf)

        p_nf = build_result_payload(
            scene_id="A",
            request="Find three routes",
            constraints=constraints,
            selected_routes=[],
            rejected_routes=[],
            decision=StatusDecision(
                status="not_found",
                shortfall=Shortfall(
                    kind="budget_exhausted",
                    code="SEARCH_BUDGET_EXHAUSTED",
                    reason="No valid route found after 12 planning attempts.",
                ),
            ),
            attempts=12,
            explanation="No valid route found after 12 attempts.",
        )
        validate_result_schema(p_nf)

        # 5. error -> tested with schema fallback check too
        p_err = build_error_result(
            scene_id="A",
            request="  keep exact spaces  ",
            error=ErrorInfo(code="LLM_FAILURE", message="Timed out"),
        )
        validate_result_schema(p_err)
        self.assertEqual(p_err["request"], "  keep exact spaces  ")
        self.assertIsNone(p_err["constraints_applied"])
        self.assertIsNone(p_err["preference"])
        self.assertEqual(p_err["routes"], [])
        self.assertIsNone(p_err["recommended_route_id"])

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "nested" / "fallback.json"
            # Pass a schema-invalid payload; write_result_atomic must write a valid error JSON.
            written = write_result_atomic(
                out_file,
                {"schema_version": "1.0", "scene_id": "X", "request": "verbatim req", "status": "ok", "routes": []},
            )
            self.assertEqual(written["status"], "error")
            self.assertEqual(written["error"]["code"], "OTHER")
            self.assertEqual(written["request"], "verbatim req")
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            jsonschema.validate(instance=loaded, schema=SCHEMA)

    def test_run_py_catches_unexpected_exception_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sub" / "crash.json"
            with patch("run.load_dotenv", return_value={}), patch(
                "run.run_agent", side_effect=RuntimeError("unexpected boom")
            ):
                code = cli_run.main(
                    [
                        "--scene",
                        str(PROJECT_ROOT / "datasets" / "case_a.json"),
                        "--request",
                        "  exact request string  ",
                        "--out",
                        str(out_path),
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            jsonschema.validate(instance=data, schema=SCHEMA)
            self.assertEqual(data["status"], "error")
            self.assertEqual(data["error"]["code"], "OTHER")
            self.assertEqual(data["request"], "  exact request string  ")


class TestRunPySubprocessE2E(unittest.TestCase):
    """Real subprocess end-to-end tests of run.py with LLM_PROVIDER=stub."""

    def test_subprocess_case_a_case_c_missing_empty_and_three_step_session(self) -> None:
        with tempfile.TemporaryDirectory() as external_cwd:
            cwd_path = Path(external_cwd)
            log_dir = cwd_path / "test_logs"

            # 1. Case A from an external cwd into nested non-existent output folder.
            out_a = cwd_path / "nested_out" / "a" / "result_A.json"
            req_a = "Find three routes and recommend the shortest."
            proc_a = _run_cli_subprocess(
                [
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    req_a,
                    "--out",
                    str(out_a),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(proc_a.returncode, 0, msg=proc_a.stderr)
            res_a = json.loads(out_a.read_text(encoding="utf-8"))
            jsonschema.validate(instance=res_a, schema=SCHEMA)
            self.assertEqual(res_a["status"], "ok")
            self.assertEqual(res_a["scene_id"], "A")
            self.assertEqual(res_a["request"], req_a)
            self.assertEqual(len(res_a["routes"]), 3)
            self.assertEqual(res_a["recommended_route_id"], "R1")
            self.assertEqual(len(res_a["rejected_routes"]), 1)

            # 2. Case C (proven infeasible).
            out_c = cwd_path / "nested_out" / "result_C.json"
            req_c = "Find three routes and recommend the shortest."
            proc_c = _run_cli_subprocess(
                [
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_c.json"),
                    "--request",
                    req_c,
                    "--out",
                    str(out_c),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(proc_c.returncode, 0, msg=proc_c.stderr)
            res_c = json.loads(out_c.read_text(encoding="utf-8"))
            jsonschema.validate(instance=res_c, schema=SCHEMA)
            self.assertEqual(res_c["status"], "infeasible")
            self.assertEqual(res_c["scene_id"], "C")
            self.assertEqual(res_c["shortfall"]["kind"], "proven")
            self.assertEqual(res_c["shortfall"]["code"], "WALL_SEPARATES_START_GOAL")
            self.assertEqual(res_c["routes"], [])
            self.assertIsNone(res_c["recommended_route_id"])

            # 3. Missing scene file -> exit 0, status error, MALFORMED_INPUT.
            out_missing = cwd_path / "err" / "missing.json"
            proc_missing = _run_cli_subprocess(
                [
                    "--scene",
                    str(cwd_path / "does_not_exist.json"),
                    "--request",
                    "Find three routes.",
                    "--out",
                    str(out_missing),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(proc_missing.returncode, 0, msg=proc_missing.stderr)
            res_missing = json.loads(out_missing.read_text(encoding="utf-8"))
            jsonschema.validate(instance=res_missing, schema=SCHEMA)
            self.assertEqual(res_missing["status"], "error")
            self.assertEqual(res_missing["error"]["code"], "MALFORMED_INPUT")
            self.assertIsNone(res_missing["constraints_applied"])
            self.assertIsNone(res_missing["preference"])

            # 4. Empty --request -> exit 0, status error, MALFORMED_INPUT, exact request preserved.
            out_empty = cwd_path / "err" / "empty_req.json"
            raw_empty = "   "
            proc_empty = _run_cli_subprocess(
                [
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    raw_empty,
                    "--out",
                    str(out_empty),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(proc_empty.returncode, 0, msg=proc_empty.stderr)
            res_empty = json.loads(out_empty.read_text(encoding="utf-8"))
            jsonschema.validate(instance=res_empty, schema=SCHEMA)
            self.assertEqual(res_empty["status"], "error")
            self.assertEqual(res_empty["error"]["code"], "MALFORMED_INPUT")
            self.assertEqual(res_empty["request"], raw_empty)

            # 5. Three-step session using --session from external cwd.
            sess_file = cwd_path / "sessions" / "session.json"
            s_out1 = cwd_path / "sess_out" / "r1.json"
            s_out2 = cwd_path / "sess_out" / "r2.json"
            s_out3 = cwd_path / "sess_out" / "r3.json"

            p1 = _run_cli_subprocess(
                [
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Find three routes and recommend the shortest.",
                    "--out",
                    str(s_out1),
                    "--session",
                    str(sess_file),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            d1 = json.loads(s_out1.read_text(encoding="utf-8"))
            jsonschema.validate(instance=d1, schema=SCHEMA)
            self.assertEqual(d1["status"], "ok")
            self.assertEqual(d1["scene_id"], "A")

            p2 = _run_cli_subprocess(
                [
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Use case B obstacles and limit altitude to 4 m.",
                    "--out",
                    str(s_out2),
                    "--session",
                    str(sess_file),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)
            d2 = json.loads(s_out2.read_text(encoding="utf-8"))
            jsonschema.validate(instance=d2, schema=SCHEMA)
            self.assertEqual(d2["status"], "ok")
            self.assertEqual(d2["scene_id"], "B")
            self.assertEqual(d2["constraints_applied"]["max_altitude"], 4.0)
            self.assertEqual(d2["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            self.assertEqual(d2["preference"], "shortest")

            p3 = _run_cli_subprocess(
                [
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Now find the route with the greatest clearance among the feasible routes.",
                    "--out",
                    str(s_out3),
                    "--session",
                    str(sess_file),
                ],
                cwd=cwd_path,
                log_dir=log_dir,
            )
            self.assertEqual(p3.returncode, 0, msg=p3.stderr)
            d3 = json.loads(s_out3.read_text(encoding="utf-8"))
            jsonschema.validate(instance=d3, schema=SCHEMA)
            self.assertEqual(d3["status"], "ok")
            self.assertEqual(d3["scene_id"], "B")
            self.assertEqual(d3["preference"], "clearance")
            self.assertAlmostEqual(d3["routes"][0]["min_clearance_m"], 3.0, delta=0.02)

            print("\n=== FULL RESULT: CASE A (subprocess) ===")
            print(json.dumps(res_a, indent=2))
            print("\n=== FULL RESULT: CASE C (subprocess) ===")
            print(json.dumps(res_c, indent=2))


if __name__ == "__main__":
    unittest.main()
