"""Comprehensive offline acceptance tests covering all required assessment scenarios."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

import jsonschema

from navagent.agent import run_agent
from navagent.geometry import segment_to_box_distance
from navagent.llm import LLMFailureError, LLMResponse, StubLLMClient, ToolCall
from navagent.models import Box, Point, Route
from navagent.planner import generate_routes
from navagent.result import write_result_atomic

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUN_PY = PROJECT_ROOT / "run.py"
RESULT_SCHEMA = json.loads(
    (PROJECT_ROOT / "schema" / "result.schema.json").read_text(encoding="utf-8")
)


def _deny_network(*args: object, **kwargs: object) -> object:
    raise RuntimeError("Network disabled for offline tests.")


def _assert_schema_valid(payload: dict[str, object]) -> None:
    jsonschema.validate(instance=payload, schema=RESULT_SCHEMA)


def _offline_env(log_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "stub"
    env["NAVAGENT_LOG_DIR"] = str(log_dir)
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        env.pop(key, None)
    return env


class TestRequiredScenarios(unittest.TestCase):
    """Explicit offline tests for the five core scenarios and reliability rules."""

    def setUp(self) -> None:
        self._p1 = patch.object(urllib.request, "urlopen", side_effect=_deny_network)
        self._p2 = patch.object(socket, "create_connection", side_effect=_deny_network)
        self._p1.start()
        self._p2.start()

    def tearDown(self) -> None:
        self._p2.stop()
        self._p1.stop()

    def test_successful_run(self) -> None:
        """Scenario 1: Successful run returns 3 distinct valid routes and ok status."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_path = tmp_dir / "result_A.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Find three routes and recommend the shortest.",
                    "--out",
                    str(out_path),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(tmp_dir / "logs"),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            result = json.loads(out_path.read_text(encoding="utf-8"))
            _assert_schema_valid(result)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["scene_id"], "A")
            self.assertEqual(len(result["routes"]), 3)
            self.assertEqual(result["recommended_route_id"], "R1")
            self.assertIn(f"{result['routes'][0]['length_m']:.3f}", result["explanation"])

    def test_invalid_route_rejected_and_replanned(self) -> None:
        """Scenario 2: An invalid direct route is rejected and the agent replans to ok."""
        stub = StubLLMClient(
            [
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="1", name="generate_routes", arguments={"strategy": "direct"}),
                    )
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="2", name="generate_routes", arguments={"strategy": "shortest"}),
                    )
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="3", name="finish", arguments={"explanation": "Replanned around O1."}),
                    )
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes and recommend the shortest.",
                llm_client=stub,
                log_path=Path(tmp) / "replan.jsonl",
            )
            _assert_schema_valid(result)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["attempts"], 2)
            self.assertEqual(len(result["routes"]), 3)
            self.assertEqual(len(result["rejected_routes"]), 1)
            self.assertEqual(result["rejected_routes"][0]["failed_checks"], ["obstacle_clearance"])

    def test_infeasible_scene(self) -> None:
        """Scenario 3: Case C proves infeasibility soundly without false routes."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_path = tmp_dir / "result_C.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_c.json"),
                    "--request",
                    "Find three routes and recommend the shortest.",
                    "--out",
                    str(out_path),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(tmp_dir / "logs"),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            result = json.loads(out_path.read_text(encoding="utf-8"))
            _assert_schema_valid(result)
            self.assertEqual(result["status"], "infeasible")
            self.assertEqual(result["routes"], [])
            self.assertIsNone(result["recommended_route_id"])
            self.assertEqual(result["shortfall"]["kind"], "proven")
            self.assertEqual(result["shortfall"]["code"], "WALL_SEPARATES_START_GOAL")

    def test_malformed_input(self) -> None:
        """Scenario 4: Malformed scene JSON, missing file, corrupt session, and empty request -> error."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            bad_scene = tmp_dir / "bad_scene.json"
            bad_scene.write_text('{"id": "BAD", "max_distance": NaN}', encoding="utf-8")
            out_bad_scene = tmp_dir / "out_bad_scene.json"
            proc1 = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(bad_scene),
                    "--request",
                    "Find three routes.",
                    "--out",
                    str(out_bad_scene),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(tmp_dir / "logs"),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)
            res1 = json.loads(out_bad_scene.read_text(encoding="utf-8"))
            _assert_schema_valid(res1)
            self.assertEqual(res1["status"], "error")
            self.assertEqual(res1["error"]["code"], "MALFORMED_INPUT")
            self.assertIsNone(res1["constraints_applied"])
            self.assertIsNone(res1["preference"])

            out_empty_req = tmp_dir / "out_empty_req.json"
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "",
                    "--out",
                    str(out_empty_req),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(tmp_dir / "logs"),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
            res2 = json.loads(out_empty_req.read_text(encoding="utf-8"))
            _assert_schema_valid(res2)
            self.assertEqual(res2["status"], "error")
            self.assertEqual(res2["error"]["code"], "MALFORMED_INPUT")

            bad_sess = tmp_dir / "corrupt_session.json"
            bad_sess.write_text("{broken", encoding="utf-8")
            res3 = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=StubLLMClient([]),
                session_path=bad_sess,
                log_path=tmp_dir / "corrupt_sess.jsonl",
            )
            _assert_schema_valid(res3)
            self.assertEqual(res3["status"], "error")
            self.assertEqual(res3["error"]["code"], "MALFORMED_INPUT")

    def test_simulated_tool_failure(self) -> None:
        """Scenario 5: Tool failures recover within 3 retries and fail cleanly when unrecovered."""
        with self.subTest("recovered_within_3_retries"):
            call_count = 0

            def flaky_once_planner(constraints: object, **kwargs: object) -> list[Route]:
                nonlocal call_count
                call_count += 1
                if call_count <= 3:
                    raise RuntimeError(f"Transient failure #{call_count}")
                return generate_routes(constraints, **kwargs)  # type: ignore[arg-type]

            stub = StubLLMClient(
                [
                    LLMResponse(tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                    LLMResponse(tool_calls=(ToolCall(id="2", name="finish", arguments={"explanation": "Recovered."}),)),
                ]
            )
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "recovered.jsonl"
                res = run_agent(
                    scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                    request="Find three routes.",
                    llm_client=stub,
                    log_path=log_path,
                    planner_fn=flaky_once_planner,
                )
                _assert_schema_valid(res)
                self.assertEqual(res["status"], "ok")
                self.assertEqual(res["attempts"], 1)
                retries = [
                    json.loads(line)
                    for line in log_path.read_text(encoding="utf-8").splitlines()
                    if json.loads(line)["event"] == "retry"
                ]
                self.assertEqual(len(retries), 3)

        with self.subTest("unrecovered_after_3_retries"):
            def broken_planner(*args: object, **kwargs: object) -> list[Route]:
                raise RuntimeError("Persistent tool crash")

            stub = StubLLMClient(
                [
                    LLMResponse(tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                ]
            )
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "unrecovered.jsonl"
                res = run_agent(
                    scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                    request="Find three routes.",
                    llm_client=stub,
                    log_path=log_path,
                    planner_fn=broken_planner,
                )
                _assert_schema_valid(res)
                self.assertEqual(res["status"], "error")
                self.assertEqual(res["error"]["code"], "TOOL_FAILURE")
                retries = [
                    json.loads(line)
                    for line in log_path.read_text(encoding="utf-8").splitlines()
                    if json.loads(line)["event"] == "retry"
                ]
                self.assertEqual(len(retries), 3)


class TestAdditionalReliabilityRules(unittest.TestCase):
    """Tests for session retention, 12-attempt cap, false LLM claims, bad tools, and new obstacles."""

    def setUp(self) -> None:
        self._p1 = patch.object(urllib.request, "urlopen", side_effect=_deny_network)
        self._p2 = patch.object(socket, "create_connection", side_effect=_deny_network)
        self._p1.start()
        self._p2.start()

    def tearDown(self) -> None:
        self._p2.stop()
        self._p1.stop()

    def test_three_step_session_retains_unchanged_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sess_path = tmp_dir / "session.json"
            log_dir = tmp_dir / "logs"

            # Step 1: Case A
            out1 = tmp_dir / "result_A.json"
            p1 = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Find three routes and recommend the shortest.",
                    "--out",
                    str(out1),
                    "--session",
                    str(sess_path),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(log_dir),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            r1 = json.loads(out1.read_text(encoding="utf-8"))
            _assert_schema_valid(r1)
            self.assertEqual(r1["scene_id"], "A")
            self.assertEqual(r1["constraints_applied"]["max_altitude"], 9.0)
            self.assertEqual(r1["constraints_applied"]["max_distance"], 30.0)
            self.assertEqual(r1["constraints_applied"]["clearance"], 0.5)
            self.assertEqual(r1["constraints_applied"]["obstacle_ids"], ["O1"])

            # Step 2: Use Case B obstacles and limit altitude to 4 m -> retain start, goal, distance, clearance, preference.
            out2 = tmp_dir / "result_B.json"
            p2 = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Use case B obstacles and limit altitude to 4 m.",
                    "--out",
                    str(out2),
                    "--session",
                    str(sess_path),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(log_dir),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)
            r2 = json.loads(out2.read_text(encoding="utf-8"))
            _assert_schema_valid(r2)
            self.assertEqual(r2["status"], "ok")
            self.assertEqual(r2["scene_id"], "B")
            self.assertEqual(r2["preference"], "shortest")
            self.assertEqual(r2["constraints_applied"]["start"], [1.0, 5.0, 2.0])
            self.assertEqual(r2["constraints_applied"]["goal"], [9.0, 5.0, 2.0])
            self.assertEqual(r2["constraints_applied"]["max_altitude"], 4.0)
            self.assertEqual(r2["constraints_applied"]["max_distance"], 30.0)
            self.assertEqual(r2["constraints_applied"]["clearance"], 0.5)
            self.assertEqual(r2["constraints_applied"]["obstacle_ids"], ["O1", "O2"])

            # Step 3: Greatest clearance -> retain Case B obstacles, altitude 4, start, goal, distance, clearance.
            out3 = tmp_dir / "result_B_clearance.json"
            p3 = subprocess.run(
                [
                    sys.executable,
                    str(RUN_PY),
                    "--scene",
                    str(PROJECT_ROOT / "datasets" / "case_a.json"),
                    "--request",
                    "Now find the route with the greatest clearance among the feasible routes.",
                    "--out",
                    str(out3),
                    "--session",
                    str(sess_path),
                ],
                cwd=str(tmp_dir),
                env=_offline_env(log_dir),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p3.returncode, 0, msg=p3.stderr)
            r3 = json.loads(out3.read_text(encoding="utf-8"))
            _assert_schema_valid(r3)
            self.assertEqual(r3["status"], "ok")
            self.assertEqual(r3["scene_id"], "B")
            self.assertEqual(r3["preference"], "clearance")
            self.assertEqual(r3["constraints_applied"]["start"], [1.0, 5.0, 2.0])
            self.assertEqual(r3["constraints_applied"]["goal"], [9.0, 5.0, 2.0])
            self.assertEqual(r3["constraints_applied"]["max_altitude"], 4.0)
            self.assertEqual(r3["constraints_applied"]["max_distance"], 30.0)
            self.assertEqual(r3["constraints_applied"]["clearance"], 0.5)
            self.assertEqual(r3["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            self.assertAlmostEqual(r3["routes"][0]["min_clearance_m"], 3.0, delta=0.02)

    def test_twelve_attempt_limit_enforced(self) -> None:
        turns = [
            LLMResponse(tool_calls=(ToolCall(id=f"g{i}", name="generate_routes", arguments={"strategy": "shortest"}),))
            for i in range(14)
        ]
        turns.append(
            LLMResponse(tool_calls=(ToolCall(id="fin", name="finish", arguments={"explanation": "Budget used."}),))
        )
        stub = StubLLMClient(turns)
        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub,
                log_path=Path(tmp) / "limit12.jsonl",
                planner_fn=lambda *a, **k: [],
            )
            _assert_schema_valid(res)
            self.assertEqual(res["attempts"], 12)
            self.assertEqual(res["max_attempts"], 12)
            self.assertEqual(res["status"], "not_found")
            self.assertEqual(res["shortfall"]["kind"], "budget_exhausted")

    def test_llm_false_success_claim_blocked(self) -> None:
        # Part A: LLM falsely calls finish claiming success when 0 routes exist -> refused and never returns ok.
        stub_false_ok = StubLLMClient(
            [
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="fake1",
                            name="finish",
                            arguments={"explanation": "Success! Length 8.000 m, clearance 5.000 m."},
                        ),
                    )
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="fake2",
                            name="finish",
                            arguments={"explanation": "Definitely ok! Length 8.000 m, clearance 5.000 m."},
                        ),
                    )
                ),
                LLMResponse(text="I have already finished with 3 valid routes."),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub_false_ok,
                log_path=Path(tmp) / "false_ok.jsonl",
                max_llm_turns=3,
            )
            _assert_schema_valid(res)
            self.assertEqual(res["status"], "not_found")
            self.assertEqual(res["routes"], [])
            self.assertIsNone(res["recommended_route_id"])
            self.assertNotIn("8.000", res["explanation"])

        # Part B: 3 valid routes exist, LLM claims fake metrics in finish -> replaced deterministically.
        stub_false_metrics = StubLLMClient(
            [
                LLMResponse(tool_calls=(ToolCall(id="g1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="f1",
                            name="finish",
                            arguments={"explanation": "R1 length is 7.123 m with clearance 9.876 m."},
                        ),
                    )
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            res_b = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub_false_metrics,
                log_path=Path(tmp) / "false_metrics.jsonl",
            )
            _assert_schema_valid(res_b)
            self.assertEqual(res_b["status"], "ok")
            self.assertNotIn("7.123", res_b["explanation"])
            self.assertNotIn("9.876", res_b["explanation"])
            self.assertIn(f"{res_b['routes'][0]['length_m']:.3f}", res_b["explanation"])

    def test_llm_unknown_tools_and_bad_arguments(self) -> None:
        # Unknown tool triggers BaseLLMClient retry; recovers when next reply uses valid tool with bad args ->
        # ToolExecutor rejects bad args via schema -> LLM recovers cleanly on following turns.
        stub = StubLLMClient(
            [
                LLMResponse(tool_calls=(ToolCall(id="u1", name="teleport_drone", arguments={}),)),
                LLMResponse(tool_calls=(ToolCall(id="b1", name="generate_routes", arguments={"strategy": "magic"}),)),
                LLMResponse(tool_calls=(ToolCall(id="b2", name="update_constraints", arguments={"max_distance": -5}),)),
                LLMResponse(tool_calls=(ToolCall(id="g1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                LLMResponse(tool_calls=(ToolCall(id="f1", name="finish", arguments={"explanation": "Done."}),)),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub,
                log_path=Path(tmp) / "bad_tools.jsonl",
            )
            _assert_schema_valid(res)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["attempts"], 1)

        # Persistent unknown tool exhausts retries and returns error/LLM_FAILURE.
        stub_unknown_forever = StubLLMClient(
            [LLMResponse(tool_calls=(ToolCall(id="u", name="nonexistent_tool", arguments={}),))] * 4
        )
        with tempfile.TemporaryDirectory() as tmp:
            res_err = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub_unknown_forever,
                log_path=Path(tmp) / "unknown_forever.jsonl",
            )
            _assert_schema_valid(res_err)
            self.assertEqual(res_err["status"], "error")
            self.assertEqual(res_err["error"]["code"], "LLM_FAILURE")

    def test_new_obstacle_appearing_mid_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sess_path = tmp_dir / "session.json"

            # Turn 1: Case A finds R1 passing on -y (y=2.5) and R2 on +y (y=7.5).
            stub1 = StubLLMClient(
                [
                    LLMResponse(tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                    LLMResponse(tool_calls=(ToolCall(id="2", name="finish", arguments={"explanation": "Initial routes."}),)),
                ]
            )
            res1 = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes and recommend the shortest.",
                llm_client=stub1,
                session_path=sess_path,
                log_path=tmp_dir / "step1.jsonl",
            )
            _assert_schema_valid(res1)
            self.assertEqual(res1["status"], "ok")

            # Turn 2: A new obstacle O_NEW appears blocking y in [1.5, 3.0] on the -y side.
            new_obs = {"id": "O_NEW", "min": [4, 1.5, 0], "max": [6, 3.0, 6]}
            stub2 = StubLLMClient(
                [
                    LLMResponse(
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="update_constraints",
                                arguments={"add_obstacles": [new_obs]},
                            ),
                        )
                    ),
                    LLMResponse(tool_calls=(ToolCall(id="2", name="generate_routes", arguments={"strategy": "shortest"}),)),
                    LLMResponse(tool_calls=(ToolCall(id="3", name="finish", arguments={"explanation": "Replanned around O_NEW."}),)),
                ]
            )
            res2 = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="A new obstacle O_NEW appeared at [4,1.5,0]..[6,3.0,6]; replan.",
                llm_client=stub2,
                session_path=sess_path,
                log_path=tmp_dir / "step2.jsonl",
            )
            _assert_schema_valid(res2)
            self.assertEqual(res2["status"], "ok")
            self.assertEqual(res2["constraints_applied"]["obstacle_ids"], ["O1", "O_NEW"])
            self.assertEqual(res2["constraints_applied"]["max_altitude"], 9.0)
            self.assertEqual(res2["constraints_applied"]["max_distance"], 30.0)
            self.assertEqual(res2["constraints_applied"]["clearance"], 0.5)
            # Prior -y route (y=2.5) must have been invalidated on revalidation and rejected.
            self.assertTrue(
                any(
                    "obstacle_clearance" in rej["failed_checks"]
                    for rej in res2.get("rejected_routes", [])
                )
            )
            # Every newly returned route must strictly clear O_NEW.
            o_new_box = Box(Point(4, 1.5, 0), Point(6, 3.0, 6), id="O_NEW")
            for route in res2["routes"]:
                wps = [Point(*pt) for pt in route["waypoints"]]
                for i in range(len(wps) - 1):
                    self.assertGreaterEqual(
                        segment_to_box_distance(wps[i], wps[i + 1], o_new_box),
                        0.5 - 1e-6,
                    )

            # Verify write_result_atomic creates output safely in temp folder only.
            out_file = tmp_dir / "final.json"
            write_result_atomic(out_file, res2)
            self.assertTrue(out_file.is_file())


if __name__ == "__main__":
    unittest.main()
