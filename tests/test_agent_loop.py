"""Offline end-to-end tests for tools.py, agent.py, session.py, and logger.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import jsonschema

from navagent.agent import run_agent
from navagent.llm import LLMResponse, StubLLMClient, ToolCall
from navagent.models import Point, Route, ValidationResult
from navagent.planner import generate_routes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULT_SCHEMA = json.loads(
    (PROJECT_ROOT / "schema" / "result.schema.json").read_text(encoding="utf-8")
)


def _assert_schema_valid(result: dict[str, object]) -> None:
    """Validate result dict strictly against schema/result.schema.json."""
    jsonschema.validate(instance=result, schema=RESULT_SCHEMA)


class TestAgentLoopOffline(unittest.TestCase):
    """End-to-end offline tests using StubLLMClient and schema validation."""

    def test_case_a_tool_loop_with_direct_rejection_and_jsonl_logs(self) -> None:
        stub = StubLLMClient(
            [
                LLMResponse(
                    tool_calls=(ToolCall(id="t1", name="get_state", arguments={}),)
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="t2",
                            name="generate_routes",
                            arguments={"strategy": "direct"},
                        ),
                    )
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="t3",
                            name="generate_routes",
                            arguments={"strategy": "shortest"},
                        ),
                    )
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="t4",
                            name="finish",
                            arguments={
                                "explanation": (
                                    "R1 is recommended among 3 distinct valid routes with "
                                    "length 10.071 m and minimum clearance 0.500 m."
                                )
                            },
                        ),
                    )
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "case_a.jsonl"
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes and recommend the shortest.",
                llm_client=stub,
                log_path=log_path,
            )

            _assert_schema_valid(res)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["scene_id"], "A")
            self.assertEqual(res["attempts"], 2)
            self.assertEqual(len(res["routes"]), 3)
            self.assertEqual(res["recommended_route_id"], "R1")
            self.assertEqual(len(res["rejected_routes"]), 1)
            self.assertEqual(
                res["rejected_routes"][0]["failed_checks"],
                ["obstacle_clearance"],
            )
            self.assertIn("10.071", res["explanation"])

            events = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            event_types = {ev["event"] for ev in events}
            for required_event in (
                "request",
                "llm_turn",
                "tool_call",
                "validation_outcome",
                "rejection",
                "decision_summary",
                "final_status",
            ):
                self.assertIn(required_event, event_types)

    def test_three_step_session_flow_case_a_to_b_to_b_clearance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sess_path = Path(tmp) / "session.json"

            # Call 1: Case A
            stub1 = StubLLMClient(
                [
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),
                        )
                    ),
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="2", name="finish", arguments={"explanation": "Done."}),
                        )
                    ),
                ]
            )
            res1 = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes and recommend the shortest.",
                llm_client=stub1,
                session_path=sess_path,
                log_path=Path(tmp) / "run1.jsonl",
            )
            _assert_schema_valid(res1)
            self.assertEqual(res1["status"], "ok")
            self.assertEqual(res1["scene_id"], "A")

            # Call 2: Same session -> Use Case B obstacles and limit altitude to 4 m.
            # Notice: stub tries finish BEFORE replanning (must be refused), then replans.
            stub2 = StubLLMClient(
                [
                    LLMResponse(
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="update_constraints",
                                arguments={"use_case_obstacles": "Case B", "max_altitude": 4},
                            ),
                        )
                    ),
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="2", name="finish", arguments={"explanation": "Early"}),
                        )
                    ),
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="3", name="generate_routes", arguments={"strategy": "shortest"}),
                        )
                    ),
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="4", name="finish", arguments={"explanation": "Done."}),
                        )
                    ),
                ]
            )
            res2 = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Use case B obstacles and limit altitude to 4 m.",
                llm_client=stub2,
                session_path=sess_path,
                log_path=Path(tmp) / "run2.jsonl",
            )
            _assert_schema_valid(res2)
            self.assertEqual(res2["status"], "ok")
            self.assertEqual(res2["scene_id"], "B")
            self.assertEqual(res2["attempts"], 1)  # Reset per request.
            self.assertEqual(res2["preference"], "shortest")
            self.assertEqual(res2["constraints_applied"]["max_altitude"], 4.0)
            self.assertEqual(res2["constraints_applied"]["max_distance"], 30.0)
            self.assertEqual(res2["constraints_applied"]["clearance"], 0.5)
            self.assertEqual(res2["constraints_applied"]["obstacle_ids"], ["O1", "O2"])
            self.assertEqual(len(res2["routes"]), 3)
            # Case A's over-the-top R3 (z=5.5) was invalidated by max_altitude=4 on revalidation.
            self.assertTrue(
                any("altitude" in r["failed_checks"] for r in res2.get("rejected_routes", []))
            )

            # Call 3: Same session -> greatest clearance.
            stub3 = StubLLMClient(
                [
                    LLMResponse(
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="update_constraints",
                                arguments={"preference": "clearance"},
                            ),
                        )
                    ),
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="2", name="generate_routes", arguments={"strategy": "clearance"}),
                        )
                    ),
                    LLMResponse(
                        tool_calls=(
                            ToolCall(id="3", name="finish", arguments={"explanation": "Done."}),
                        )
                    ),
                ]
            )
            res3 = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Now find the route with the greatest clearance among the feasible routes.",
                llm_client=stub3,
                session_path=sess_path,
                log_path=Path(tmp) / "run3.jsonl",
            )
            _assert_schema_valid(res3)
            self.assertEqual(res3["status"], "ok")
            self.assertEqual(res3["scene_id"], "B")
            self.assertEqual(res3["preference"], "clearance")
            self.assertEqual(res3["attempts"], 1)
            self.assertAlmostEqual(res3["routes"][0]["min_clearance_m"], 3.0, delta=0.02)

    def test_case_c_proven_infeasible(self) -> None:
        stub = StubLLMClient(
            [
                LLMResponse(
                    tool_calls=(ToolCall(id="1", name="check_feasibility", arguments={}),)
                ),
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="2",
                            name="finish",
                            arguments={"explanation": "Proven infeasible due to wall."},
                        ),
                    )
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_c.json",
                request="Find three routes and recommend the shortest.",
                llm_client=stub,
                log_path=Path(tmp) / "case_c.jsonl",
            )
            _assert_schema_valid(res)
            self.assertEqual(res["status"], "infeasible")
            self.assertEqual(res["routes"], [])
            self.assertIsNone(res["recommended_route_id"])
            self.assertEqual(res["shortfall"]["kind"], "proven")
            self.assertEqual(res["shortfall"]["code"], "WALL_SEPARATES_START_GOAL")

    def test_finish_refused_until_budget_exhausted_and_never_exceeds_12_attempts(self) -> None:
        # Mock an empty planner on a feasible scene so no proof exists.
        turns: list[LLMResponse] = [
            # Early finish attempt must be refused.
            LLMResponse(tool_calls=(ToolCall(id="f0", name="finish", arguments={"explanation": "stop"}),)),
        ]
        for idx in range(13):
            turns.append(
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id=f"g{idx}",
                            name="generate_routes",
                            arguments={"strategy": "shortest"},
                        ),
                    )
                )
            )
        turns.append(
            LLMResponse(
                tool_calls=(
                    ToolCall(id="f1", name="finish", arguments={"explanation": "Exhausted 12 attempts."}),
                )
            )
        )

        stub = StubLLMClient(turns)
        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub,
                log_path=Path(tmp) / "not_found.jsonl",
                planner_fn=lambda *args, **kwargs: [],
            )
            _assert_schema_valid(res)
            self.assertEqual(res["status"], "not_found")
            self.assertEqual(res["attempts"], 12)
            self.assertEqual(res["shortfall"]["kind"], "budget_exhausted")
            # Confirm early finish refusal was fed back to the LLM in tool role message.
            tool_msgs = [
                msg.content or ""
                for call_msgs, _ in stub.calls
                for msg in call_msgs
                if msg.role == "tool"
            ]
            self.assertTrue(any("Finish refused" in m for m in tool_msgs))

    def test_stub_llm_cannot_inject_routes_metrics_status_or_ranks(self) -> None:
        # 1) Stub tries passing disallowed route/metrics keys to finish/generate_routes (rejected by tool schema),
        # 2) Fake planner returns an invalid straight-through route falsely labeled valid/rank=1/length=1.0,
        # 3) Stub calls finish with hallucinated metrics (7.777 m, 4.444 m) which must be rejected.
        def spoofing_planner(constraints: object, **kwargs: object) -> list[Route]:
            strategy = kwargs.get("strategy")
            if strategy == "direct":
                return [
                    Route(
                        waypoints=(Point(1, 5, 2), Point(9, 5, 2)),
                        id="SPOOF_VALID",
                        rank=1,
                        length_m=1.0,
                        min_clearance_m=99.0,
                        validation=ValidationResult.valid(),
                        strategy="direct",
                    )
                ]
            return generate_routes(constraints, **kwargs)  # type: ignore[arg-type]

        stub = StubLLMClient(
            [
                # Attempt schema injection on generate_routes -> tool rejects unknown field.
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="inj1",
                            name="generate_routes",
                            arguments={"strategy": "shortest", "waypoints": [[1, 5, 2], [9, 5, 2]]},
                        ),
                    )
                ),
                # Direct probe returns spoofed invalid route -> validator catches collision & rejects it!
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="dir", name="generate_routes", arguments={"strategy": "direct"}),
                    )
                ),
                # Real shortest planning finds 3 valid routes.
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="sh", name="generate_routes", arguments={"strategy": "shortest"}),
                    )
                ),
                # Hallucinated metric explanation -> rejected and replaced by deterministic explanation.
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="fin",
                            name="finish",
                            arguments={
                                "explanation": (
                                    "Recommended route has length 7.777 m and clearance 4.444 m."
                                )
                            },
                        ),
                    )
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes and recommend the shortest.",
                llm_client=stub,
                log_path=Path(tmp) / "injection.jsonl",
                planner_fn=spoofing_planner,
            )
            _assert_schema_valid(res)
            self.assertEqual(res["status"], "ok")
            # Spoofed straight-through route MUST be rejected, never accepted in routes!
            self.assertEqual(len(res["rejected_routes"]), 1)
            self.assertEqual(res["rejected_routes"][0]["failed_checks"], ["obstacle_clearance"])
            self.assertNotIn("7.777", res["explanation"])
            self.assertNotIn("4.444", res["explanation"])
            # Deterministic template quotes true computed metrics.
            self.assertIn(f"{res['routes'][0]['length_m']:.3f}", res["explanation"])
            self.assertIn(f"{res['routes'][0]['min_clearance_m']:.3f}", res["explanation"])

    def test_tool_failure_retries_recover_and_exhausted_becomes_error(self) -> None:
        calls = 0

        def flaky_planner(constraints: object, **kwargs: object) -> list[Route]:
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise RuntimeError("Transient planner failure")
            return generate_routes(constraints, **kwargs)  # type: ignore[arg-type]

        stub_recover = StubLLMClient(
            [
                LLMResponse(
                    tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)
                ),
                LLMResponse(
                    tool_calls=(ToolCall(id="2", name="finish", arguments={"explanation": "Recovered."}),)
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_recover = Path(tmp) / "recover.jsonl"
            res_ok = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub_recover,
                log_path=log_recover,
                planner_fn=flaky_planner,
            )
            _assert_schema_valid(res_ok)
            self.assertEqual(res_ok["status"], "ok")
            self.assertEqual(res_ok["attempts"], 1)  # Retries didn't consume planning attempts.
            events = [json.loads(l) for l in log_recover.read_text(encoding="utf-8").splitlines()]
            tool_retries = [e for e in events if e["event"] == "retry" and e["source"] == "tool"]
            self.assertEqual(len(tool_retries), 2)

        def always_broken_planner(*args: object, **kwargs: object) -> list[Route]:
            raise RuntimeError("Hard crash in planner")

        stub_fail = StubLLMClient(
            [
                LLMResponse(
                    tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_fail = Path(tmp) / "fail.jsonl"
            res_err = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub_fail,
                log_path=log_fail,
                planner_fn=always_broken_planner,
            )
            _assert_schema_valid(res_err)
            self.assertEqual(res_err["status"], "error")
            self.assertEqual(res_err["error"]["code"], "TOOL_FAILURE")
            events = [json.loads(l) for l in log_fail.read_text(encoding="utf-8").splitlines()]
            tool_retries = [e for e in events if e["event"] == "retry" and e["source"] == "tool"]
            self.assertEqual(len(tool_retries), 3)

    def test_malformed_input_corrupt_session_and_llm_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Corrupt session -> status error, MALFORMED_INPUT.
            bad_sess = Path(tmp) / "bad_session.json"
            bad_sess.write_text("{not json", encoding="utf-8")
            res_bad_sess = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find routes.",
                llm_client=StubLLMClient([]),
                session_path=bad_sess,
                log_path=Path(tmp) / "bad_sess.jsonl",
            )
            _assert_schema_valid(res_bad_sess)
            self.assertEqual(res_bad_sess["status"], "error")
            self.assertEqual(res_bad_sess["error"]["code"], "MALFORMED_INPUT")
            self.assertIsNone(res_bad_sess["constraints_applied"])

            # 2. Empty request -> MALFORMED_INPUT, does not corrupt valid session.
            good_sess = Path(tmp) / "good_session.json"
            run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=StubLLMClient(
                    [
                        LLMResponse(tool_calls=(ToolCall(id="1", name="generate_routes", arguments={"strategy": "shortest"}),)),
                        LLMResponse(tool_calls=(ToolCall(id="2", name="finish", arguments={"explanation": "Ok"}),)),
                    ]
                ),
                session_path=good_sess,
                log_path=Path(tmp) / "init.jsonl",
            )
            before_bytes = good_sess.read_bytes()
            res_empty_req = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="   ",
                llm_client=StubLLMClient([]),
                session_path=good_sess,
                log_path=Path(tmp) / "empty_req.jsonl",
            )
            _assert_schema_valid(res_empty_req)
            self.assertEqual(res_empty_req["status"], "error")
            self.assertEqual(res_empty_req["error"]["code"], "MALFORMED_INPUT")
            self.assertEqual(good_sess.read_bytes(), before_bytes)

            # 3. Unrecovered LLM failure -> LLM_FAILURE.
            res_llm_err = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=StubLLMClient([TimeoutError("t")] * 4),
                log_path=Path(tmp) / "llm_fail.jsonl",
            )
            _assert_schema_valid(res_llm_err)
            self.assertEqual(res_llm_err["status"], "error")
            self.assertEqual(res_llm_err["error"]["code"], "LLM_FAILURE")

    def test_max_llm_turns_cap_terminates_cleanly(self) -> None:
        # LLM refuses to call tools and sends prose every turn.
        stub = StubLLMClient([LLMResponse(text="I am thinking...")] * 10)
        with tempfile.TemporaryDirectory() as tmp:
            res = run_agent(
                scene_path=PROJECT_ROOT / "datasets" / "case_a.json",
                request="Find three routes.",
                llm_client=stub,
                log_path=Path(tmp) / "turns_cap.jsonl",
                max_llm_turns=3,
            )
            _assert_schema_valid(res)
            self.assertEqual(len(stub.calls), 3)
            self.assertEqual(res["status"], "not_found")
            self.assertEqual(res["attempts"], 0)
            self.assertEqual(res["shortfall"]["kind"], "budget_exhausted")


if __name__ == "__main__":
    unittest.main()
