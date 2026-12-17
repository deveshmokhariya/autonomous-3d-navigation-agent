# Requirements Checklist (`VAVETEK_Applicant_Assignment.pdf` & `result.schema.json`)

This document is the complete numbered checklist of all requirements extracted from `VAVETEK_Applicant_Assignment.pdf` and `result.schema.json`.

---

## 1. Objective & Scope (PDF Sections 1–2)

- [x] **1.1** (`PASS` — `navagent/models.py:88-204`, `navagent/planner.py:290-450`) Build an AI agent that navigates a virtual point drone from a `start` point `(X, Y, Z)` to a `goal` point `(X, Y, Z)` (in metres) inside a bounded 3D operating space containing axis-aligned box obstacles (`min`/`max` corners).
- [x] **1.2** (`PASS` — `navagent/scene.py:126-175`) Accept scene JSON files containing fields: `id`, `bounds` (`min`, `max`), `start`, `goal`, `max_altitude`, `max_distance`, `clearance`, `obstacles` (list of `{id, min, max}`), and `preference` (`"shortest"` default or `"clearance"`).
- [x] **1.3** (`PASS` — `navagent/validator.py:107-177`) Enforce constraints: bounded 3D operating space, maximum travel distance (`max_distance`), maximum altitude (`max_altitude`), and minimum obstacle clearance (`clearance`).
- [x] **1.4** (`PASS` — `navagent/planner.py:194-1197`, `navagent/feasibility.py:89-720`, `navagent/session.py:38-85`) Generalize to any arbitrary scene in this JSON format; never hard-code public cases (`A`, `B`, `C`), obstacle names, or known coordinates.

---

## 2. Core Functional Requirements (PDF Section 3)

- [x] **2.1** (`PASS` — `navagent/agent.py:57-109, 374-458`, `navagent/tools.py:54-78, 315-399`) Interpret natural-language user requests into a structured goal and constraints (including `preference` and constraint changes such as a new altitude cap, distance limit, clearance, or obstacle set).
- [x] **2.2** (`PASS` — `navagent/agent.py:374-458`, `navagent/llm/openai_client.py:79-145`, `navagent/llm/ollama_client.py:54-120`) Plan the navigation task using an LLM that selects and calls tools; never use a fixed hard-coded pipeline that merely asks an LLM to write an explanation.
- [x] **2.3** (`PASS` — `navagent/planner.py:1071-1197`, `navagent/geometry.py:165-225`, `navagent/validator.py:107-198`, `navagent/ranking.py:55-187`, `navagent/feasibility.py:620-720`, `navagent/tools.py:483-539`) Perform all route generation, length/clearance computation, segment validation, ranking, and status logic in deterministic code—never by the LLM.
- [x] **2.4** (`PASS` — `navagent/ranking.py:156-187`, `navagent/result.py:137-177`) Return up to three (3) distinct valid routes, each annotated with computed `length_m`, `min_clearance_m`, `rank`, and `validation` checks.
- [x] **2.5** (`PASS` — `navagent/geometry.py:63-108, 165-203`, `navagent/validator.py:68-177`) Validate entire continuous path segments (not merely discrete waypoints) against obstacle clearance, bounds, altitude, and maximum distance.
- [x] **2.6** (`PASS` — `navagent/tools.py:498-539`, `navagent/agent.py:389-455`) Reject invalid candidate routes, optionally record them in `rejected_routes`, and retry with another strategy within the attempt limit.
- [x] **2.7** (`PASS` — `navagent/ranking.py:55-187`, `navagent/agent.py:216-255, 525-532`) Rank valid routes deterministically, recommend Rank 1 (`recommended_route_id`), and provide an `explanation` quoting the computed metrics.

---

## 3. Exact Rules Table (PDF Section 4)

| Topic | Exact Rule |
| :--- | :--- |
| **Route** | Straight segments between consecutive waypoints; first waypoint = `start`, last = `goal`; at most 30 waypoints. Units are metres. |
| **Valid route** | Every point of every segment is inside the bounds (inclusive), has `z <= max_altitude` and is at Euclidean distance `>= clearance` from every obstacle box; total length `<= max_distance`. Tolerance `1e-6 m`: touching the clearance exactly is valid. |
| **Metrics** | `length_m` = sum of segment lengths. `min_clearance_m` = smallest distance from any point of the route to any obstacle box. Report 3 decimals; `±0.01 m` is accepted. |
| **Distinct** | Two routes are distinct if some point of one is at least `1.5 m` away from every point of the other (checked in both directions, on points sampled every `0.02 m`). A route that only wiggles around another does not count, so aim clearly above `1.5 m`. |
| **Ranking** | `shortest`: ascending length. `clearance`: descending min clearance. Primary values within `0.001 m` are a tie: then the other metric (more clearance for `shortest`, shorter length for `clearance`), then fewer waypoints, then lexicographic waypoint order. Rank 1 is the recommended route. |
| **Attempt limit** | At most 12 planning attempts per request. One attempt = one call to the route generator plus validation of what it returned (one call may return many candidates). A failed tool call may be retried at most 3 times. The count is reported in the result. |

Checklist items derived from the Exact Rules table:

- [x] **3.1** (`PASS` — `navagent/validator.py:35-66`) **Route structure**: Straight segments between consecutive 3D waypoints; `waypoints[0] == start`, `waypoints[-1] == goal`; `2 <= len(waypoints) <= 30`; units in metres.
- [x] **3.2** (`PASS` — `navagent/geometry.py:35-46`, `navagent/validator.py:126-131`) **Bounds check**: Every point on every segment lies inside `bounds.min .. bounds.max` (inclusive, within `1e-6 m` tolerance).
- [x] **3.3** (`PASS` — `navagent/validator.py:133-140`) **Altitude check**: Every point on every segment satisfies `z <= max_altitude` (within `1e-6 m` tolerance).
- [x] **3.4** (`PASS` — `navagent/geometry.py:63-203`, `navagent/validator.py:68-161`) **Obstacle clearance check**: Every point on every segment is at Euclidean distance `>= clearance - 1e-6 m` from every axis-aligned obstacle box (`min..max`) without entering solid obstacle interiors (`> 1e-6 m`). Touching clearance/faces exactly is valid.
- [x] **3.5** (`PASS` — `navagent/geometry.py:205-212`, `navagent/validator.py:163-169`) **Distance check**: Total polyline length satisfies `length_m <= max_distance + 1e-6 m`.
- [x] **3.6** (`PASS` — `navagent/geometry.py:205-235`, `navagent/validator.py:178-198`, `navagent/result.py:55-106`) **Metrics precision**: Compute `length_m` (sum of Euclidean segment lengths) and `min_clearance_m` (minimum Euclidean distance from any point along any route segment to any obstacle box) and report to 3 decimal places (within `±0.01 m`).
- [x] **3.7** (`PASS` — `navagent/distinct.py:14-235`) **Distinctness check**: Sample each route every `0.02 m` along its segments and verify in both directions that routes differ by at least `1.5 m` (`max_p min_q d(p,q) >= 1.5` and `max_q min_p d(q,p) >= 1.5`).
- [x] **3.8** (`PASS` — `navagent/ranking.py:17-187`) **Deterministic ranking**: Sort valid distinct routes by primary metric (`length_m` ascending for `shortest`; `min_clearance_m` descending for `clearance`) with `0.001 m` tie threshold, breaking ties by secondary metric (higher clearance for `shortest`, shorter length for `clearance`), then fewer waypoints, then lexicographic waypoint order; assign `rank` `1..N` (`<= 3`), with `rank == 1` as `recommended_route_id`.
- [x] **3.9** (`PASS` — `navagent/tools.py:33-34, 296-313, 437-477`, `navagent/llm/base.py:200-260`) **Attempt & tool-retry limits**: Enforce `attempts <= 12` (`max_attempts == 12`) per request, where 1 attempt = 1 route generator call + validation of returned candidate(s). Cap failed tool call retries at `<= 3` times; report exact `attempts` in output JSON.

---

## 4. Output Schema & Status Table (PDF Section 5 & `result.schema.json`)

### Status Table

| `status` | Use it when | `routes` | `shortfall.kind` |
| :--- | :--- | :--- | :--- |
| `ok` | 3 distinct valid routes found | 3 | not used |
| `partial` | 1–2 distinct valid routes; state whether more cannot exist (`proven`) or the search stopped (`budget_exhausted`) | 1–2 | `proven \| budget_exhausted` |
| `infeasible` | No valid route exists and this can be justified, e.g. an obstacle inflated by the clearance spans the whole cross-section of the allowed space between start and goal, or start/goal violate the constraints | 0 | `proven` |
| `not_found` | No valid route after 12 attempts and no proof of infeasibility | 0 | `budget_exhausted` |
| `error` | Malformed input, or a tool/LLM failure not recovered after bounded retries | 0 | error object |

### Honesty Rule & Schema Checklist

- [x] **4.1** (`PASS` — `navagent/feasibility.py:434-445, 580-720`, `navagent/validator.py:107-177`) **Honesty rule**: Never label an unvalidated route as valid; report `infeasible` only when mathematically/logically justified, otherwise report `not_found` (or `partial` with `budget_exhausted`).
- [x] **4.2** (`PASS` — `navagent/result.py:36-44, 180-234`) Validate every emitted result JSON file against `result.schema.json` (Draft 2020-12, `$id: urn:vavetek:nav-agent-result:1.0`).
- [x] **4.3** (`PASS` — `navagent/result.py:109-177`, `run.py:55-75`) Populate all mandatory root fields: `schema_version` (`"1.0"`), `scene_id`, `request` (exact string received), `status`, `preference`, `constraints_applied`, `routes`, `recommended_route_id`, `attempts` (`0..12`), `max_attempts` (`12`), `explanation`.
- [x] **4.4** (`PASS` — `navagent/result.py:109-177`) Populate `constraints_applied` (`start`, `goal`, `max_altitude`, `max_distance > 0`, `clearance >= 0`, `obstacle_ids`) as an object for all non-`error` statuses (`null` only when `status == "error"`).
- [x] **4.5** (`PASS` — `navagent/feasibility.py:620-720`, `navagent/result.py:36-44, 109-177`, `tests/test_result_and_cli.py:110-259`) Enforce status-conditional schema constraints (`allOf`):
  - `ok`: `len(routes) == 3`, `recommended_route_id` is string, `preference` in `["shortest", "clearance"]`.
  - `partial`: `1 <= len(routes) <= 2`, `recommended_route_id` is string, `shortfall` required (`kind` in `["proven", "budget_exhausted"]`, `code`, `reason` min 10 chars).
  - `infeasible`: `routes == []`, `recommended_route_id is None`, `shortfall` required with `kind == "proven"`.
  - `not_found`: `routes == []`, `recommended_route_id is None`, `shortfall` required with `kind == "budget_exhausted"`.
  - `error`: `routes == []`, `recommended_route_id is None`, `error` required (`code` in `["MALFORMED_INPUT", "TOOL_FAILURE", "LLM_FAILURE", "OTHER"]`, non-empty `message`).
- [x] **4.6** (`PASS` — `navagent/models.py:21-28`, `navagent/feasibility.py:94-128, 173-198, 405-431, 600-720`) Use valid `shortfall.code` enum values: `WALL_SEPARATES_START_GOAL`, `START_OR_GOAL_INVALID`, `DISTANCE_LIMIT`, `FEWER_DISTINCT_ROUTES_EXIST`, `SEARCH_BUDGET_EXHAUSTED`, `OTHER`.
- [x] **4.7** (`PASS` — `navagent/tools.py:198-207, 483-501`, `navagent/ranking.py:21-32, 156-187`) Only place routes that passed all 4 validator checks (`obstacle_clearance: true`, `bounds: true`, `altitude: true`, `distance: true`, `status: "valid"`) into `routes`, sorted by `rank` (`1..3`).
- [x] **4.8** (`PASS` — `navagent/tools.py:209-234, 502-516`, `navagent/result.py:171-174`) Optionally populate `rejected_routes` with candidate waypoints and non-empty `failed_checks` (`obstacle_clearance`, `bounds`, `altitude`, `distance`).

---

## 5. Run Interface (PDF Section 6)

Exact command interface:

```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json [--session session.json]
```

Checklist items:

- [x] **5.1** (`PASS` — `run.py:19-79`) Support the exact CLI flags `--scene`, `--request`, `--out`, and optional `--session` via `python run.py ...` in a single non-interactive command (no manual steps).
- [x] **5.2** (`PASS` — `run.py:57-76`) Exit with code `0` whenever a result JSON file was written (including `infeasible`, `not_found`, and `error` results).
- [x] **5.3** (`PASS` — `navagent/session.py:146-265`, `navagent/agent.py:306-340, 570-589`) Implement `--session`: if the session file exists, load and retain constraints from prior requests and apply only the changes requested by the new `--request`; save updated session state upon completion.
- [x] **5.4** (`PASS` — `navagent/session.py:38-85`, `navagent/tools.py:320-326`) Support case-reference resolution in `--session` requests (e.g., `"Use case B obstacles and limit altitude to 4 m."` resolves `"Case B"` to `case_b.json` in the folder of `--scene`).
- [x] **5.5** (`PASS` — `run.py:1-79`, `navagent/*.py`) Implement in Python `3.10+` (or callable seamlessly via `python run.py ...`).

---

## 6. Agent Behaviour, Reliability & Logging (PDF Section 7)

- [x] **6.1** (`PASS` — `navagent/tools.py:174-235`, `navagent/session.py:29-36, 146-243`) Maintain task state across steps: active constraints, attempted routes, validation results, and attempt/retry counts.
- [x] **6.2** (`PASS` — `navagent/tools.py:315-399`, `navagent/session.py:245-265`) Replan automatically when obstacles change or the user modifies constraints, preserving every unchanged constraint.
- [x] **6.3** (`PASS` — `navagent/agent.py:283-328, 459-509`, `navagent/tools.py:296-313`, `navagent/llm/base.py:200-292`) Handle malformed inputs and failed tool/LLM calls gracefully with bounded retries (`<= 3`), falling back to `status: "error"` if unrecovered.
- [x] **6.4** (`PASS` — `navagent/feasibility.py:434-445, 580-720`) Distinguish proven infeasibility (`infeasible` / `partial` + `proven`) from search budget exhaustion (`not_found` / `partial` + `budget_exhausted`).
- [x] **6.5** (`PASS` — `navagent/logger.py:36-219`, `navagent/agent.py:272-280, 542-568`) Log every tool call, validation outcome, retry, and short decision summary in `logs/` (one JSON line per event, `.jsonl`).

---

## 7. Engineering Requirements (PDF Section 8)

- [x] **7.1** (`PASS` — `navagent/agent.py:374-458`, `results/result_A.json`..`results/result_C.json`) Use at least one real LLM with agent-driven tool selection (not a fixed script with LLM-generated explanation text).
- [x] **7.2** (`PASS` — `navagent/config.py:147-199`, `navagent/llm/__init__.py:40-90`, `navagent/llm/openai_client.py:79-145`, `navagent/llm/ollama_client.py:54-120`) Select the LLM provider via a single configuration setting (e.g., `LLM_PROVIDER` in `.env`) with no code changes, supporting both:
  - an OpenAI-compatible HTTP endpoint (base URL, model, and API key from environment variables), and
  - a local Ollama model.
- [x] **7.3** (`PASS` — `tests/test_required_scenarios.py:62-310`, `tests/conftest.py`) Provide an automated test suite executable via **one documented command** (`python -m pytest`) that runs **offline with a stubbed LLM** and covers all five scenarios:
  1. Successful run (`ok` — `test_successful_run`)
  2. Invalid route rejected + retry (`test_invalid_route_rejected_and_replanned`)
  3. Infeasible scene (`infeasible` / `proven` — `test_infeasible_scene`)
  4. Malformed input (`error` / `MALFORMED_INPUT` — `test_malformed_input`)
  5. Simulated tool failure (`test_simulated_tool_failure` — bounded retry recovery and `TOOL_FAILURE`)
- [x] **7.4** (`PASS` — `README.md`) Write `README.md` containing: setup instructions, exact run and test commands, an architecture or workflow diagram (image or Mermaid), explicit assumptions, and known limitations.
- [x] **7.5** (`PASS` — `requirements.txt:1-3`, `.env.example:1-18`, `tests/test_audit_regressions.py:242-270`) Include `requirements.txt` (or equivalent) and `.env.example`, ensuring **zero API keys** appear anywhere in the project directory (cleaned non-placeholder token from `.env.example:16` during audit).
- [x] **7.6** (`PASS (partial note on retry events)` — `logs/20261216T065945Z_case_a_8236.jsonl`, `logs/20261216T070024Z_case_a_32328.jsonl`, `logs/20261216T070403Z_case_a_30152.jsonl`, `logs/20261216T070714Z_case_c_14324.jsonl`) Include sample logs in `logs/` demonstrating tool calls, multi-strategy retries (`case_c` attempts 1–4) & rejection (`X1`), and validation outcomes; transient HTTP/tool exception `"retry"` events did not fire during live runs and are verified in offline tests (`tests/test_required_scenarios.py:233-310`).

---

## 8. Public Cases & Required Runs (PDF Section 9)

Common parameters across Cases A, B, C (metres; bounds inclusive):
- `bounds`: `(0, 0, 0)` to `(10, 10, 10)`
- `start`: `(1, 5, 2)`, `goal`: `(9, 5, 2)`
- `max_distance`: `30`, `clearance`: `0.5`, `preference`: `"shortest"`

| Case | Altitude cap | Obstacles (`min -> max`) | Expected behaviour |
| :--- | :--- | :--- | :--- |
| **A** | `9 m` | `O1 (4,3,0) -> (6,7,5)` | Several distinct feasible routes |
| **B** | `4 m` | `O1 (4,3,0) -> (6,7,5); O2 (4,0,0) -> (6,2,9)` | Replan around the restrictions |
| **C** | `9 m` | `wall (4,0,0) -> (6,10,10)` | No feasible route: report `infeasible` |

Required run outputs in `results/`:

- [x] **8.1** (`PASS` — `results/result_A.json:1-142`, audited via `scripts/audit.py`) Case A (`"Find three routes and recommend the shortest."`) -> `results/result_A.json` (`status: "ok"`, 3 distinct valid routes).
- [x] **8.2** (`PASS` — `results/result_B.json:1-173`, audited via `scripts/audit.py`) Same `--session` from Case A: `"Use case B obstacles and limit altitude to 4 m."` (replan retaining every other constraint) -> `results/result_B.json`.
- [x] **8.3** (`PASS` — `results/result_B_clearance.json:1-173`, audited via `scripts/audit.py`) Continuing the same `--session`: `"Now find the route with the greatest clearance among the feasible routes."` -> `results/result_B_clearance.json`.
- [x] **8.4** (`PASS` — `results/result_C.json:1-35`, audited via `scripts/audit.py`) Case C -> `results/result_C.json` (`status: "infeasible"` with sound `shortfall.reason`, or `not_found` if infeasibility could not be proven).

---

## 9. Deliverables Summary Checklist

- [x] **9.1** (`PASS` — `AGENTS.md:1-42`) `AGENTS.md` (permanent rules at repository root)
- [x] **9.2** (`PASS` — `docs/REQUIREMENTS.md:1-160`) `docs/REQUIREMENTS.md` (this checklist)
- [x] **9.3** (`PASS` — `run.py:1-79`, `navagent/*.py`, `navagent/llm/*.py`) `run.py` + modular Python `3.10+` agent/geometry/planning/validation/provider source code
- [x] **9.4** (`PASS` — `requirements.txt:1-3`, `.env.example:1-18`, `.gitignore:1-30`) `requirements.txt` and `.env.example` (with `.env` excluded / no API keys in repo)
- [x] **9.5** (`PASS` — `README.md`) `README.md` (setup, run, test commands, Mermaid/image diagram, assumptions, limitations)
- [x] **9.6** (`PASS` — `tests/test_*.py`, `python -m pytest`) Automated offline test suite (`tests/`) passing via one documented command
- [x] **9.7** (`PASS` — `logs/*.jsonl`) `logs/` sample run log(s) with tool calls, retries, and validation outcomes
- [x] **9.8** (`PASS` — `results/result_*.json`) `results/result_A.json`, `results/result_B.json`, `results/result_B_clearance.json`, `results/result_C.json` (all validated against `result.schema.json`)
