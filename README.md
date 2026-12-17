# Autonomous 3D Navigation AI Agent (`vavetek-nav-agent`)

An LLM-driven, deterministic-geometry 3D navigation agent for a virtual point drone operating in continuous 3D bounded spaces with axis-aligned box obstacles.

An LLM interprets natural-language requests and selects tools (`navagent/agent.py`), while all scene validation, constraint merging, route planning, exact piecewise-quadratic obstacle clearance calculation, segment-level validation, `0.02 m` bidirectional distinctness, ranking, sound infeasibility proofs, attempt budgets (`max_attempts = 12`), and JSON Schema verification execute exclusively in deterministic Python code.

---

## Architecture & Workflow

```mermaid
flowchart TD
    U["User CLI Request (--scene, --request, --out, --session)"] --> S["Strict Scene & Session Loader (scene.py / session.py)"]
    S -->|"Malformed input"| E["Build error JSON (MALFORMED_INPUT) -> schema check -> exit 0"]
    S -->|"Valid scene/session"| L["LLM Tool Loop (agent.py, <= 24 turns)"]
    L -->|"Selects provider via LLM_PROVIDER"| P["Provider Client (openai_compatible / ollama / stub)"]
    P -->|"Tool call JSON"| T["Deterministic Tool Executor (tools.py, <= 3 retries/tool)"]
    T -->|"update_constraints"| C["Update constraints & revalidate prior routes"]
    T -->|"check_feasibility"| F["Sound Feasibility Prover (feasibility.py)"]
    T -->|"generate_routes (<= 12 attempts)"| PL["26-Connected Lattice A* Planner (planner.py)"]
    PL --> V["Exact Piecewise-Quadratic Validator (geometry.py / validator.py)"]
    V --> R["Distinctness (0.02 m) & Ranking Engine (distinct.py / ranking.py)"]
    R --> T
    T -->|"finish(explanation)"| RS["Safe 3-Decimal Rounding, Explanation Check & Status Decision"]
    RS --> OUT["Atomic Schema-Validated JSON Write (result.py) & JSONL Log (logger.py)"]
```

### Module Structure

- `run.py` — Thin CLI entrypoint implementing `--scene`, `--request`, `--out`, and optional `--session`. Always exits `0` after atomically writing a schema-validated JSON result file.
- `navagent/models.py` — Typed domain models (`Point`, `Box`, `Constraints`, `Scene`, `Route`, `ValidationResult`, `Shortfall`, `ErrorInfo`, `StatusDecision`) and `MalformedInputError`.
- `navagent/scene.py` — Strict JSON scene loader rejecting missing fields, booleans used as numbers, `NaN`/`Infinity`, invalid bounds/obstacles, duplicate IDs, and unknown preferences.
- `navagent/geometry.py` — Exact Euclidean point/segment-to-AABB distance via piecewise-quadratic face splitting, plus open-interior collision detection and route metrics.
- `navagent/validator.py` — Segment-level validator (`obstacle_clearance`, `bounds`, `altitude`, `distance`, `start`/`goal` match, `2..30` waypoints) at `1e-6 m` tolerance.
- `navagent/planner.py` — Lazy deterministic 26-connected non-uniform 3D lattice A* planner supporting `direct`, `shortest`, `avoid_routes`, `side_detour`, `clearance`, and `finer_lattice` strategies.
- `navagent/distinct.py` — Bidirectional `0.02 m` distinctness evaluation (`>= 1.5 m` symmetric separation) and `O(segments)` polyline proximity helpers.
- `navagent/ranking.py` — Deterministic ranking (`shortest` / `clearance`) with `0.001 m` tie clustering and optimal up-to-3 distinct subset selection.
- `navagent/feasibility.py` — Sound deterministic proofs separating proven `infeasible`/`partial` outcomes from `budget_exhausted` (`not_found`/`partial`).
- `navagent/config.py` & `navagent/llm/` — Environment-only configuration (`load_dotenv` without overriding existing environment variables) and native tool-calling clients for `openai_compatible`, `ollama`, and `stub`.
- `navagent/tools.py`, `navagent/session.py`, `navagent/agent.py`, `navagent/result.py`, `navagent/logger.py` — Schema-validated tool execution, `max_attempts = 12`, `<= 3` retry caps, session persistence/revalidation, explanation number verification, `.jsonl` logging, and atomic `result.schema.json` output.
- `scripts/audit.py` — Independent result auditor (zero imports from `navagent`) performing `0.002 m` dense sampling, `0.02 m` distinctness checks, ranking order verification, status rules, and JSON Schema checks.

---

## How Planning, Validation, Distinctness, Ranking & Infeasibility Proofs Work

1. **Planning (`navagent/planner.py`)**: Builds a non-uniform 3D lattice along each axis seeded with operating `bounds`, `max_altitude`, `start`, `goal`, obstacle faces `± clearance`, and corridor midpoints (capped cleanly on dense multi-obstacle scenes), then runs lazy 26-connected A* with exact segment checks and Euclidean triangle-inequality pruning (`g_len + h <= max_distance + 1e-6`). Supports strategies `direct`, `shortest`, `avoid_routes` (`O(segments)` soft avoidance penalty), `side_detour` (cardinal offsets), `clearance` (binary search between `clearance` and `min(d_start, d_goal)`), and `finer_lattice`. Paths are post-processed via same-side shortcutting, binary-search waypoint pull-in, and `<= 30` waypoint reduction.
2. **Validation (`navagent/geometry.py`, `navagent/validator.py`)**: Checks polyline structure (`2..30` waypoints, endpoints within `1e-6 m` of `start`/`goal`), convex `bounds` and `z <= max_altitude + 1e-6 m` at segment endpoints, total Euclidean length `<= max_distance + 1e-6 m`, exact continuous segment-to-box Euclidean distance (`segment_to_box_distance`, splitting parameter `t` at every box-face crossing and minimizing each convex quadratic analytically with zero sampling), and strict open-interior obstacle collision rejection (`segment_enters_box_interior`).
3. **Distinctness (`navagent/distinct.py`)**: Samples each route along its segments every `0.02 m` and requires bidirectional separation of at least `1.5 m`: both `max_{p in A} min_{q in B} ||p - q|| >= 1.5 m` and `max_{q in B} min_{p in A} ||q - p|| >= 1.5 m` (accelerated via shifted tiled NumPy BLAS and exact coarse-to-fine witness checks).
4. **Ranking (`navagent/ranking.py`)**: Clusters validated routes within `0.001 m` on the primary metric (`length_m` ascending for `shortest`; `min_clearance_m` descending for `clearance`), breaks ties deterministically by secondary metric (higher clearance or shorter length), fewer waypoints, and lexicographic waypoint order, keeps Rank 1 first, and backtracks to select up to 3 mutually distinct routes without greedy blocking.
5. **Infeasibility Proofs (`navagent/feasibility.py`)**: Never infers `infeasible` from a failed planner run. Reports `infeasible` (`shortfall.kind = "proven"`) only via four sound deterministic proofs: `START_OR_GOAL_INVALID` (endpoint outside bounds, altitude, clearance, or strictly inside an obstacle), `DISTANCE_LIMIT` (`||goal - start|| > max_distance + 1e-6`), `WALL_SEPARATES_START_GOAL` (single obstacle separating `start` and `goal` whose four allowed cross-section rectangle corners all fail clearance by convexity, or conservative 8-corner convex cell decomposition with 26-connected reachability failure). Also proves `partial` completeness (`FEWER_DISTINCT_ROUTES_EXIST`) when `start == goal` or every reachable cell is strictly covered within `< 1.5 m` of a kept route; otherwise exhausts up to 12 attempts honestly as `not_found` / `partial` (`budget_exhausted`).

---

## Setup

**Prerequisites:** Python 3.10 or newer.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS & Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

---

## Configuration (`.env`)

Edit your local `.env` using placeholders below (never commit `.env` or put real credentials in `.env.example` or source files). Already-set shell environment variables take precedence over `.env`.

**Option 1 — OpenAI-compatible HTTP endpoint (`LLM_PROVIDER=openai_compatible`):**

```ini
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=your_api_key_here
```

*(Note: `/chat/completions` is appended directly to `LLM_BASE_URL` after stripping trailing slashes, without injecting `/v1`.)*

**Option 2 — Local Ollama server (`LLM_PROVIDER=ollama`):**

```ini
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b
```

**Option 3 — Offline scripted/policy stub (`LLM_PROVIDER=stub`) & custom log folder (`NAVAGENT_LOG_DIR`):**

```ini
LLM_PROVIDER=stub
NAVAGENT_LOG_DIR=logs
```

---

## Running the Agent

Run all four required scenarios (using one `--session` across the first three):

```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session session.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session session.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session session.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

### Independent Auditor (`scripts/audit.py`)

Independently re-validates JSON Schema compliance, status rules, ranking order, `0.02 m` distinctness, and `0.002 m` dense segment geometry without importing `navagent`:

```bash
python scripts/audit.py --result results/result_A.json --scene datasets/case_a.json
python scripts/audit.py --result results/result_B.json --scene datasets/case_a.json --obstacle-scene datasets/case_b.json
python scripts/audit.py --result results/result_B_clearance.json --scene datasets/case_a.json --obstacle-scene datasets/case_b.json
python scripts/audit.py --result results/result_C.json --scene datasets/case_c.json
```

*(When auditing session outputs whose `scene_id` matches a sibling `case_*.json` file, `--scene datasets/case_a.json` also auto-resolves `case_b.json`, or pass `--session` / `--obstacle-scene` explicitly.)*

---

## Testing

Single official offline test command (`LLM_PROVIDER=stub`, network blocked, uses temporary directories so `results/` and `logs/` are never modified):

```bash
python -m pytest
```

The test suite also passes under `python -m unittest discover -s tests`.

---

## Explicit Assumptions & Conventions

1. **Session `scene_id` Rule**: When a session request loads another case's obstacles (e.g., `"Use case B obstacles and limit altitude to 4 m."` run against `--scene datasets/case_a.json`), `update_constraints` resolves `case_<name>.json` in the folder of `--scene`, replaces **only** the obstacle set, preserves all unchanged constraints (`start`, `goal`, `max_distance`, `clearance`, `bounds`, `preference`), and updates `scene_id` in the session and output JSON to that referenced case's `id` (`"B"`).
2. **Zero-Obstacle Clearance Metric**: When `obstacles` is empty (`[]`), the scene is valid and `min_clearance_m` reports the finite non-negative 3D Euclidean diagonal of `bounds` (`||bounds.max - bounds.min||_2`), ensuring schema compliance and deterministic length/waypoint tie-breaking under `"clearance"` preference.
3. **Zero Clearance (`clearance = 0`) vs. Obstacle Interiors**: Touching an obstacle face, edge, or corner cleanly yields Euclidean distance `0.0 >= 0.0 - 1e-6` and is valid, while any route segment or endpoint penetrating the strict open interior of a positive-volume obstacle beyond `1e-6 m` on all three axes is rejected (`obstacle_clearance` / `START_OR_GOAL_INVALID`).
4. **Safe 3-Decimal Rounding**: Computed metrics (`length_m`, `min_clearance_m`) and interior waypoints are rounded to 3 decimal places only when the rounded route still passes exact validation within `1e-6 m`; otherwise full floating-point precision is retained for that route (`start` and `goal` always retain exact input coordinates).
5. **Deterministic Authority**: No LLM-supplied coordinates, route IDs, ranks, statuses, or metrics may enter output JSON; explanations submitted via `finish` are numerically checked against computed state and replaced by a deterministic template if ungrounded.

---

## Known Limitations

- **Ollama Provider Live Testing**: The `ollama` client (`navagent/llm/ollama_client.py`) was tested only with mocked HTTP/response objects in automated unit tests, **not** against a real running Ollama server or local model.
- **Discrete Lattice vs. Continuous Polyhedral Completeness**: Planning searches a lazy 26-connected non-uniform 3D lattice augmented with critical faces/clearances/midpoints rather than an exact arbitrary-polyhedron visibility graph; rare scenes requiring coupled off-axis corridors absent from the lattice within 12 attempts / `5.0 s` per strategy conservatively report `not_found` or `partial` (`budget_exhausted`) rather than claiming `infeasible`.
- **Conservative Infeasibility Prover Scope**: Deterministic proofs establish sound sufficient conditions; sub-grid bottlenecks finer than the bounded cell partition (`40` breakpoints/axis) exhaust attempts honestly as `budget_exhausted` instead of false-proving `infeasible`.
- **External API Dependency**: `openai_compatible` live execution depends on upstream model tool-calling behavior and rate limits; transient HTTP 429/5xx errors, empty replies, or malformed tool arguments are retried up to `3` times before reporting `error` (`LLM_FAILURE`).
- **Attempt Count Variability**: LLM-driven attempt counts can differ between runs; routes and statuses are deterministic.
