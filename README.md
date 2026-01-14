# SegMIP Honeypot Deployment (Two-Stage)

Two-stage honeypot deployment pipeline for experimentation and paper results. The code is trimmed to the minimal runnable set: the main end-to-end driver, dynrank precompute/evaluation stack, and the SegMIP optimizer (`optimizer/solvers/heuristic/SegMIPSolver.py`).

## High-Level Flow
- **Stage 1 (static)**: initial risk analysis - attraction matrix precompute - optimization - static evaluation.
- **Stage 2 (incremental/dynamic)**: incremental rank update with new nodes - updated attraction matrix - warm-started optimization (only SegMIP retained) - dynamic evaluation.
- Entry points:
  - `main.py`: full two-stage pipeline (optimizer core + SegMIP + dynrank components).
  - `dynrank/dyn_main.py`: legacy/demo runner for dynrank steps and sample evaluations.

## Requirements
- Python 3.8+.
- Python deps: `networkx`, `numpy`, `scipy`, `graphviz` (plus system graphviz `dot` for PDFs), stdlib. No `requirements.txt`; install as needed.
- All paths are **relative**; runnable from any location.

## Configurations
- `dynrank/config/scenarios.json`
  - Scenarios: `S0`, `S01`, `S02`, `S1`, `S2`, `S3`, `S300`, `S500`, `S1000`, `S3000`.
  - Relative inputs under `dynrank/data/`: `input_file`, `graph_file`, `and_topology_file`, `update_nodes_file`.
  - `global.honeypot_escape` (common/expert) and `global.file_templates.tech_risk_data` (`data/TechRisk.json`).
- `optimizer/config/optimization.json`
  - Budget, min host/service counts, change limits, weighting parameters for `HoneypotOptimizationProblem` / `DynamicHoneypotOptimizationProblem` and SegMIP.

## How to Run
### Full two-stage pipeline
```bash
python main.py   # default scenario in main.py (S3)
```
- To switch scenario, edit the `scenario` variable at the bottom of `main.py` (e.g., `S1`, `S2`).
- Outputs: logs under `logs/` (SegMIP debug) and stdout summaries.

### Dynrank demo pipeline
```bash
python dynrank/dyn_main.py
```
- Uses the same `dynrank/config/scenarios.json` and `dynrank/data/` assets.

## Directory Map
- `main.py` - orchestrates Stage 1/Stage 2.
- `dynrank/` - risk analysis, matrix precompute, incremental updates, evaluation helpers.
  - `config/scenarios.json`, `data/`, `step/`, `scripts/`, `models/`, `dyn_main.py`.
- `optimizer/`
  - `core/` - problem definitions (static/dynamic).
  - `solvers/heuristic/SegMIPSolver.py` - SegMIP solver used in both stages.
  - `config/optimization.json` - optimizer settings.

## Notes
- PDF export (if enabled) requires system graphviz on PATH.
- To add scenarios, place data under `dynrank/data/` and register in `dynrank/config/scenarios.json` using relative paths.
