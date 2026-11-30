# 2D Knapsack: Job Scheduling on a CPU + RAM Server

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

## How to check everything (do this first)

1. `pip install -r requirements.txt`
2. `pytest -q`: 313 unit tests across every module. Expect all to pass, in under a minute.
3. `python verify.py`: 37 independent checks, printed as PASS / FAIL. They use oracles written
   from scratch (an exact DP, a fractional knapsack, plain enumeration) and seeds the unit tests
   never use. They also re-check the numbers in the write-ups: the NP-hardness reductions,
   the pseudo-polynomial arithmetic, the greedy quality table and the worked examples.
   Expect `37/37 checks passed`, in about 5 seconds.
4. `python -m knapsack.run_experiments --smoke --out smoke/results.csv` then
   `python -m knapsack.plots smoke/results.csv --out smoke/figures`: the full pipeline on tiny
   settings. Open `smoke/figures/` to see every figure.

If anything fails, the message names the instance (its name holds the seed) so it can be rerun alone.

## Run the tests

```
pytest -q            # all tests
pytest -q -s -k gaps # also print the greedy optimality gaps
```

## Layout

| File | What it is | Task |
|---|---|---|
| `knapsack/instance.py` | `Instance`, `Result`, `is_feasible`, `total_value` | A3 |
| `knapsack/generator.py` | `generate(...)`, `generate_set(...)`, `hand_made()` | C1–C6 |
| `knapsack/brute_force.py` | `solve(inst, time_limit=60.0, max_n=25)` | D1 |
| `knapsack/greedy.py` | `solve_ratio(inst)`, `solve_scarcity(inst)` | D3, D4 |
| `knapsack/local_search.py` | `solve(inst)`: add / 1-for-1 swap from the greedy start | D5 |
| `knapsack/bounds.py` | CPU, RAM and surrogate fractional bounds; LP bound (scipy) | D6, D8 |
| `knapsack/branch_and_bound.py` | `solve(inst)`: depth-first B&B with the min of three bounds | D7 |
| `knapsack/solvers.py` | registry of all solvers; picks up `knapsack/dp.py` automatically | — |
| `knapsack/experiments.py` | `instances("E1")` ... `instances("E5")` | input to F1, G1–G5 |
| `knapsack/run_experiments.py` | the harness: one CSV row per run, plus environment.json | F1, F3–F6 |

Every solver takes an `Instance` and a `time_limit` in seconds, and returns
`Result(value, chosen, optimal, runtime_s, info)`. `chosen` is a sorted tuple of job indices.

## Adding the DP (Derek)

Put `solve(inst, time_limit=60.0) -> Result` in `knapsack/dp.py`. It is then
registered as `"dp"`, included in the cross-solver tests (`tests/test_all_solvers.py`,
which checks it against brute force on 500 instances), and run by the harness.
When the table would be too big, raise `MemoryError`: the harness records an
`out_of_memory` row with the number of cells needed.

## Running experiments

```
python -m knapsack.run_experiments --smoke              # quick check (F6)
python -m knapsack.run_experiments E1 E3 E4 E5 --out results/results.csv
python -m knapsack.run_experiments E2 --algorithms greedy_ratio greedy_scarcity local_search branch_and_bound dp
python -m knapsack.run_experiments E1 --memory --out results/memory.csv   # peak memory, separate run
```

Run the experiments one at a time on one machine so the timings are comparable.
The status column is `ok`, `timeout`, `out_of_memory` or `skipped`. `reference` is
the proven optimum when an exact solver finished, otherwise the LP bound.

## Figures and tables

```
python -m knapsack.plots results/results.csv results/results_e2.csv --out figures/
```

| Output | Shows | Report |
|---|---|---|
| `fig1_e1_runtime.png` | runtime vs n, all algorithms (log scale) | Results: E1 |
| `fig2_e1_nodes.png` | nodes explored vs the 2^(n+1) − 1 worst case | Results: E1 |
| `fig3_e2_scaling.png` | runtime up to n = 5,000 (log-log), with the time limit | Results: E2 |
| `fig4_e3_dp_table.png` | DP table cells vs K (plus DP runtime once dp.py exists) | Complexity / E3 |
| `fig5_e4_quality.png` | heuristic quality vs tightness | Results: E4 |
| `fig6_e5_heatmaps.png` | B&B nodes and greedy quality by instance class | Results: E5 |
| `tables.md`, `summary.csv` | median runtimes, quality mean ± std, timeouts, growth fits | Results tables |

## Experiment instances

```
python -m knapsack.experiments instances/
```

This writes `instances/E1.json` … `E5.json` (680 instances, about 2 MB). Each
instance's name holds its settings and seed, for example
`weak-independent-t0.50-n30-k100x100-s3001`, so any results row can be regenerated with
`generate(...)`. Settings not being studied default to t = 0.5, independent CPU–RAM,
weakly correlated priorities, K = 16 CPU / 64 RAM, and 20 seeds per setting.
