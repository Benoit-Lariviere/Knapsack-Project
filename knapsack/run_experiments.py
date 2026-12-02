"""Experiment harness (tasks F1, F3, F4, F5, F6; F2 is Derek's).

    python -m knapsack.run_experiments E1 E3 --out results.csv
    python -m knapsack.run_experiments --smoke          # F6: quick check, every column fills
    python -m knapsack.run_experiments E4 --memory      # also measure peak memory (slower)

Writes one CSV row per (instance, algorithm) run, plus environment.json next to it.

Status column:
  ok             solver finished (exact solvers: proved optimal)
  timeout        hit the time limit; value is the best found so far (row kept, F3)
  out_of_memory  solver raised MemoryError; needed_cells = n * (C+1) * (R+1) (F3).
                 Derek: have the DP raise MemoryError when it refuses a table.
  skipped        solver refused the input (brute force with n > 25)

Reference (F4): the optimum if any exact solver proved it on that instance,
otherwise the LP bound. ratio_to_ref = value / reference.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

from . import experiments, solvers
from .bounds import lp_bound
from .instance import InputTooLarge

COLUMNS = ["experiment", "instance", "seed", "n", "t", "priority", "relationship",
           "k_cpu", "k_ram", "C", "R", "algorithm", "status", "error_message", "value", "optimal",
           "runtime_s", "peak_mem_kb", "nodes", "passes",
           "states", "table_cells", "needed_cells",
           "lp_bound", "reference", "ref_source", "ratio_to_ref"]

EXACT_NAMES = set(solvers.EXACT)


def measure(solve, inst, time_limit, memory=False):
    """F2 placeholder (Derek owns this): wall-clock time around the solve call
    only, and optionally peak memory with tracemalloc (which slows Python down,
    so memory and timing runs are best done separately)."""
    if memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    error_message = None
    try:
        res = solve(inst, time_limit=time_limit)
        err = None
    except MemoryError as e:
        res, err = None, "out_of_memory"
        error_message = str(e) or "MemoryError"
    except InputTooLarge as e:  # only a deliberate refusal; any other error is a bug and stops the run
        res, err = None, "skipped"
        error_message = str(e) 
    finally:    
      elapsed = time.perf_counter() - t0
      peak = None
      if memory:
          peak = tracemalloc.get_traced_memory()[1] / 1024
          tracemalloc.stop()
    return res, err, elapsed, peak, error_message


def parse_name(name):
    """priority-relationship-t0.50-n30[-k100x100]-s3001 -> dict."""
    parts = name.split("-")
    d = {"priority": parts[0], "relationship": parts[1], "t": float(parts[2][1:]),
         "k_cpu": 16, "k_ram": 64}
    for p in parts[3:]:
        if p.startswith("k"):
            a, b = p[1:].split("x")
            d["k_cpu"], d["k_ram"] = int(a), int(b)
    return d


def run_instance(exp, inst, algos, time_limit, memory):
    rows = []
    meta = parse_name(inst.name)
    for name in algos:
        res, err, elapsed, peak, error_message = measure(solvers.ALL[name], inst, time_limit, memory)
        row = {"experiment": exp, "instance": inst.name, "seed": inst.seed, "n": inst.n,
               "C": inst.C, "R": inst.R, "algorithm": name, **meta,
               "runtime_s": round(elapsed, 6),
               "peak_mem_kb": None if peak is None else round(peak, 1)}
        if res is None:
            row["status"] = err
            row["error_message"] = error_message
            if err == "out_of_memory":
                row["needed_cells"] = inst.n * (inst.C + 1) * (inst.R + 1)
        else:
            timed_out = (name in EXACT_NAMES and not res.optimal) or res.info.get("timed_out")
            row.update(status="timeout" if timed_out else "ok",
                       value=res.value,
                       optimal=res.optimal,
                       nodes=res.info.get("nodes"),
                       passes=res.info.get("passes"),
                       states=res.info.get("states"),
                       table_cells=res.info.get("table_cells"))
        rows.append(row)

    # F4: reference value for this instance
    proved = [r["value"] for r in rows if r["algorithm"] in EXACT_NAMES and r.get("optimal")]
    try:
        lp = lp_bound(inst)
    except Exception:  # scipy missing or solver failure: leave blank
        lp = None
    if proved:
        ref, src = max(proved), "optimum"
    else:
        ref, src = lp, "lp_bound"
    for r in rows:
        r["lp_bound"] = None if lp is None else round(lp, 4)
        r["reference"], r["ref_source"] = ref, src
        if r.get("value") is not None and ref:
            r["ratio_to_ref"] = round(r["value"] / ref, 6)
    return rows


def environment():
    """F5: what the results were measured on."""
    return {"python": sys.version, "implementation": platform.python_implementation(),
            "os": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="*", default=list(experiments.SETTINGS))
    ap.add_argument("--algorithms", nargs="*", default=list(solvers.ALL))
    ap.add_argument("--seeds", type=int, default=experiments.SEEDS)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--memory", action="store_true", help="measure peak memory (slower)")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--smoke", action="store_true",
                    help="F6: 1 seed, 2 s limit, first two settings of each experiment")
    a = ap.parse_args(argv)

    if a.smoke:
        a.seeds, a.time_limit, a.memory = 1, 2.0, True
    unknown = set(a.algorithms) - set(solvers.ALL)
    if unknown:
        ap.error(f"unknown algorithms {unknown}; available: {list(solvers.ALL)}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "environment.json").write_text(json.dumps(environment(), indent=2))

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for exp in a.experiments:
            insts = experiments.instances(exp, seeds=a.seeds)
            if a.smoke:
                insts = insts[: 2 * a.seeds]
                insts = [i for i in insts if i.n <= 100]
            for k, inst in enumerate(insts, 1):
                for row in run_instance(exp, inst, a.algorithms, a.time_limit, a.memory):
                    w.writerow(row)
                f.flush()
                print(f"{exp} {k}/{len(insts)} {inst.name}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
