"""Local search for the 2D 0-1 knapsack (task D5).

Starts from the ratio-greedy set and repeatedly applies the best improving move:
  * add:  put in a job that still fits (gain = its value)
  * swap: take one chosen job out and put one unchosen job in, if the result
          fits and the value goes up (gain = v_in - v_out)
It stops at a local optimum: a set no single add or 1-for-1 swap can improve.

Each pass costs O(n^2) (every out/in pair). Every pass raises the value by at
least 1 (values are integers), so there are at most sum(v) passes: the total is
O(n^2 * sum(v)) in the worst case, though in practice it stops after a few passes.
It always stops, because the value strictly increases and is bounded by sum(v).
Not optimal: the local optimum can still be worse than the global one.
"""
from __future__ import annotations

import time

from .greedy import solve_ratio
from .instance import Instance, Result


def solve(inst: Instance, time_limit: float = 60.0, start: tuple[int, ...] | None = None) -> Result:
    """Best-improvement local search. `start` defaults to the ratio-greedy set."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    if start is None:
        start = solve_ratio(inst).chosen
    v, c, r = inst.values, inst.cpu, inst.ram

    chosen = set(start)
    c_used = sum(c[i] for i in chosen)
    r_used = sum(r[i] for i in chosen)
    value = sum(v[i] for i in chosen)
    start_value = value
    passes = adds = swaps = 0
    timed_out = False

    while True:
        if time.perf_counter() > deadline:
            timed_out = True
            break
        passes += 1
        best_gain, best_move = 0, None
        outside = [k for k in range(inst.n) if k not in chosen]
        # add moves
        for k in outside:
            if c_used + c[k] <= inst.C and r_used + r[k] <= inst.R and v[k] > best_gain:
                best_gain, best_move = v[k], (None, k)
        # 1-for-1 swaps
        for j in sorted(chosen):
            c_wo, r_wo = c_used - c[j], r_used - r[j]
            for k in outside:
                gain = v[k] - v[j]
                if gain > best_gain and c_wo + c[k] <= inst.C and r_wo + r[k] <= inst.R:
                    best_gain, best_move = gain, (j, k)
        if best_move is None:
            break  # local optimum
        out, inn = best_move
        if out is None:
            adds += 1
        else:
            swaps += 1
            chosen.remove(out)
            c_used -= c[out]; r_used -= r[out]
        chosen.add(inn)
        c_used += c[inn]; r_used += r[inn]
        value += best_gain

    return Result(value=value, chosen=tuple(sorted(chosen)), optimal=False,
                  runtime_s=time.perf_counter() - t0,
                  info={"algorithm": "local_search", "start_value": start_value,
                        "passes": passes, "adds": adds, "swaps": swaps,
                        "timed_out": timed_out})
