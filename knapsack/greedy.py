"""Greedy heuristics for the 2D 0-1 knapsack (tasks D3 and D4).

Both add jobs in order of "value per unit of resource" while they still fit,
then return the better of that set and the single most valuable job that
fits on its own. Neither is optimal, and in 2D neither has a constant-factor
guarantee (see the H2 instance and the report).

Ties are broken by job index (lower index first), so results are deterministic.
"""
from __future__ import annotations

import time

from .instance import Instance, Result


def best_single(inst: Instance) -> tuple[int, int | None]:
    """(value, index) of the most valuable job that fits alone; (0, None) if none. O(n)."""
    best_v, best_i = 0, None
    for i in range(inst.n):
        if inst.cpu[i] <= inst.C and inst.ram[i] <= inst.R and inst.values[i] > best_v:
            best_v, best_i = inst.values[i], i
    return best_v, best_i


def _ratio_score(v: int, c: int, r: int, C: int, R: int) -> float:
    # A resource with capacity 0 can only hold jobs that need 0 of it, and those
    # cost nothing; skip that term instead of dividing by zero.
    denom = (c / C if C else 0.0) + (r / R if R else 0.0)
    return float("inf") if denom == 0 else v / denom


def _finish(inst, chosen, order, start, name) -> Result:
    g_value = sum(inst.values[i] for i in chosen)
    s_value, s_index = best_single(inst)
    used_single = s_value > g_value
    if used_single:
        chosen, value = [s_index], s_value
    else:
        value = g_value
    return Result(value=value, chosen=tuple(sorted(chosen)), optimal=False,
                  runtime_s=time.perf_counter() - start,
                  info={"algorithm": name, "order": tuple(order),
                        "greedy_value": g_value, "used_single": used_single})


def solve_ratio(inst: Instance, time_limit: float = 60.0) -> Result:
    """Ratio greedy (D3): score v_i / (c_i/C + r_i/R), sort once, take what fits.

    Running time O(n log n) (the sort); memory O(n).
    time_limit is accepted for the common interface; this never comes close.
    """
    start = time.perf_counter()
    C, R = inst.C, inst.R
    scores = [_ratio_score(inst.values[i], inst.cpu[i], inst.ram[i], C, R)
              for i in range(inst.n)]
    order_all = sorted(range(inst.n), key=lambda i: (-scores[i], i))

    c_left, r_left = C, R
    chosen = []
    for i in order_all:
        if inst.cpu[i] <= c_left and inst.ram[i] <= r_left:
            chosen.append(i)
            c_left -= inst.cpu[i]
            r_left -= inst.ram[i]
    return _finish(inst, chosen, chosen, start, "greedy_ratio")


def solve_scarcity(inst: Instance, time_limit: float = 60.0) -> Result:
    """Scarcity-weighted greedy (D4): score v_i / (c_i/c_left + r_i/r_left).

    The scores are recomputed after every pick over the jobs that still fit, so
    a resource that is nearly used up makes jobs that need it look expensive.
    Running time O(n^2) (up to n picks, each scanning up to n jobs); memory O(n).
    """
    start = time.perf_counter()
    c_left, r_left = inst.C, inst.R
    remaining = list(range(inst.n))  # kept in index order for the tie rule
    chosen = []
    while True:
        best_i, best_s = None, -1.0
        for i in remaining:
            c, r = inst.cpu[i], inst.ram[i]
            if c > c_left or r > r_left:
                continue
            s = _ratio_score(inst.values[i], c, r, c_left, r_left)
            if s > best_s:  # strict: ties keep the lower index
                best_i, best_s = i, s
        if best_i is None:
            break
        chosen.append(best_i)
        remaining.remove(best_i)
        c_left -= inst.cpu[best_i]
        r_left -= inst.ram[best_i]
    return _finish(inst, chosen, chosen, start, "greedy_scarcity")
