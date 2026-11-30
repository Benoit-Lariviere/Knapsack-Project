"""Brute force for the 2D 0-1 knapsack (task D1).

Tries every subset of jobs (recursive take / skip) and keeps the most
valuable one that fits in both CPU and RAM. A branch stops as soon as it goes
over capacity, because adding more jobs can never make it fit again.

Running time: O(n * 2^n) in the worst case (2^n leaves when every job fits,
O(n) to copy the best set). The capacity check helps in practice but not in
the worst case (t = 1). Memory: O(n) for the recursion and current set.

It is the project's exact reference answer for small n.
"""
from __future__ import annotations

import sys
import time

from .instance import Instance, InputTooLarge, Result

MAX_N = 25
_CHECK_EVERY = 4096


class _TimeUp(Exception):
    pass


def solve(inst: Instance, time_limit: float = 60.0, max_n: int = MAX_N) -> Result:
    """Exact optimum by exhaustive search. Raises InputTooLarge (a ValueError) if n > max_n.

    If time_limit (seconds) runs out, returns the best set found so far with
    optimal=False. Ties keep the first set found, so results are deterministic.
    """
    n = inst.n
    if n > max_n:
        raise InputTooLarge(f"brute force refuses n = {n} > max_n = {max_n}")

    start = time.perf_counter()
    deadline = start + time_limit
    values, cpu, ram, C, R = inst.values, inst.cpu, inst.ram, inst.C, inst.R

    best_value = 0
    best_set: list[int] = []
    current: list[int] = []
    nodes = 0

    def visit(i: int, c_used: int, r_used: int, value: int) -> None:
        nonlocal best_value, best_set, nodes
        nodes += 1
        if nodes % _CHECK_EVERY == 0 and time.perf_counter() > deadline:
            raise _TimeUp
        if i == n:
            if value > best_value:
                best_value = value
                best_set = current.copy()
            return
        # take job i (only if it still fits: an over-capacity branch is dead)
        if c_used + cpu[i] <= C and r_used + ram[i] <= R:
            current.append(i)
            visit(i + 1, c_used + cpu[i], r_used + ram[i], value + values[i])
            current.pop()
        # skip job i
        visit(i + 1, c_used, r_used, value)

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 2 * n + 100))
    optimal = True
    try:
        visit(0, 0, 0, 0)
    except _TimeUp:
        optimal = False
    finally:
        sys.setrecursionlimit(old_limit)

    return Result(value=best_value, chosen=tuple(sorted(best_set)), optimal=optimal,
                  runtime_s=time.perf_counter() - start,
                  info={"nodes": nodes, "algorithm": "brute_force"})
