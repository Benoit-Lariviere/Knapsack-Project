"""Branch and bound for the 2D 0-1 knapsack (task D7).

Depth-first search over take / skip decisions with an explicit stack.
  * Jobs are decided in ratio-greedy order, "take" explored first.
  * Starting incumbent: the better of the two greedy answers.
  * At each node the bound is
        value so far + min(CPU-only, RAM-only, surrogate) fractional bound
    over the undecided jobs. The surrogate constraint R*c_i + C*r_i <= 2CR is
    the sum of the two constraints scaled to a common unit; any set that fits
    both constraints fits it. Adding it cut the nodes on n = 50 from millions
    (timeouts) to thousands. Values are integers, so if floor(bound) <= best
    the subtree cannot beat the incumbent and is pruned.
  * Take is only allowed if the job still fits.

Worst case O(n * 2^n) time: at most 2^(n+1) - 1 nodes, O(n) to compute each
bound. Memory O(n): depth-first, so the stack holds at most one waiting "skip"
entry per level. The bound is valid because each of the three 1D fractional
relaxations is at least the 2D integer optimum of the same subproblem (each
keeps only a constraint every feasible set satisfies, and allows fractions),
so the smallest of the three is still an upper bound.
"""
from __future__ import annotations

import math
import time

from .bounds import fractional_bound, ratio_order
from .greedy import solve_ratio, solve_scarcity
from .instance import Instance, Result

_CHECK_EVERY = 2048


def solve(inst: Instance, time_limit: float = 60.0) -> Result:
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    n, v, c, r, C, R = inst.n, inst.values, inst.cpu, inst.ram, inst.C, inst.R

    # incumbent from the greedies
    g1, g2 = solve_ratio(inst), solve_scarcity(inst)
    inc = g1 if g1.value >= g2.value else g2
    best_value, best_mask = inc.value, sum(1 << i for i in inc.chosen)
    start_value = best_value

    # branching order: ratio-greedy order
    order = sorted(range(n), key=lambda i: (-(v[i] / ((c[i] / C if C else 0) + (r[i] / R if R else 0)))
                                             if (c[i] or r[i]) else -math.inf, i))
    pos = {job: k for k, job in enumerate(order)}
    ord_c = ratio_order(v, c, range(n))
    ord_r = ratio_order(v, r, range(n))
    # surrogate constraint: R*cpu + C*ram <= 2*C*R (the sum of the two
    # constraints, each scaled by the other capacity; integer, so exact)
    s_w = [R * c[i] + C * r[i] for i in range(n)]
    S = 2 * C * R
    ord_s = ratio_order(v, s_w, range(n))

    def bound(depth, c_used, r_used):
        # undecided jobs = those at position >= depth in the branching order
        und = _Suffix(pos, depth)
        return min(fractional_bound(v, c, C - c_used, ord_c, und),
                   fractional_bound(v, r, R - r_used, ord_r, und),
                   fractional_bound(v, s_w, S - R * c_used - C * r_used, ord_s, und))

    root_bound = bound(0, 0, 0)
    nodes = 0
    pruned = 0
    optimal = True
    stack = [(0, 0, 0, 0, 0)]  # depth, c_used, r_used, value, mask
    while stack:
        depth, cu, ru, val, mask = stack.pop()
        nodes += 1
        if nodes % _CHECK_EVERY == 0 and time.perf_counter() > deadline:
            optimal = False
            break
        if val > best_value:
            best_value, best_mask = val, mask
        if depth == n:
            continue
        if math.floor(val + bound(depth, cu, ru) + 1e-9) <= best_value:
            pruned += 1
            continue
        j = order[depth]
        # push skip first so take is popped (explored) first
        stack.append((depth + 1, cu, ru, val, mask))
        if cu + c[j] <= C and ru + r[j] <= R:
            stack.append((depth + 1, cu + c[j], ru + r[j], val + v[j], mask | (1 << j)))

    chosen = tuple(i for i in range(n) if best_mask >> i & 1)
    return Result(value=best_value, chosen=chosen, optimal=optimal,
                  runtime_s=time.perf_counter() - t0,
                  info={"algorithm": "branch_and_bound", "nodes": nodes, "pruned": pruned,
                        "root_bound": root_bound, "start_value": start_value})


class _Suffix:
    """`i in _Suffix(pos, d)` is True when job i is still undecided at depth d."""
    __slots__ = ("pos", "d")

    def __init__(self, pos, d):
        self.pos, self.d = pos, d

    def __contains__(self, i):
        return self.pos[i] >= self.d
