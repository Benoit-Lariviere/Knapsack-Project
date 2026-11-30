"""Upper bounds on the optimum (tasks D6 and D8).

Fractional bounds (D6): drop the RAM constraint and solve the 1D problem with
fractions allowed (sort by v/c, fill, take a fraction of the next job). That
relaxation's value is >= the 2D optimum. Same for RAM. Their minimum is also an
upper bound. A third 1D relaxation uses the surrogate constraint
R*c_i + C*r_i <= 2CR (the two constraints added in a common unit). Branch and
bound uses the minimum of all three at every node. O(n) per call once the
orders are sorted.

LP bound (D8): the LP relaxation, max sum v_i x_i with both constraints and
0 <= x_i <= 1, solved with scipy. It is at most the min of the three fractional
bounds, because its feasible region lies inside each 1D relaxation's region.
"""
from __future__ import annotations

from .instance import Instance


def ratio_order(values, weights, items) -> list[int]:
    """Items sorted by value per unit of this resource (weight 0 first), ties by index."""
    def key(i):
        w = weights[i]
        return (0, -values[i], i) if w == 0 else (1, -values[i] / w, i)
    return sorted(items, key=key)


def fractional_bound(values, weights, cap, order, undecided) -> float:
    """Greedy fractional fill of capacity `cap` with the undecided items, in `order`.

    `undecided` is a container supporting `in` (or None for all items). O(n).
    """
    total = 0.0
    left = cap
    for i in order:
        if undecided is not None and i not in undecided:
            continue
        w = weights[i]
        if w <= left:
            total += values[i]
            left -= w
        else:
            if left > 0:
                total += values[i] * left / w
            break
    return total


def min_fractional_bound(inst: Instance) -> float:
    """min(CPU-only, RAM-only, surrogate) fractional bound for the whole instance."""
    items = range(inst.n)
    v, C, R = inst.values, inst.C, inst.R
    s_w = [R * inst.cpu[i] + C * inst.ram[i] for i in items]
    bc = fractional_bound(v, inst.cpu, C, ratio_order(v, inst.cpu, items), None)
    br = fractional_bound(v, inst.ram, R, ratio_order(v, inst.ram, items), None)
    bs = fractional_bound(v, s_w, 2 * C * R, ratio_order(v, s_w, items), None)
    return min(bc, br, bs)


def lp_bound(inst: Instance) -> float:
    """LP relaxation value via scipy.optimize.linprog (HiGHS). Needs scipy."""
    from scipy.optimize import linprog  # imported here so the rest works without scipy

    if inst.n == 0:
        return 0.0
    res = linprog(c=[-v for v in inst.values],
                  A_ub=[list(inst.cpu), list(inst.ram)], b_ub=[inst.C, inst.R],
                  bounds=[(0, 1)] * inst.n, method="highs")
    if not res.success:
        raise RuntimeError(f"linprog failed: {res.message}")
    return -res.fun
