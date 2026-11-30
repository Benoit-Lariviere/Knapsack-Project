"""One registry of every solver, used by the tests and the experiment harness.

Derek's DP plugs in automatically: once knapsack/dp.py exists with
`solve(inst, time_limit=60.0) -> Result`, it is added here as "dp".
"""
from __future__ import annotations

from . import branch_and_bound, brute_force, greedy, local_search

EXACT = {
    "brute_force": brute_force.solve,
    "branch_and_bound": branch_and_bound.solve,
}
HEURISTIC = {
    "greedy_ratio": greedy.solve_ratio,
    "greedy_scarcity": greedy.solve_scarcity,
    "local_search": local_search.solve,
}

try:  # Derek's DP (task D2)
    from . import dp as _dp
    EXACT["dp"] = _dp.solve
except ImportError:
    pass

ALL = {**EXACT, **HEURISTIC}
