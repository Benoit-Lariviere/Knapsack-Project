"""Cross-solver tests (T1-T6). Every solver in the registry, including Derek's DP
once knapsack/dp.py exists, is checked the same way. Run with:  pytest -q
"""
import pytest

from knapsack import brute_force, solvers
from knapsack.generator import PRIORITIES, RELATIONSHIPS, generate, hand_made
from knapsack.instance import Instance, is_feasible, total_value

ALL = list(solvers.ALL.items())
EXACT = list(solvers.EXACT.items())
HEUR = list(solvers.HEURISTIC.items())


def small_instances(count=500):
    return [generate(4 + s % 12, t=(0.25, 0.5, 0.75)[s % 3], priority=PRIORITIES[s % 4],
                     relationship=RELATIONSHIPS[s % 3], seed=10_000 + s) for s in range(count)]


SMALL = small_instances()
OPT = {inst.name: brute_force.solve(inst).value for inst in SMALL}


# T1: hand-made instances
@pytest.mark.parametrize("name,solve", EXACT)
@pytest.mark.parametrize("case", range(3), ids=["H1", "H2", "H3"])
def test_t1_exact_on_hand_made(name, solve, case):
    inst, opt, _ = hand_made()[case]
    assert solve(inst).value == opt


def test_t1_h2_greedy_vs_local_search():
    h2 = hand_made()[1][0]
    assert solvers.ALL["greedy_ratio"](h2).value == 7
    assert solvers.ALL["local_search"](h2).value == 8


# T2: exact solvers agree on 500 instances with n <= 15
@pytest.mark.parametrize("name,solve", EXACT)
def test_t2_exact_agree(name, solve):
    for inst in SMALL:
        res = solve(inst)
        assert res.value == OPT[inst.name], (name, inst.name)
        assert res.optimal


# T3: every solver returns a feasible set whose value matches
@pytest.mark.parametrize("name,solve", ALL)
def test_t3_feasible_and_value_matches(name, solve):
    for inst in SMALL[:150]:
        res = solve(inst)
        assert is_feasible(inst, res.chosen), (name, inst.name)
        assert res.value == total_value(inst, res.chosen)
        assert list(res.chosen) == sorted(res.chosen)


# T4: heuristics <= optimum, local search >= ratio greedy's own set
@pytest.mark.parametrize("name,solve", HEUR)
def test_t4_heuristics_at_most_optimum(name, solve):
    for inst in SMALL:
        assert solve(inst).value <= OPT[inst.name]


def test_t4_local_search_at_least_greedy():
    for inst in SMALL:
        g = solvers.ALL["greedy_ratio"](inst).info["greedy_value"]
        assert solvers.ALL["local_search"](inst).value >= g


# T6: edge cases
@pytest.mark.parametrize("name,solve", ALL)
def test_t6_edge_cases(name, solve):
    assert solve(Instance((5,), (1,), (1,), 1, 1)).value == 5            # n = 1, fits
    assert solve(Instance((5,), (2,), (1,), 1, 1)).value == 0            # n = 1, too big
    assert solve(Instance((3, 4), (1, 1), (1, 1), 0, 5)).value == 0      # capacity 0
    tie = Instance((5, 5), (3, 3), (3, 3), 4, 4)                          # tied jobs
    assert solve(tie).value == 5
    inst = generate(12, priority="strong", seed=5)
    assert solve(inst).chosen == solve(inst).chosen                      # deterministic


@pytest.mark.parametrize("name,solve", ALL)
def test_t6_everything_fits(name, solve):
    inst = generate(10, t=1.0, seed=1)
    assert solve(inst).value == sum(inst.values)
