"""Tests for brute force (D1). Run with:  pytest -q"""
import itertools

import pytest

from knapsack import brute_force
from knapsack.generator import PRIORITIES, RELATIONSHIPS, generate, hand_made
from knapsack.instance import Instance, is_feasible, total_value


def naive_best(inst):
    best = 0
    for k in range(inst.n + 1):
        for combo in itertools.combinations(range(inst.n), k):
            if is_feasible(inst, combo):
                best = max(best, total_value(inst, combo))
    return best


@pytest.mark.parametrize("inst,opt,chosen", hand_made(), ids=["H1", "H2", "H3"])
def test_hand_made(inst, opt, chosen):
    res = brute_force.solve(inst)
    assert res.value == opt
    assert res.optimal
    assert is_feasible(inst, res.chosen)
    if opt == 0:
        assert res.chosen == ()


def test_h2_exact_set():
    h2 = hand_made()[1][0]
    assert brute_force.solve(h2).chosen == (1, 3)


def test_everything_fits():
    inst = generate(12, t=1.0, seed=2)
    res = brute_force.solve(inst)
    assert res.chosen == tuple(range(12))
    assert res.value == sum(inst.values)


def test_nothing_fits():
    inst = Instance((5, 6), (3, 4), (1, 1), 2, 10)
    res = brute_force.solve(inst)
    assert res.value == 0 and res.chosen == ()


def test_single_job():
    assert brute_force.solve(Instance((7,), (1,), (1,), 1, 1)).value == 7
    assert brute_force.solve(Instance((7,), (2,), (1,), 1, 1)).value == 0


def test_zero_capacity():
    inst = Instance((4, 5), (1, 1), (1, 1), 0, 10)
    assert brute_force.solve(inst).value == 0


@pytest.mark.parametrize("seed", range(50))
def test_matches_naive_enumeration(seed):
    pri = PRIORITIES[seed % 4]
    rel = RELATIONSHIPS[seed % 3]
    t = (0.25, 0.5, 0.75)[seed % 3]
    inst = generate(4 + seed % 9, t=t, priority=pri, relationship=rel, seed=seed)
    res = brute_force.solve(inst)
    assert is_feasible(inst, res.chosen)
    assert res.value == total_value(inst, res.chosen)
    assert res.value == naive_best(inst)


def test_refuses_large_n():
    with pytest.raises(ValueError):
        brute_force.solve(generate(26, seed=0))


def test_time_limit_returns_not_optimal():
    inst = generate(25, t=1.0, seed=0)  # every job fits: no pruning at all
    res = brute_force.solve(inst, time_limit=0.01)
    assert res.optimal is False
    assert is_feasible(inst, res.chosen)


def test_deterministic():
    inst = generate(14, priority="strong", seed=8)
    assert brute_force.solve(inst).chosen == brute_force.solve(inst).chosen


def test_reports_node_count():
    res = brute_force.solve(generate(10, t=1.0, seed=1))
    assert res.info["nodes"] == 2 ** 11 - 1  # full binary tree of depth 10
