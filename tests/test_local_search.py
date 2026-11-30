"""Tests for local search (D5). Run with:  pytest -q"""
import pytest

from knapsack import brute_force, local_search
from knapsack.generator import PRIORITIES, RELATIONSHIPS, generate, hand_made
from knapsack.greedy import solve_ratio
from knapsack.instance import Instance, is_feasible, total_value


def test_h2_one_swap_reaches_optimum():
    h2, opt, best = hand_made()[1]
    res = local_search.solve(h2)
    assert res.info["start_value"] == 7
    assert res.value == opt == 8 and res.chosen == best
    assert res.info["swaps"] == 1 and res.info["adds"] == 0


def test_add_move():
    # starting from an empty set, adds fill the server
    inst = Instance((4, 3), (1, 1), (1, 1), 2, 2)
    res = local_search.solve(inst, start=())
    assert res.value == 7 and res.info["adds"] == 2


@pytest.mark.parametrize("seed", range(40))
def test_feasible_at_least_greedy_at_most_optimum(seed):
    inst = generate(6 + seed % 9, t=(0.25, 0.5, 0.75)[seed % 3],
                    priority=PRIORITIES[seed % 4], relationship=RELATIONSHIPS[seed % 3], seed=seed)
    res = local_search.solve(inst)
    assert is_feasible(inst, res.chosen)
    assert res.value == total_value(inst, res.chosen)
    assert solve_ratio(inst).info["greedy_value"] <= res.value <= brute_force.solve(inst).value


def test_result_is_a_local_optimum():
    inst = generate(60, priority="weak", seed=3)
    res = local_search.solve(inst)
    S = set(res.chosen)
    cu = sum(inst.cpu[i] for i in S); ru = sum(inst.ram[i] for i in S)
    for k in set(range(inst.n)) - S:
        assert not (cu + inst.cpu[k] <= inst.C and ru + inst.ram[k] <= inst.R)  # no add
        for j in S:
            fits = (cu - inst.cpu[j] + inst.cpu[k] <= inst.C and ru - inst.ram[j] + inst.ram[k] <= inst.R)
            assert not (fits and inst.values[k] > inst.values[j])  # no improving swap


def test_deterministic_and_counts_passes():
    inst = generate(80, seed=9)
    a, b = local_search.solve(inst), local_search.solve(inst)
    assert a.chosen == b.chosen
    assert a.info["passes"] == a.info["adds"] + a.info["swaps"] + 1


def test_time_limit_zero_returns_start():
    inst = generate(50, seed=1)
    res = local_search.solve(inst, time_limit=0)
    assert res.info["timed_out"] and is_feasible(inst, res.chosen)
