"""Tests for the bounds (D6, D8) and branch and bound (D7). Run with:  pytest -q"""
import pytest

from knapsack import branch_and_bound, brute_force
from knapsack.bounds import fractional_bound, lp_bound, min_fractional_bound, ratio_order
from knapsack.generator import PRIORITIES, RELATIONSHIPS, generate, hand_made
from knapsack.instance import Instance, is_feasible

scipy = pytest.importorskip("scipy")


def test_fractional_bound_by_hand():
    # v = (6, 5), w = (4, 3), cap 5: take job 0 (ratio 1.5) whole, then 1/3 of job 1
    order = ratio_order((6, 5), (4, 3), range(2))
    assert order == [1, 0]  # 5/3 > 6/4
    assert fractional_bound((6, 5), (4, 3), 5, order, None) == pytest.approx(5 + 6 * 2 / 4)


def test_fractional_bound_skips_decided():
    order = [0, 1, 2]
    assert fractional_bound((5, 4, 3), (1, 1, 1), 2, order, {1, 2}) == 7


@pytest.mark.parametrize("inst,opt,_", hand_made(), ids=["H1", "H2", "H3"])
def test_hand_made(inst, opt, _):
    res = branch_and_bound.solve(inst)
    assert res.value == opt and res.optimal and is_feasible(inst, res.chosen)


@pytest.mark.parametrize("seed", range(80))
def test_matches_brute_force_and_bound_order(seed):
    inst = generate(4 + seed % 12, t=(0.25, 0.5, 0.75)[seed % 3],
                    priority=PRIORITIES[seed % 4], relationship=RELATIONSHIPS[seed % 3], seed=seed)
    opt = brute_force.solve(inst).value
    res = branch_and_bound.solve(inst)
    assert res.value == opt and res.optimal
    lp = lp_bound(inst)
    # T5: optimum <= LP bound <= B&B root bound, nodes <= 2^(n+1) - 1
    assert opt <= lp + 1e-6
    assert lp <= res.info["root_bound"] + 1e-6
    assert res.info["root_bound"] == pytest.approx(min_fractional_bound(inst))
    assert res.info["nodes"] <= 2 ** (inst.n + 1) - 1


def test_never_below_greedy_start():
    inst = generate(40, priority="strong", seed=2)
    res = branch_and_bound.solve(inst)
    assert res.value >= res.info["start_value"]


@pytest.mark.parametrize("pri", PRIORITIES)
def test_solves_n100_quickly(pri):
    res = branch_and_bound.solve(generate(100, priority=pri, seed=1), time_limit=30)
    assert res.optimal


def test_time_limit_marks_not_optimal():
    inst = generate(300, priority="weak", seed=4)
    res = branch_and_bound.solve(inst, time_limit=0.001)
    assert not res.optimal and is_feasible(inst, res.chosen)


def test_lp_bound_all_fit():
    inst = generate(10, t=1.0, seed=1)
    assert lp_bound(inst) == pytest.approx(sum(inst.values))


def test_zero_capacity():
    inst = Instance((3, 4), (1, 1), (1, 1), 0, 5)
    assert branch_and_bound.solve(inst).value == 0
    assert lp_bound(inst) == pytest.approx(0)
