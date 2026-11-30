"""Tests for ratio greedy (D3) and scarcity-weighted greedy (D4). Run with:  pytest -q

Add -s to see the printed optimality gaps used in the report.
"""
import statistics

import pytest

from knapsack import brute_force
from knapsack.generator import PRIORITIES, RELATIONSHIPS, generate, hand_made
from knapsack.greedy import best_single, solve_ratio, solve_scarcity
from knapsack.instance import Instance, is_feasible, total_value

SOLVERS = [solve_ratio, solve_scarcity]

# Ratio greedy takes jobs 1, 0 (value 14) and fills RAM. Scarcity greedy takes
# job 1, then sees RAM is now the scarce resource and prefers job 3 (value 16).
SCARCITY_WINS = Instance(values=(5, 9, 8, 7), cpu=(1, 1, 6, 3), ram=(4, 4, 6, 4),
                         C=6, R=8, name="scarcity-wins")


def random_instances(count, n):
    out = []
    for s in range(count):
        out.append(generate(n, t=(0.25, 0.5, 0.75)[s % 3],
                            priority=PRIORITIES[s % 4],
                            relationship=RELATIONSHIPS[s % 3], seed=s))
    return out


@pytest.mark.parametrize("solve", SOLVERS)
def test_always_feasible(solve):
    for inst in random_instances(200, 40):
        res = solve(inst)
        assert is_feasible(inst, res.chosen), inst.name
        assert res.value == total_value(inst, res.chosen)
        assert res.optimal is False


@pytest.mark.parametrize("solve", SOLVERS)
def test_never_beats_brute_force(solve):
    for inst in random_instances(60, 12):
        assert solve(inst).value <= brute_force.solve(inst).value, inst.name


def test_h2_ratio_greedy_is_suboptimal():
    h2, opt, _ = hand_made()[1]
    res = solve_ratio(h2)
    assert res.info["order"] == (3, 2)
    assert res.value == 7 and opt == 8


@pytest.mark.parametrize("solve", SOLVERS)
def test_h3_nothing_fits(solve):
    h3 = hand_made()[2][0]
    res = solve(h3)
    assert res.value == 0 and res.chosen == ()


@pytest.mark.parametrize("solve", SOLVERS)
def test_best_single_fix(solve):
    # Ten small jobs score better, fill part of the server and block the big job.
    inst = Instance(values=(100,) + (2,) * 10, cpu=(100,) + (1,) * 10,
                    ram=(100,) + (1,) * 10, C=100, R=100)
    res = solve(inst)
    assert res.info["greedy_value"] == 20
    assert res.info["used_single"] is True
    assert res.value == 100 and res.chosen == (0,)


def test_scarcity_beats_ratio():
    assert solve_ratio(SCARCITY_WINS).value == 14
    assert solve_scarcity(SCARCITY_WINS).value == 16
    assert brute_force.solve(SCARCITY_WINS).value == 16


@pytest.mark.parametrize("solve", SOLVERS)
def test_tie_goes_to_lower_index(solve):
    inst = Instance(values=(5, 5), cpu=(3, 3), ram=(3, 3), C=4, R=4)
    assert solve(inst).chosen == (0,)


@pytest.mark.parametrize("solve", SOLVERS)
def test_everything_fits(solve):
    inst = generate(30, t=1.0, seed=3)
    assert solve(inst).chosen == tuple(range(30))


@pytest.mark.parametrize("solve", SOLVERS)
def test_zero_capacity_no_crash(solve):
    inst = Instance(values=(3, 4), cpu=(0, 1), ram=(1, 1), C=0, R=5)
    res = solve(inst)
    assert res.chosen == (0,) and res.value == 3


@pytest.mark.parametrize("solve", SOLVERS)
def test_deterministic(solve):
    inst = generate(80, priority="weak", seed=4)
    assert solve(inst).chosen == solve(inst).chosen


def test_best_single_helper():
    assert best_single(Instance((3, 9, 5), (1, 9, 1), (1, 1, 1), 2, 2)) == (5, 2)
    assert best_single(Instance((3,), (5,), (1,), 2, 2)) == (0, None)


def test_scales_to_large_n():
    inst = generate(3000, seed=5)
    assert solve_ratio(inst).runtime_s < 2
    assert solve_scarcity(inst).runtime_s < 60


def test_print_gaps_for_report():
    """Not an assertion: prints mean and worst greedy/optimum per class (n = 15)."""
    print("\nclass            ratio mean/min   scarcity mean/min")
    for pri in PRIORITIES:
        ga, gb = [], []
        for s in range(30):
            inst = generate(15, priority=pri, seed=s)
            opt = brute_force.solve(inst).value
            ga.append(solve_ratio(inst).value / opt)
            gb.append(solve_scarcity(inst).value / opt)
        print(f"{pri:16} {statistics.mean(ga):.3f} / {min(ga):.3f}    "
              f"{statistics.mean(gb):.3f} / {min(gb):.3f}")
