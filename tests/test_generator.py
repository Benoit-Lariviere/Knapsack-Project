"""Tests for the workload generator (C1-C5). Run with:  pytest -q"""
import itertools
import statistics

import pytest

from knapsack.generator import (PRIORITIES, RELATIONSHIPS, generate,
                                generate_set, hand_made)
from knapsack.instance import Instance, is_feasible, total_value


def corr(x, y):
    return statistics.correlation(list(x), list(y))


# --- reproducibility -------------------------------------------------------

def test_same_seed_same_instance():
    a = generate(50, relationship="positive", priority="strong", seed=7)
    b = generate(50, relationship="positive", priority="strong", seed=7)
    assert a == b


def test_different_seed_different_instance():
    assert generate(50, seed=1) != generate(50, seed=2)


# --- shape and ranges ------------------------------------------------------

@pytest.mark.parametrize("rel", RELATIONSHIPS)
@pytest.mark.parametrize("pri", PRIORITIES)
def test_lengths_and_ranges(rel, pri):
    inst = generate(200, relationship=rel, priority=pri, k_cpu=16, k_ram=64, seed=3)
    assert inst.n == len(inst.cpu) == len(inst.ram) == 200
    assert all(1 <= c <= 16 for c in inst.cpu)
    assert all(1 <= r <= 64 for r in inst.ram)
    assert all(isinstance(v, int) and v >= 1 for v in inst.values)


@pytest.mark.parametrize("t", [0.25, 0.5, 0.75])
def test_capacity_formula(t):
    inst = generate(100, t=t, seed=4)
    assert inst.C == max(1, int(t * sum(inst.cpu)))
    assert inst.R == max(1, int(t * sum(inst.ram)))


def test_t_equal_one_everything_fits():
    inst = generate(30, t=1.0, seed=5)
    assert is_feasible(inst, range(inst.n))


def test_tiny_instance_capacity_at_least_one():
    inst = generate(1, t=0.25, k_cpu=1, k_ram=1, seed=0)
    assert inst.C >= 1 and inst.R >= 1


# --- CPU-RAM relationship --------------------------------------------------

def test_positive_relationship():
    inst = generate(2000, relationship="positive", seed=11)
    assert corr(inst.cpu, inst.ram) > 0.5


def test_negative_relationship():
    inst = generate(2000, relationship="negative", seed=11)
    assert corr(inst.cpu, inst.ram) < -0.5


def test_independent_relationship():
    inst = generate(2000, relationship="independent", seed=11)
    assert abs(corr(inst.cpu, inst.ram)) < 0.1


# --- priority classes ------------------------------------------------------

def size(inst):
    return [inst.cpu[i] / inst.C + inst.ram[i] / inst.R for i in range(inst.n)]


@pytest.mark.parametrize("pri,check", [
    ("strong", lambda r: r > 0.95),
    ("weak", lambda r: r > 0.8),
    ("inverse_strong", lambda r: r > 0.9),
    ("uncorrelated", lambda r: abs(r) < 0.1),
])
def test_priority_correlation(pri, check):
    inst = generate(2000, priority=pri, seed=12)
    assert check(corr(size(inst), inst.values))


def test_strong_values_exceed_inverse():
    s = generate(100, priority="strong", seed=13)
    i = generate(100, priority="inverse_strong", seed=13)
    assert s.cpu == i.cpu and s.ram == i.ram  # same jobs, different values
    assert all(a > b for a, b in zip(s.values, i.values))


# --- bad input -------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(n=0), dict(n=-3), dict(n=10, t=0), dict(n=10, t=1.5),
    dict(n=10, relationship="sideways"), dict(n=10, priority="random"),
    dict(n=10, k_cpu=0), dict(n=10, k_ram=0),
])
def test_bad_arguments_raise(kwargs):
    n = kwargs.pop("n")
    with pytest.raises(ValueError):
        generate(n, **kwargs)


def test_instance_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        Instance((1, 2), (1,), (1, 1), 5, 5)


# --- naming and sets -------------------------------------------------------

def test_name_traces_back_to_parameters():
    inst = generate(40, t=0.75, relationship="negative", priority="weak", seed=99)
    assert inst.name == "weak-negative-t0.75-n40-s99"
    assert inst.seed == 99


def test_name_includes_k_when_not_default():
    inst = generate(30, k_cpu=100, k_ram=100, seed=1)
    assert inst.name == "uncorrelated-independent-t0.50-n30-k100x100-s1"


def test_generate_set_size_and_unique_names():
    insts = generate_set([10, 20], seeds=range(2))
    assert len(insts) == 2 * 3 * 3 * 4 * 2
    assert len({x.name for x in insts}) == len(insts)


# --- hand-made instances (C5) ----------------------------------------------

def exhaustive_best(inst):
    best = 0
    for k in range(inst.n + 1):
        for combo in itertools.combinations(range(inst.n), k):
            if is_feasible(inst, combo):
                best = max(best, total_value(inst, combo))
    return best


@pytest.mark.parametrize("inst,opt,chosen", hand_made(), ids=lambda x: getattr(x, "name", None))
def test_hand_made_answers_are_right(inst, opt, chosen):
    assert is_feasible(inst, chosen)
    assert total_value(inst, chosen) == opt
    assert exhaustive_best(inst) == opt


# --- shared helpers ---------------------------------------------------------

def test_is_feasible_rejects_duplicates_and_bad_indices():
    inst, _, _ = hand_made()[0]
    assert not is_feasible(inst, [1, 1])
    assert not is_feasible(inst, [5])
    assert not is_feasible(inst, [0, 1])  # over capacity
