"""Tests for the experiment instance sets. Run with:  pytest -q"""
import pytest

from knapsack.experiments import SETTINGS, SEEDS, from_dict, instances, load, save, to_dict

EXPECTED_SETTINGS = {"E1": 5, "E2": 5, "E3": 3, "E4": 9, "E5": 12}


@pytest.mark.parametrize("exp,count", EXPECTED_SETTINGS.items())
def test_counts(exp, count):
    assert len(SETTINGS[exp]) == count
    assert len(instances(exp)) == count * SEEDS


def test_names_unique_across_all_experiments():
    names = [i.name for e in SETTINGS for i in instances(e)]
    assert len(set(names)) == len(names)


def test_reproducible():
    assert instances("E4") == instances("E4")


def test_e1_small_enough_for_brute_force():
    assert max(i.n for i in instances("E1")) <= 25


def test_e3_capacity_grows_with_k():
    insts = instances("E3")
    by_k = [insts[k * SEEDS: (k + 1) * SEEDS] for k in range(3)]
    means = [sum(i.C for i in group) / SEEDS for group in by_k]
    assert means[0] < means[1] < means[2]


def test_e4_tightness_values():
    insts = instances("E4")
    ts = sorted({i.name.split("-t")[1].split("-")[0] for i in insts})
    assert ts == [f"{0.1 * k:.2f}" for k in range(1, 10)]


def test_e5_covers_all_classes():
    combos = {tuple(i.name.split("-")[:2]) for i in instances("E5")}
    assert len(combos) == 12


def test_unknown_experiment():
    with pytest.raises(ValueError):
        instances("E9")


def test_json_round_trip(tmp_path):
    path = save("E3", tmp_path)
    assert load(path) == instances("E3")
    one = instances("E1")[0]
    assert from_dict(to_dict(one)) == one
