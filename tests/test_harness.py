"""Tests for the experiment harness (F1, F3-F6). Run with:  pytest -q"""
import csv
import json

import pytest

from knapsack import run_experiments as rx
from knapsack import solvers
from knapsack.generator import generate
from knapsack.instance import Result

pytest.importorskip("scipy")


def test_parse_name():
    d = rx.parse_name("weak-negative-t0.75-n30-k100x100-s3001")
    assert d == {"priority": "weak", "relationship": "negative", "t": 0.75, "k_cpu": 100, "k_ram": 100}
    assert rx.parse_name("strong-positive-t0.50-n5-s1")["k_cpu"] == 16


def test_rows_have_reference_and_ratio():
    inst = generate(10, seed=1)
    rows = rx.run_instance("E1", inst, list(solvers.ALL), 10, memory=False)
    assert {r["algorithm"] for r in rows} == set(solvers.ALL)
    opt = [r for r in rows if r["algorithm"] == "brute_force"][0]["value"]
    for r in rows:
        assert r["reference"] == opt and r["ref_source"] == "optimum"
        assert 0 < r["ratio_to_ref"] <= 1
        assert r["lp_bound"] >= opt - 1e-6


def test_timeout_and_out_of_memory_rows(monkeypatch):
    def slow(inst, time_limit=60.0):
        return Result(5, (), optimal=False, info={})

    def oom(inst, time_limit=60.0):
        raise MemoryError

    monkeypatch.setitem(solvers.ALL, "fake_exact", slow)
    monkeypatch.setitem(solvers.ALL, "fake_dp", oom)
    monkeypatch.setattr(rx, "EXACT_NAMES", {"fake_exact", "fake_dp"})
    inst = generate(8, seed=2)
    rows = {r["algorithm"]: r for r in rx.run_instance("E3", inst, ["fake_exact", "fake_dp"], 1, False)}
    assert rows["fake_exact"]["status"] == "timeout"
    assert rows["fake_dp"]["status"] == "out_of_memory"
    assert rows["fake_dp"]["needed_cells"] == 8 * (inst.C + 1) * (inst.R + 1)
    # nothing proved optimal -> falls back to the LP bound
    assert rows["fake_exact"]["ref_source"] == "lp_bound"


def test_brute_force_skipped_above_25():
    rows = rx.run_instance("E2", generate(50, seed=1), ["brute_force"], 5, False)
    assert rows[0]["status"] == "skipped"


def test_smoke_run_fills_every_column(tmp_path):
    out = tmp_path / "results.csv"
    rx.main(["--smoke", "--out", str(out)])
    rows = list(csv.DictReader(out.open()))
    assert rows
    assert set(rows[0]) == set(rx.COLUMNS)
    ok = [r for r in rows if r["status"] == "ok"]
    for col in ("value", "runtime_s", "peak_mem_kb", "reference", "ratio_to_ref", "lp_bound"):
        assert all(r[col] != "" for r in ok), col
    env = json.loads((tmp_path / "environment.json").read_text())
    assert "python" in env and "cpu_count" in env
