"""The figures and tables build from a (smoke) results file. Run with:  pytest -q"""
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

from knapsack import plots, run_experiments  # noqa: E402


def test_figures_and_tables_from_smoke_run(tmp_path):
    results = tmp_path / "results.csv"
    run_experiments.main(["--smoke", "--out", str(results)])
    made = plots.main([str(results), "--out", str(tmp_path / "figures")])
    names = {p.name for p in made}
    assert {"fig1_e1_runtime.png", "fig2_e1_nodes.png", "fig4_e3_dp_table.png",
            "fig5_e4_quality.png", "fig6_e5_heatmaps.png", "tables.md"} <= names
    for p in made:
        assert p.stat().st_size > 1000
    text = (tmp_path / "figures" / "tables.md").read_text()
    assert "## E1: median runtime" in text and "Brute force" in text


def test_partial_results_do_not_crash(tmp_path):
    results = tmp_path / "r.csv"
    run_experiments.main(["E1", "--seeds", "1", "--time-limit", "2", "--out", str(results),
                          "--algorithms", "greedy_ratio"])
    made = plots.main([str(results), "--out", str(tmp_path / "f")])
    assert any(p.name == "tables.md" for p in made)
