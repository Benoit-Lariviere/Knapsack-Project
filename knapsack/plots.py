"""Figures and tables from results.csv (tasks P1-P9).

    python -m knapsack.plots results/results.csv [more.csv ...] --out figures/

Writes PNG figures (for the report and slides) and Markdown/CSV tables:

  fig1_e1_runtime.png     runtime vs n, every algorithm, log scale          (P2)
  fig2_e1_nodes.png       nodes explored vs the 2^(n+1)-1 worst case        (P3)
  fig3_e2_scaling.png     runtime vs n up to 5,000, log-log                 (E2)
  fig4_e3_dp_table.png    DP table cells needed vs K, and DP runtime if run (P4)
  fig5_e4_quality.png     heuristic quality vs tightness                    (P5)
  fig6_e5_heatmaps.png    B&B nodes and greedy quality by class             (P6)
  tables.md               summary tables, mean +/- std, growth fits         (P8, P9)
  summary.csv             every (experiment, setting, algorithm) aggregate  (P8)

Missing experiments or algorithms are skipped, so this runs on partial results.
Colors are fixed per algorithm (never by rank) and every line also has a
direct label and its own marker shape, so the figures work in grayscale print.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from . import experiments  # noqa: E402

# Fixed identity: algorithm -> (label, color, marker). Validated categorical order.
STYLE = {
    "brute_force":      ("Brute force",        "#257de0", "o"),
    "dp":               ("Dynamic programming", "#f47230", "s"),
    "branch_and_bound": ("Branch and bound",   "#00b894", "D"),
    "greedy_ratio":     ("Ratio greedy",       "#f2a600", "^"),
    "greedy_scarcity":  ("Scarcity greedy",    "#ee7fac", "v"),
    "local_search":     ("Local search",       "#008a17", "P"),
}
ORDER = list(STYLE)
HEURISTICS = ["greedy_ratio", "greedy_scarcity", "local_search"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": REF,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


# ---------------------------------------------------------------- data
def load(paths):
    rows = []

    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))

    for r in rows:
        for k in ("n", "k_cpu", "C", "R"):
            r[k] = int(r[k])

        r["t"] = float(r["t"])

        for k in (
            "value",
            "runtime_s",
            "nodes",
            "ratio_to_ref",
            "peak_mem_kb",
            "needed_cells",
            "states",
            "table_cells"
        ):
            r[k] = (
                float(r[k])
                if r.get(k) not in (None, "")
                else None
            )

    return rows


def setting_key(exp, r):
    return {"E1": r["n"], "E2": r["n"], "E3": r["k_cpu"], "E4": r["t"],
            "E5": (r["priority"], r["relationship"])}[exp]


def group(rows, exp, field, status=("ok",)):
    """{algorithm: {setting: [values]}} for one experiment."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["experiment"] == exp and r["status"] in status and r[field] is not None:
            out[r["algorithm"]][setting_key(exp, r)].append(r[field])
    return out


def mean_sd(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


# ---------------------------------------------------------------- drawing helpers
def line(ax, algo, xs, ys, label_end=True):
    label, color, marker = STYLE.get(algo, (algo, TEXT2, "o"))
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.2, label=label, zorder=3)
    if label_end and xs:
        if not hasattr(ax, "_end_labels"):
            ax._end_labels = []
        ax._end_labels.append((label, xs[-1], ys[-1]))


def place_end_labels(ax, gap_pt=11):
    """Direct labels at line ends, nudged apart vertically so none overlap."""
    items = getattr(ax, "_end_labels", [])
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    px_per_pt = fig.dpi / 72
    pts = sorted(((to_px((x, y))[1], label, x, y) for label, x, y in items))
    placed = []
    for ypx, label, x, y in pts:
        if placed and ypx - placed[-1] < gap_pt * px_per_pt:
            ypx = placed[-1] + gap_pt * px_per_pt
        placed.append(ypx)
        dy_pt = (ypx - to_px((x, y))[1]) / px_per_pt
        ax.annotate(label, (x, y), xytext=(7, dy_pt), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)


def finish(fig, ax, path, title, subtitle, xlabel, ylabel, legend=True):
    place_end_labels(ax)
    ax.set_title(title, color=TEXT, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT2, va="bottom")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    if legend and len(ax.get_lines()) >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def medians(g, algo):
    pts = sorted(g[algo].items())
    return [k for k, _ in pts], [st.median(v) for _, v in pts]


# ---------------------------------------------------------------- figures
def fig_e1_runtime(rows, out):
    g = group(rows, "E1", "runtime_s")
    if not g:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for algo in ORDER:
        if algo in g:
            xs, ys = medians(g, algo)
            line(ax, algo, xs, [max(y, 1e-6) for y in ys])
    ax.set_yscale("log")
    ax.set_xlim(right=max(r["n"] for r in rows if r["experiment"] == "E1") * 1.25)
    return finish(fig, ax, out / "fig1_e1_runtime.png", "Brute force doubles with every job; the heuristics stay near zero",
                  "E1: median runtime per instance, n = 5 to 25 (log scale)", "Number of jobs n", "Runtime (s)")


def fig_e1_nodes(rows, out):
    g = group(rows, "E1", "nodes")
    if not g:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ns = sorted({k for a in g.values() for k in a})
    ax.plot(ns, [2 ** (n + 1) - 1 for n in ns], color=REF, lw=1.5, ls="--", zorder=2)
    ax.annotate("Worst case 2^(n+1) − 1", (ns[-1], 2 ** (ns[-1] + 1)), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT2)
    for algo in ("brute_force", "branch_and_bound"):
        if algo in g:
            xs, ys = medians(g, algo)
            line(ax, algo, xs, ys)
    ax.set_yscale("log")
    ax.set_xlim(right=ns[-1] * 1.35)
    return finish(fig, ax, out / "fig2_e1_nodes.png", "Pruning keeps branch and bound far below 2ⁿ",
                  "E1: median search-tree nodes explored (log scale)", "Number of jobs n", "Nodes explored")


def fig_e2_scaling(rows, out):
    g = group(rows, "E2", "runtime_s", status=("ok", "timeout"))
    if not g:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for algo in ORDER:
        if algo in g and algo != "brute_force":
            xs, ys = medians(g, algo)
            line(ax, algo, xs, [max(y, 1e-6) for y in ys])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(right=max(r["n"] for r in rows if r["experiment"] == "E2") * 3)
    limits = [r["runtime_s"] for r in rows if r["experiment"] == "E2" and r["status"] == "timeout"]
    sub = "E2: median runtime, n = 50 to 5,000 (log-log)"
    if limits:
        lim = min(limits)
        ax.axhline(lim, color=REF, ls="--", lw=1.2, zorder=1)
        ax.annotate(f"Time limit ({lim:.0f} s): runs here did not finish", (ax.get_xlim()[0], lim),
                    xytext=(4, -6), textcoords="offset points", va="top", fontsize=9, color=TEXT2)
        sub += "; timed-out runs count at the limit"
    return finish(fig, ax, out / "fig3_e2_scaling.png", "Only the heuristics scale to thousands of jobs",
                  sub, "Number of jobs n", "Runtime (s)")


def human(x):
    for div, suf in ((1e9, " billion"), (1e6, " million"), (1e3, " thousand")):
        if x >= div:
            return f"{x / div:.3g}{suf}"
    return f"{x:.0f}"


def fig_e3_dp(rows, out):
    e3 = [
        r for r in rows
        if r["experiment"] == "E3"
    ]

    if not e3:
        return None

    cells = defaultdict(list)
    seen = set()

    # Calculate theoretical non-base states.
    for r in e3:
        if r["instance"] not in seen:
            seen.add(r["instance"])

            theoretical = (
                r["n"] * (r["C"] + 1) * (r["R"] + 1)
            )

            cells[r["k_cpu"]].append(theoretical)

    ks = sorted(cells)

    # Actual memoized states from successful DP runs.
    states = group(rows, "E3", "states")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    theoretical_medians = [
        st.median(cells[k]) for k in ks
    ]

    ax.plot(
        ks,
        theoretical_medians,
        color=STYLE["dp"][1],
        marker="s",
        lw=2,
        label="Theoretical states"
    )

    if "dp" in states:
        xs, ys = medians(states, "dp")

        ax.plot(
            xs,
            ys,
            color="#257de0",
            marker="o",
            lw=2,
            label="Memoized states (successful runs)"
        )

    ax.axhline(
        1_000_000,
        color=REF,
        ls="--",
        lw=1.5,
        label="Memoization state limit"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()

    return finish(
        fig,
        ax,
        out / "fig4_e3_dp_table.png",
        "Theoretical and actual DP state space",
        "E3: 30 jobs with increasing resource magnitudes",
        "Demand range K (CPU and RAM)",
        "Number of states (log scale)"
    )

def fig_e4_quality(rows, out):
    g = group(rows, "E4", "ratio_to_ref")
    if not any(a in g for a in HEURISTICS):
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for algo in HEURISTICS:
        if algo in g:
            pts = sorted(g[algo].items())
            line(ax, algo, [k for k, _ in pts], [100 * st.mean(v) for _, v in pts])
    ax.set_xlim(right=1.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:.1f}%"))
    return finish(fig, ax, out / "fig5_e4_quality.png", "Heuristics are weakest when the server is tight",
                  "E4: mean value as a % of the optimum (or LP bound), n = 100", "Tightness t (capacity / total demand)",
                  "Value vs optimum")


def fig_e5_heatmaps(rows, out):
    nodes = group(rows, "E5", "nodes", status=("ok", "timeout"))
    qual = group(rows, "E5", "ratio_to_ref")
    if "branch_and_bound" not in nodes and "greedy_ratio" not in qual:
        return None
    pris, rels = experiments.PRIORITIES, experiments.RELATIONSHIPS
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = [(axes[0], nodes.get("branch_and_bound", {}), st.median, True, "Branch and bound: median nodes", "{:,.0f}"),
              (axes[1], qual.get("greedy_ratio", {}), lambda v: 100 * st.mean(v), False,
               "Ratio greedy: mean % of optimum", "{:.1f}%")]
    for ax, data, agg, log, title, fmt in panels:
        grid = [[agg(data[(p, r)]) if data.get((p, r)) else math.nan for r in rels] for p in pris]
        vals = [x for row in grid for x in row if not math.isnan(x)]
        if not vals:
            ax.set_visible(False)
            continue
        norm = LogNorm(max(min(vals), 1), max(vals)) if log else None
        cmap = BLUES if log else BLUES.reversed()  # darker = harder in both panels
        im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if not math.isnan(x):
                    rgba = im.cmap(im.norm(x))
                    dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.55
                    ax.text(j, i, fmt.format(x), ha="center", va="center", fontsize=9,
                            color="white" if dark else TEXT)
        ax.set_xticks(range(len(rels)), [r.capitalize() for r in rels])
        ax.set_yticks(range(len(pris)), [p.replace("_", " ").capitalize() for p in pris])
        ax.set_xlabel("CPU–RAM relationship"); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, color=TEXT, fontsize=11)
        ax.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.text(0.01, 0.985, "Instance class matters: darker = harder", fontsize=12, fontweight="bold",
             color=TEXT, va="top")
    fig.text(0.01, 0.915, "E5: n = 50, 4 priority classes × 3 CPU–RAM relationships", fontsize=9,
             color=TEXT2, va="top")
    path = out / "fig6_e5_heatmaps.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- tables
def fmt_time(s):
    if s is None:
        return "–"
    return f"{s * 1e3:.2f} ms" if s < 1 else f"{s:.2f} s"


def tables(rows, out):
    lines = ["# Results tables", "",
             "Generated by `python -m knapsack.plots`. Runtimes are medians; quality is the mean",
             "value as a % of the reference (the proven optimum, or the LP bound when no exact",
             "solver finished). A runtime is the median of the runs that finished; \"(k/N timed out)\"",
             "means k of the N runs hit the time limit and are not in the median.", ""]
    summary = []
    for exp in ("E1", "E2", "E3", "E4", "E5"):
        er = [r for r in rows if r["experiment"] == exp]
        if not er:
            continue
        algos = [a for a in ORDER if any(r["algorithm"] == a for r in er)]
        present = {setting_key(exp, r) for r in er}
        if exp == "E5":  # keep the class order of the generator, not alphabetical
            settings = [(p, q) for p in experiments.PRIORITIES for q in experiments.RELATIONSHIPS if (p, q) in present]
        else:
            settings = sorted(present)
        per = defaultdict(lambda: defaultdict(int))  # (algo, setting) -> status counts
        for r in er:
            per[(r["algorithm"], setting_key(exp, r))][r["status"]] += 1
        rt = group(rows, exp, "runtime_s")
        q = group(rows, exp, "ratio_to_ref")
        statuses = defaultdict(lambda: defaultdict(int))
        for r in er:
            statuses[r["algorithm"]][r["status"]] += 1
        head = {"E1": "n", "E2": "n", "E3": "K", "E4": "t", "E5": "class / relationship"}[exp]
        lines += [f"## {exp}: median runtime", "", f"| {head} | " + " | ".join(STYLE[a][0] for a in algos) + " |",
                  "|---|" + "---|" * len(algos)]
        for s in settings:
            label = f"{s[0]} / {s[1]}" if isinstance(s, tuple) else str(s)
            cells = []
            for a in algos:
                c = per[(a, s)]
                total = sum(c.values())
                if c.get("skipped") == total:
                    cells.append("skipped")
                    continue
                cell = fmt_time(st.median(rt[a][s])) if rt[a].get(s) else "–"
                bad = total - c.get("ok", 0) - c.get("skipped", 0)
                if bad:
                    cell += f" ({bad}/{total} timed out)" if c.get("timeout") == bad else f" ({bad}/{total} not ok)"
                cells.append(cell)
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
            for a in algos:
                rv, qv = rt[a].get(s, []), q[a].get(s, [])
                summary.append({"experiment": exp, "setting": label, "algorithm": a, "runs_ok": len(rv),
                                "runtime_mean_s": mean_sd(rv)[0] if rv else "", "runtime_sd_s": mean_sd(rv)[1] if rv else "",
                                "quality_mean": mean_sd(qv)[0] if qv else "", "quality_sd": mean_sd(qv)[1] if qv else ""})
        heur = [a for a in algos if a in HEURISTICS]
        if heur:
            lines += ["", f"## {exp}: quality (% of reference, mean ± std)", "",
                      f"| {head} | " + " | ".join(STYLE[a][0] for a in heur) + " |", "|---|" + "---|" * len(heur)]
            for s in settings:
                label = f"{s[0]} / {s[1]}" if isinstance(s, tuple) else str(s)
                cells = []
                for a in heur:
                    v = q[a].get(s)
                    cells.append(f"{100 * mean_sd(v)[0]:.1f} ± {100 * mean_sd(v)[1]:.1f}" if v else "n/a")
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += ["", "Run status counts: " + "; ".join(
            f"{STYLE[a][0]}: " + ", ".join(f"{k} {v}" for k, v in sorted(statuses[a].items())) for a in algos), ""]

    # P9: measured growth vs theory (E1)
    fits = []
    for algo, field in (("brute_force", "nodes"), ("branch_and_bound", "nodes"), ("brute_force", "runtime_s")):
        g = group(rows, "E1", field).get(algo, {})
        pts = [(n, math.log2(st.median(v))) for n, v in sorted(g.items()) if v and st.median(v) > 0]
        if len(pts) >= 3:
            xs, ys = zip(*pts)
            mx, my = st.mean(xs), st.mean(ys)
            slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
            fits.append((STYLE[algo][0], field, slope, 2 ** slope))
    if fits:
        lines += ["## Measured growth vs theory (E1)", "",
                  "Slope of log₂(median) against n. Theory for brute force: 1 (doubling per extra job).", "",
                  "| Algorithm | Measure | log₂ slope per job | Growth factor per extra job |", "|---|---|---|---|"]
        lines += [f"| {a} | {f} | {s:.2f} | ×{g:.2f} |" for a, f, s, g in fits]
        lines.append("")
        (out / "tables.md").write_text(
            "\n".join(lines),
            encoding="utf-8"
        )
    if summary:
        with (out / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader(); w.writerows(summary)
    return out / "tables.md"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Figures and tables from benchmark results"
    )

    ap.add_argument(
        "--runtime",
        nargs="+",
        required=True,
        help="Runtime benchmark CSV files"
    )

    ap.add_argument(
        "--memory",
        nargs="+",
        required=True,
        help="Memory benchmark CSV files"
    )

    ap.add_argument("--out", default="figures")

    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    runtime_rows = load(a.runtime)
    memory_rows = load(a.memory)

    print(f"Runtime records loaded: {len(runtime_rows)}")
    print(f"Memory records loaded: {len(memory_rows)}")

    made = [
        f(runtime_rows, out)
        for f in (
            fig_e1_runtime,
            fig_e1_nodes,
            fig_e2_scaling,
            fig_e3_dp,
            fig_e4_quality,
            fig_e5_heatmaps,
            tables
        )
    ]

    for p in made:
        if p:
            print(f"wrote {p}")

    return [p for p in made if p]


if __name__ == "__main__":
    main()
