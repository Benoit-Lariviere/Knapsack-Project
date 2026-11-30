"""Instance sets for experiments E1-E5 (feeds tasks F1 and G1-G5).

Every experiment fixes the settings it is not studying to the defaults below,
and uses 20 seeds per setting. Seeds are offset per experiment (E1 uses
1000-1019, E2 2000-2019, ...) so no two experiments share an instance by
accident, and any row of results.csv can be regenerated from its name.

    from knapsack.experiments import instances
    for inst in instances("E1"):
        ...

Or save them all to JSON:  python -m knapsack.experiments out_dir/
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from .generator import PRIORITIES, RELATIONSHIPS, generate
from .instance import Instance

SEEDS = 20
DEFAULTS = dict(t=0.5, relationship="independent", priority="weak", k_cpu=16, k_ram=64)

# What each experiment varies. Each entry is a list of generate() keyword sets.
SETTINGS: dict[str, list[dict]] = {
    # E1: exponential growth of brute force / B&B; small enough for brute force
    "E1": [dict(n=n) for n in (5, 10, 15, 20, 25)],
    # E2: scaling of the polynomial-time algorithms (Derek, G2)
    "E2": [dict(n=n) for n in (50, 100, 500, 1000, 5000)],
    # E3: pseudo-polynomial DP: same n, demand range K grows (so C and R grow)
    "E3": [dict(n=30, k_cpu=K, k_ram=K) for K in (10, 100, 1000)],
    # E4: tightness sweep
    "E4": [dict(n=100, t=round(0.1 * k, 2)) for k in range(1, 10)],
    # E5: every priority class x CPU-RAM relationship
    "E5": [dict(n=50, priority=p, relationship=r)
           for p in PRIORITIES for r in RELATIONSHIPS],
}


def instances(experiment: str, seeds: int = SEEDS) -> list[Instance]:
    """All instances for one experiment, in a fixed order."""
    if experiment not in SETTINGS:
        raise ValueError(f"unknown experiment {experiment!r}; use one of {list(SETTINGS)}")
    base = 1000 * int(experiment[1:])
    out = []
    for setting in SETTINGS[experiment]:
        kwargs = {**DEFAULTS, **setting}
        n = kwargs.pop("n")
        for s in range(seeds):
            out.append(generate(n, seed=base + s, **kwargs))
    return out


def to_dict(inst: Instance) -> dict:
    d = asdict(inst)
    for key in ("values", "cpu", "ram"):
        d[key] = list(d[key])
    return d


def from_dict(d: dict) -> Instance:
    return Instance(tuple(d["values"]), tuple(d["cpu"]), tuple(d["ram"]),
                    d["C"], d["R"], d.get("name", ""), d.get("seed"))


def save(experiment: str, out_dir: str | Path) -> Path:
    """Write one experiment's instances to <out_dir>/<experiment>.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{experiment}.json"
    path.write_text(json.dumps([to_dict(i) for i in instances(experiment)]))
    return path


def load(path: str | Path) -> list[Instance]:
    return [from_dict(d) for d in json.loads(Path(path).read_text())]


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "instances"
    for exp in SETTINGS:
        p = save(exp, target)
        print(f"{exp}: {len(instances(exp))} instances -> {p}")
