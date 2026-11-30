"""Workload generator (tasks C1-C5).

Creates reproducible 2D knapsack instances that model jobs on a server:
each job needs some CPU and some RAM and has a priority (value).

Instance classes follow the literature:
  * priority classes from Pisinger (uncorrelated, weakly / strongly / inverse
    strongly correlated),
  * capacity tightness t from Chu & Beasley (C = t * total CPU demand),
  * plus a CPU-RAM relationship (independent / positive / negative) that is
    specific to our server scenario.

Runtime: O(n) per instance.
"""
from __future__ import annotations

import random

from .instance import Instance

RELATIONSHIPS = ("independent", "positive", "negative")
PRIORITIES = ("uncorrelated", "weak", "strong", "inverse_strong")
VALUE_MAX = 100


def generate(n: int, *, t: float = 0.5, relationship: str = "independent",
             priority: str = "uncorrelated", k_cpu: int = 16, k_ram: int = 64,
             seed: int = 0) -> Instance:
    """Generate one instance with n jobs.

    n            number of jobs (>= 1)
    t            tightness in (0, 1]: capacities are t * total demand
    relationship how RAM relates to CPU: independent, positive, negative
    priority     how value relates to job size (see module docstring)
    k_cpu, k_ram max CPU / RAM demand of a single job (>= 1)
    seed         same seed -> identical instance
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if not (0 < t <= 1):
        raise ValueError("t must be in (0, 1]")
    if relationship not in RELATIONSHIPS:
        raise ValueError(f"relationship must be one of {RELATIONSHIPS}")
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {PRIORITIES}")
    if k_cpu < 1 or k_ram < 1:
        raise ValueError("k_cpu and k_ram must be >= 1")

    rng = random.Random(seed)

    # C1: CPU and RAM demands
    cpu = [rng.randint(1, k_cpu) for _ in range(n)]
    ram = [_ram_for(c, relationship, k_cpu, k_ram, rng) for c in cpu]

    # C2: capacities from tightness
    C = max(1, int(t * sum(cpu)))
    R = max(1, int(t * sum(ram)))

    # C3: priorities
    values = _values_for(cpu, ram, C, R, priority, rng)

    k_part = "" if (k_cpu, k_ram) == (16, 64) else f"-k{k_cpu}x{k_ram}"
    name = f"{priority}-{relationship}-t{t:.2f}-n{n}{k_part}-s{seed}"
    return Instance(tuple(values), tuple(cpu), tuple(ram), C, R, name, seed)


def _ram_for(c: int, relationship: str, k_cpu: int, k_ram: int,
             rng: random.Random) -> int:
    if relationship == "independent":
        return rng.randint(1, k_ram)
    frac = (c - 1) / (k_cpu - 1) if k_cpu > 1 else 0.5
    if relationship == "negative":
        frac = 1 - frac
    target = 1 + frac * (k_ram - 1)
    noise = rng.uniform(-0.1, 0.1) * k_ram
    return min(k_ram, max(1, round(target + noise)))


def _values_for(cpu, ram, C, R, priority, rng):
    n = len(cpu)
    if priority == "uncorrelated":
        return [rng.randint(1, VALUE_MAX) for _ in range(n)]

    # size of each job relative to the server, scaled to [1, VALUE_MAX]
    s = [cpu[i] / C + ram[i] / R for i in range(n)]
    lo, hi = min(s), max(s)
    span = hi - lo
    scaled = [1 + (VALUE_MAX - 1) * ((x - lo) / span if span else 0.5) for x in s]

    if priority == "weak":
        return [max(1, round(x + rng.uniform(-10, 10))) for x in scaled]
    if priority == "strong":
        return [round(x) + 10 for x in scaled]
    # inverse_strong: Pisinger's inverse class (value slightly below size)
    return [max(1, round(x) - 10) for x in scaled]


def generate_set(sizes, *, tightness=(0.25, 0.5, 0.75),
                 relationships=RELATIONSHIPS, priorities=PRIORITIES,
                 seeds=range(5), **kwargs) -> list[Instance]:
    """C4: the full grid of instance classes, for the experiments."""
    return [generate(n, t=t, relationship=r, priority=p, seed=s, **kwargs)
            for n in sizes for t in tightness for r in relationships
            for p in priorities for s in seeds]


# C5: tiny instances whose optimum is worked out by hand.
# Each entry: (instance, optimal value, one optimal set)
def hand_made() -> list[tuple[Instance, int, tuple[int, ...]]]:
    # H1: the best-value job alone (10) loses to two smaller jobs (12 + 10 = 22).
    #     jobs:    0        1        2
    #     value   10       12       10
    #     cpu      5        3        2      C = 5
    #     ram      5        2        3      R = 5
    h1 = Instance((10, 12, 10), (5, 3, 2), (5, 2, 3), 5, 5, "H1", None)

    # H2: CPU fits everything; RAM is the bottleneck.
    #     value    6        5        4        3
    #     cpu      1        1        1        1     C = 10
    #     ram      4        3        2        1     R = 4
    #     {1,3}: ram 3+1 = 4 -> 5+3 = 8;  {2,3}: ram 3 -> 7;  {0}: 6;  {1,2}: ram 5 too big.
    #     So the optimum is 8 with {1, 3}. Ratio greedy picks job 3 first (best
    #     value per RAM), then 2, giving only 7: a useful greedy test later.
    h2 = Instance((6, 5, 4, 3), (1, 1, 1, 1), (4, 3, 2, 1), 10, 4, "H2", None)

    # H3: no job fits (every job needs more CPU than the server has) -> 0.
    h3 = Instance((7, 9), (4, 6), (1, 1), 3, 10, "H3", None)

    return [(h1, 22, (1, 2)), (h2, 8, (1, 3)), (h3, 0, ())]
