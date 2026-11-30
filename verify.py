"""Independent verification of every claim in the code and the write-ups.

    python verify.py          # prints PASS / FAIL for each claim, exits 1 on any FAIL
    python verify.py --quick  # fewer random instances (about 10 s)

The checks use oracles written here from scratch (a DP over CPU x RAM, a plain
fractional knapsack, itertools enumeration) and seeds the unit tests never
use, so a bug shared by a solver and its own unit test still shows up here.
"""
from __future__ import annotations

import itertools
import math
import random
import sys
import time

from knapsack import brute_force, branch_and_bound, local_search, solvers
from knapsack.bounds import lp_bound
from knapsack.generator import PRIORITIES, RELATIONSHIPS, generate, hand_made
from knapsack.greedy import solve_ratio, solve_scarcity
from knapsack.instance import Instance

QUICK = "--quick" in sys.argv
N_RANDOM = 120 if QUICK else 400
SEED0 = 50_000
results = []


def check(claim, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {claim}" + (f"  ({detail})" if detail else ""))


# ---------------------------------------------------------------- oracles
def oracle_dp(inst):
    """Independent exact DP: best[c][r] = max value using at most c CPU and r RAM."""
    best = [[0] * (inst.R + 1) for _ in range(inst.C + 1)]
    for v, c, r in zip(inst.values, inst.cpu, inst.ram):
        for cc in range(inst.C, c - 1, -1):
            row, prev = best[cc], best[cc - c]
            for rr in range(inst.R, r - 1, -1):
                if prev[rr - r] + v > row[rr]:
                    row[rr] = prev[rr - r] + v
    return best[inst.C][inst.R]


def oracle_fractional(values, weights, cap):
    """Plain fractional knapsack (sort by value per weight)."""
    items = sorted(range(len(values)), key=lambda i: -(values[i] / weights[i]) if weights[i] else -math.inf)
    total, left = 0.0, cap
    for i in items:
        if weights[i] <= left:
            total += values[i]; left -= weights[i]
        else:
            total += values[i] * left / weights[i]
            break
    return total


def fits(inst, S):
    return sum(inst.cpu[i] for i in S) <= inst.C and sum(inst.ram[i] for i in S) <= inst.R


def random_small(k, n_max=16, K=8):
    s = SEED0 + k
    return generate(3 + k % (n_max - 2), t=(0.25, 0.5, 0.75)[k % 3], priority=PRIORITIES[k % 4],
                    relationship=RELATIONSHIPS[k % 3], k_cpu=K, k_ram=K, seed=s)


SMALL = [random_small(k) for k in range(N_RANDOM)]
OPT = [oracle_dp(i) for i in SMALL]

print(f"\n== Exact solvers vs an independent DP ({N_RANDOM} instances, n <= 15) ==")
for name, solve in solvers.EXACT.items():
    bad = [i.name for i, o in zip(SMALL, OPT) if solve(i).value != o]
    check(f"{name} = optimum on every instance", not bad, f"{len(bad)} mismatches" if bad else "")

print("\n== Every solver returns a valid answer ==")
for name, solve in solvers.ALL.items():
    bad = 0
    for inst in SMALL:
        res = solve(inst)
        S = res.chosen
        ok = (len(set(S)) == len(S) and all(0 <= i < inst.n for i in S) and fits(inst, S)
              and res.value == sum(inst.values[i] for i in S))
        bad += not ok
    check(f"{name}: set fits both capacities and its value adds up", bad == 0, f"{bad} bad" if bad else "")

print("\n== Heuristics ==")
for name, solve in solvers.HEURISTIC.items():
    worse = sum(solve(i).value > o for i, o in zip(SMALL, OPT))
    check(f"{name} never beats the optimum", worse == 0)
ls_ok = sum(local_search.solve(i).value >= solve_ratio(i).info["greedy_value"] for i in SMALL)
check("local search >= the ratio-greedy set it starts from", ls_ok == len(SMALL))

not_local = 0
for inst in SMALL[:150] + [generate(60, priority=p, seed=SEED0 + 1) for p in PRIORITIES]:
    S = set(local_search.solve(inst).chosen)
    for k in set(range(inst.n)) - S:
        if fits(inst, S | {k}):
            not_local += 1
        for j in S:
            if inst.values[k] > inst.values[j] and fits(inst, (S - {j}) | {k}):
                not_local += 1
check("local search stops at a local optimum (no improving add or 1-for-1 swap left)", not_local == 0)
passes_ok = all(local_search.solve(i).info["passes"] <= sum(i.values) + 1 for i in SMALL)
check("local search passes <= sum of values + 1 (why it always stops)", passes_ok)

print("\n== Bounds (B7: why B&B's bound is valid) ==")
chain_bad = 0
for inst, opt in zip(SMALL, OPT):
    lp = lp_bound(inst)
    root = branch_and_bound.solve(inst).info["root_bound"]
    sw = [inst.R * c + inst.C * r for c, r in zip(inst.cpu, inst.ram)]
    one_d = min(oracle_fractional(inst.values, inst.cpu, inst.C),
                oracle_fractional(inst.values, inst.ram, inst.R),
                oracle_fractional(inst.values, sw, 2 * inst.C * inst.R))
    if not (opt <= lp + 1e-6 <= root + 2e-6) or abs(root - one_d) > 1e-6:
        chain_bad += 1
check("optimum <= LP bound <= B&B root bound, on every instance", chain_bad == 0, f"{chain_bad} bad" if chain_bad else "")
check("B&B root bound = min of the CPU, RAM and surrogate fractional bounds (independent code)", chain_bad == 0)
sur_valid = all(sum(inst.R * inst.cpu[i] + inst.C * inst.ram[i] for i in S) <= 2 * inst.C * inst.R
                for inst in SMALL[:60]
                for k in range(inst.n + 1) for S in itertools.combinations(range(inst.n), k)
                if inst.n <= 10 and fits(inst, S))
check("every set that fits CPU and RAM also fits the surrogate constraint", sur_valid)

print("\n== Node counts ==")
nodes_ok = all(branch_and_bound.solve(i).info["nodes"] <= 2 ** (i.n + 1) - 1 for i in SMALL)
check("B&B explores at most 2^(n+1) - 1 nodes", nodes_ok)
bf = brute_force.solve(generate(12, t=1.0, seed=SEED0))
check("brute force with everything fitting visits exactly 2^(n+1) - 1 nodes", bf.info["nodes"] == 2 ** 13 - 1,
      f"{bf.info['nodes']} nodes for n = 12")

print("\n== Hand-made instances and worked examples ==")
for (inst, opt, chosen), label in zip(hand_made(), ("H1", "H2", "H3")):
    brute = max(sum(inst.values[i] for i in S) for k in range(inst.n + 1)
                for S in itertools.combinations(range(inst.n), k) if fits(inst, S))
    check(f"{label}: stated optimum {opt} is correct", brute == opt == oracle_dp(inst))
h2 = hand_made()[1][0]
r = solve_ratio(h2)
check("B6: on H2 ratio greedy takes jobs 3 then 2 and gets 7", r.info["order"] == (3, 2) and r.value == 7)
check("B6: on H2 local search makes one swap and reaches 8", local_search.solve(h2).value == 8)
ex = Instance((5, 9, 8, 7), (1, 1, 6, 3), (4, 4, 6, 4), 6, 8)
check("R4 example: ratio greedy 14, scarcity greedy 16 = optimum",
      solve_ratio(ex).value == 14 and solve_scarcity(ex).value == 16 and oracle_dp(ex) == 16)

print("\n== Greedy quality table in R4 (n = 15, 30 per class) ==")
expected = {"uncorrelated": (0.978, 0.904, 0.984, 0.942), "weak": (0.951, 0.751, 0.973, 0.886),
            "strong": (0.966, 0.835, 0.968, 0.909), "inverse_strong": (0.980, 0.881, 0.981, 0.904)}
for pri, exp in expected.items():
    ga, gb = [], []
    for s in range(30):
        inst = generate(15, priority=pri, seed=s)
        o = oracle_dp(inst)
        ga.append(solve_ratio(inst).value / o); gb.append(solve_scarcity(inst).value / o)
    got = (sum(ga) / 30, min(ga), sum(gb) / 30, min(gb))
    check(f"{pri}: table numbers reproduce", all(abs(a - b) < 0.0006 for a, b in zip(got, exp)),
          " / ".join(f"{x:.3f}" for x in got))

print("\n== Reductions in B3 and B4, checked numerically ==")
rng = random.Random(SEED0)
red_bad = 0
for _ in range(60 if QUICK else 200):
    n = rng.randint(1, 9)
    a = [rng.randint(1, 15) for _ in range(n)]
    T = rng.randint(1, sum(a))
    subset_sum = any(sum(S) == T for k in range(n + 1) for S in itertools.combinations(a, k))
    # B3: v = w = a, W = V = T  ->  0-1 KP yes iff its optimum >= V
    kp_inst = Instance(tuple(a), tuple(a), tuple([0] * n), T, 0)   # 1D KP as 2D with zero RAM
    kp_yes = oracle_dp(kp_inst) >= T
    # B4: c = w, C = W, r = 1, R = n  ->  2DKP yes iff optimum >= V
    two_d = Instance(tuple(a), tuple(a), tuple([1] * n), T, n)
    two_d_yes = brute_force.solve(two_d).value >= T
    red_bad += not (subset_sum == kp_yes == two_d_yes)
check("Subset-Sum answer = constructed 0-1 KP answer = constructed 2DKP answer", red_bad == 0,
      f"{red_bad} disagreements" if red_bad else "")

print("\n== Pseudo-polynomial arithmetic in B5 ==")
coarse, fine = 16 * 64, 16_000 * 65_536
check("16 cores x 64 GB = 1,024 cells per job", coarse == 1024)
check("16,000 millicores x 65,536 MB ~ 1.05e9 cells per job", abs(fine - 1.05e9) / 1.05e9 < 0.01, f"{fine:,}")
check("about a million times more cells", 0.9e6 < fine / coarse < 1.1e6, f"{fine / coarse:,.0f}x")
bits = (math.log2(16_000) - math.log2(16), math.log2(65_536) - math.log2(64))
check("but each capacity only got about 10 bits longer", all(9.9 < b < 10.1 for b in bits),
      f"{bits[0]:.2f} and {bits[1]:.2f} bits")
check("n = 100 jobs -> about 1e11 cells", 0.9e11 < 100 * fine < 1.2e11, f"{100 * fine:.2e}")

print("\n== Generator ==")
check("same seed -> identical instance", generate(40, priority="strong", seed=7) == generate(40, priority="strong", seed=7))
big = generate(3000, t=0.5, seed=SEED0)
check("capacities follow C = floor(t * total CPU)", big.C == int(0.5 * sum(big.cpu)) and big.R == int(0.5 * sum(big.ram)))

print("\n== Timing sanity ==")
t0 = time.perf_counter(); solve_ratio(generate(5000, seed=1)); t_ratio = time.perf_counter() - t0
check("ratio greedy handles n = 5,000 in under a second", t_ratio < 1, f"{t_ratio * 1000:.0f} ms")

passed, total = sum(results), len(results)
print(f"\n{passed}/{total} checks passed")
sys.exit(0 if passed == total else 1)
