"""Shared types for the 2D (CPU + RAM) 0-1 knapsack project.

Every algorithm module exposes:
    solve(inst: Instance, time_limit: float = 60.0) -> Result
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


class InputTooLarge(ValueError):
    """A solver refuses an input it cannot handle in reasonable time or memory
    (brute force with n > 25). The harness records these rows as "skipped"."""


@dataclass(frozen=True)
class Instance:
    """One workload: n jobs and a server with CPU capacity C and RAM capacity R.

    values[i], cpu[i] and ram[i] describe job i. All entries are positive integers.
    """
    values: tuple[int, ...]
    cpu: tuple[int, ...]
    ram: tuple[int, ...]
    C: int
    R: int
    name: str = ""
    seed: int | None = None

    def __post_init__(self) -> None:
        n = len(self.values)
        if not (len(self.cpu) == len(self.ram) == n):
            raise ValueError("values, cpu and ram must have the same length")
        if self.C < 0 or self.R < 0:
            raise ValueError("capacities must be non-negative")
        for seq in (self.values, self.cpu, self.ram):
            if any((not isinstance(x, int)) or x < 0 for x in seq):
                raise ValueError("values, cpu and ram must be non-negative integers")

    @property
    def n(self) -> int:
        return len(self.values)


@dataclass
class Result:
    """What every solver returns. `chosen` is a sorted tuple of job indices."""
    value: int
    chosen: tuple[int, ...]
    optimal: bool
    runtime_s: float = 0.0
    info: dict = field(default_factory=dict)


def is_feasible(inst: Instance, chosen: Iterable[int]) -> bool:
    """True if the jobs fit in both capacities and no index is repeated. O(k)."""
    chosen = list(chosen)
    if len(set(chosen)) != len(chosen):
        return False
    if any(i < 0 or i >= inst.n for i in chosen):
        return False
    return (sum(inst.cpu[i] for i in chosen) <= inst.C
            and sum(inst.ram[i] for i in chosen) <= inst.R)


def total_value(inst: Instance, chosen: Iterable[int]) -> int:
    """Sum of the chosen jobs' values. O(k)."""
    return sum(inst.values[i] for i in chosen)
