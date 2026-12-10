"""Shared fixtures: map files, worlds, solved product MDPs, and the course's tabular examples.

Expensive solves are session-scoped so each runs once per test session.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from formalship import Config, ProductMDP, World, map_patrols, solvers

MAPS = Path(__file__).resolve().parents[1] / "maps"


# ----------------------------------------------------------------------- maps
@pytest.fixture(scope="session")
def default_map() -> str:
    return (MAPS / "default_10x10.txt").read_text()


@pytest.fixture(scope="session")
def open_ports_map() -> str:
    return (MAPS / "open_ports_10x10.txt").read_text()


@pytest.fixture(scope="session")
def radar_map() -> str:
    return (MAPS / "pomcp_10x10.txt").read_text()


@pytest.fixture(scope="session")
def world(default_map) -> World:
    return World(Config(default_map))


@pytest.fixture(scope="session")
def patrol_world(default_map) -> World:
    return World(Config(default_map, patrols=map_patrols(default_map)))


# ----------------------------------------------------------- solved products
@dataclass
class Solved:
    mdp: ProductMDP
    F: np.ndarray
    at: solvers.Attractor
    ms: solvers.MaxSat


def _solve(world: World) -> Solved:
    mdp = ProductMDP(world)
    F = mdp.goal_mask()
    at = solvers.almost_sure_attractor(mdp, F)
    return Solved(mdp, F, at, solvers.maxsat(mdp, at.attr))


@pytest.fixture(scope="session")
def solved(world) -> Solved:
    """Default map, stationary enemies, 18-unit tank: the start is in Attr(F)."""
    return _solve(world)


@pytest.fixture(scope="session")
def solved_fuel15(default_map) -> Solved:
    """Default map with a 15-unit tank: the 6-move legs can't be guaranteed, so the start is
    outside Attr(F) and the MaxSat half of the switching policy is used."""
    return _solve(World(Config(default_map, max_fuel=15)))


# ------------------------------------------------- course tabular examples
@dataclass
class Tabular:
    """A small MDP written as {state: {action: {successor: probability}}}, in the solvers' format,
    with lookups by the lecture's state and action names."""
    table: dict
    cost: float = 1.0

    def __post_init__(self):
        self.states = list(self.table)
        self.actions = sorted({a for acts in self.table.values() for a in acts})
        self.idx = {s: i for i, s in enumerate(self.states)}
        self.n, self.A = len(self.states), len(self.actions)
        self.avail = np.zeros((self.A, self.n), dtype=bool)
        self.P = []
        for k, a in enumerate(self.actions):
            rows, cols, vals = [], [], []
            for s, acts in self.table.items():
                if a in acts:
                    self.avail[k, self.idx[s]] = True
                    for t, p in acts[a].items():
                        rows.append(self.idx[s]); cols.append(self.idx[t]); vals.append(p)
            self.P.append(sp.csr_matrix((vals, (rows, cols)), shape=(self.n, self.n)))
        self.C = np.where(self.avail, self.cost, 0.0)

    def mask(self, members) -> np.ndarray:
        m = np.zeros(self.n, dtype=bool)
        m[[self.idx[s] for s in members]] = True
        return m

    def act(self, name: str) -> int:
        return self.actions.index(name)


@dataclass
class Example:
    mdp: Tabular
    F: np.ndarray
    at: solvers.Attractor
    ms: solvers.MaxSat


def _example(table, target) -> Example:
    mdp = Tabular(table)
    F = mdp.mask(target)
    at = solvers.almost_sure_attractor(mdp, F)
    return Example(mdp, F, at, solvers.maxsat(mdp, at.attr))


# Lecture 14 (Lecture_MaxSat.pdf) worked example: target F = {g}, trap t.
LECTURE14 = {
    0: {"u": {1: 1.0}},
    1: {"safe": {"g": 1.0}},
    2: {"push": {"g": 0.3, "t": 0.1, 2: 0.6}, "retreat": {1: 0.4, "t": 0.3, 2: 0.3}},
    "g": {"stay": {"g": 1.0}},
    "t": {"stay": {"t": 1.0}},
}

# Lecture 13 (Lecture_AlmostSureReachability.pdf) "insight" chain: a advances w.p. 0.1 and never
# risks the trap 4; b advances w.p. 0.99 but falls into the trap w.p. 0.01. Goal 3.
LECTURE13_CHAIN = {s: {"a": {s + 1: 0.1, s: 0.9}, "b": {s + 1: 0.99, 4: 0.01}} for s in (0, 1, 2)}
LECTURE13_CHAIN |= {3: {"a": {3: 1.0}}, 4: {"a": {4: 1.0}}}


@pytest.fixture(scope="session")
def lecture14() -> Example:
    return _example(LECTURE14, ["g"])


@pytest.fixture(scope="session")
def lecture13_chain() -> Example:
    return _example(LECTURE13_CHAIN, [3])
