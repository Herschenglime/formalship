"""The belief MDP for one hidden patrolling enemy, solved by value iteration.

Everything else is known: the map, the mines, the still enemies, and the ship's cell, fuel and cargo.
So a state is (cell, fuel, cargo, b), where b holds the chance of the enemy being in each cell of its
patrol area. The belief update is Bayes' rule: predict with the enemy's movement, then correct with
the scan and with the fact that the ship was not captured.

The objective is to finish the mission. Finishing after t steps is worth discount**t and losing the
ship is worth 0. Nothing else is rewarded, so scanning has value only through what it changes.
Choices are limited to actions that keep the known part in Win(G ¬bad): the ship is never stranded,
overloaded or on a mine.

Beliefs are continuous, so values are stored on a regular grid and interpolated in between. The value
function is convex, so interpolation can only overestimate it: the computed value is an upper bound on
the best possible (Lovejoy, 1991).
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from ..common.world import World
from ..common.world import ACTIONS as MDP_ACTIONS
from ..mdp.product_mdp import FAIL, GOAL, ProductMDP
from ..mdp.solvers import invariance_region
from ..pomcp.model import SCAN, RadarConfig, patrol_routes

ACTIONS = (*MDP_ACTIONS, SCAN)


class BeliefGrid:
    """Every belief over k cells whose entries are multiples of 1/resolution."""

    def __init__(self, k: int, resolution: int):
        self.k, self.n = k, resolution
        points = [p for p in itertools.product(range(resolution + 1), repeat=k) if sum(p) == resolution]
        self.index = {p: i for i, p in enumerate(points)}
        self.points = np.array(points) / resolution

    def weights(self, b: np.ndarray) -> list[tuple[int, float]]:
        """The grid points around b, with weights that average to b (Freudenthal triangulation)."""
        x = self.n * np.cumsum(b[::-1])[::-1]
        x[0] = self.n
        vertex = np.floor(x + 1e-9)
        part = np.clip(x - vertex, 0, 1)
        order = np.argsort(-part[1:], kind="stable") + 1
        levels = [1.0, *part[order], 0.0]
        out = []
        for i in range(self.k):
            if i:
                vertex[order[i - 1]] += 1
            if (w := levels[i] - levels[i + 1]) > 1e-12:
                point = vertex - np.append(vertex[1:], 0)
                out.append((self.index[tuple(point.round().astype(int).tolist())], w))
        return out


class BeliefMDP:
    def __init__(self, world: World, radar: RadarConfig = RadarConfig(), resolution=8, discount=0.99):
        routes = patrol_routes(world)
        if len(routes) != 1:
            raise ValueError(f"the belief MDP handles exactly one patrolling enemy, not {len(routes)}")
        if radar.false_positive_prob:
            raise ValueError("the belief MDP assumes a radar without false positives")
        self.radar, self.discount, self.route = radar, discount, routes[0]
        self.cells = sorted(self.route)
        if any(world.captured(h, (c,)) for h in world.homes for c in self.cells):
            raise ValueError("the patrol area comes within capture range of home")
        self.move = np.array([[self.route[a].count(b) / len(self.route[a]) for b in self.cells] for a in self.cells])

        # The known part: the same world without the patrolling enemy.
        (i,) = world.cfg.patrols
        r, c = world.enemy_starts[i]
        rows = [list(row) for row in world.grid]
        rows[r][c] = "."
        self.known = World(replace(world.cfg, map_text="\n".join(map(" ".join, rows)), patrols={}))
        self.mdp = ProductMDP(self.known)
        self.index = {s[:3]: i for s, i in self.mdp.index.items()}
        self.grid = BeliefGrid(len(self.cells), resolution)
        self._build_actions()
        self._solve()

    # ---------------------------------------------------------------- belief update
    def _distances(self, position) -> np.ndarray:
        return np.abs(np.array(self.cells) - position).max(axis=1)

    def posteriors(self, b: np.ndarray, position, scanned: bool) -> list[tuple[float, np.ndarray, int | None]]:
        """[(probability, new belief, detected cell or None)] after one step that ends at `position`.
        The probabilities add up to the chance of not being captured."""
        away = self._distances(position)
        p = np.where(away <= self.known.cfg.capture_radius, 0.0, b @ self.move)
        out = []
        if scanned:
            seen = np.where(away <= self.radar.radius, p * self.radar.detection_prob, 0.0)
            out = [(seen[k], np.eye(len(p))[k], int(k)) for k in np.flatnonzero(seen > 1e-12)]
            p = p - seen
        if (total := p.sum()) > 1e-12:
            out.append((total, p / total, None))
        return out

    def _belief_operator(self, position, scanned: bool) -> sp.csr_matrix:
        """K with (K v)(b) = expected value after a step that ends at `position`, on the grid."""
        rows, cols, vals = [], [], []
        for i, b in enumerate(self.grid.points):
            for prob, after, _ in self.posteriors(b, position, scanned):
                for j, w in self.grid.weights(after):
                    rows.append(i)
                    cols.append(j)
                    vals.append(prob * w)
        n = len(self.grid.points)
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))

    # ---------------------------------------------------------------- the known part
    def _build_actions(self):
        """Transitions of the known part per action, and which actions keep it in Win(G ¬bad)."""
        m, w = self.mdp, self.known
        win, allowed = invariance_region(m, m.not_bad_mask())
        rows, cols = [], []
        for (position, fuel, cargo), i in self.index.items():
            after = w.cfg.max_fuel if position in w.refuel else fuel - self.radar.scan_cost
            j = self.index.get((position, after, cargo))
            if self.radar.enabled and j is not None and win[i] and win[j]:
                rows.append(i)
                cols.append(j)
        scan = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m.n, m.n))
        self.P = [sp.csr_matrix(P) for P in m.P] + [scan]
        self.allowed = np.vstack([allowed, np.asarray(scan.sum(axis=1)).ravel() > 0])

    def _solve(self, tol=1e-6, max_sweeps=20_000):
        states_at = defaultdict(list)
        for (position, _, _), i in self.index.items():
            states_at[position].append(i)
        operators, blocks = {}, []
        for position, states in states_at.items():
            away = self._distances(position)
            away[away <= self.known.cfg.capture_radius] = 0
            near = tuple(np.minimum(away, self.radar.radius + 1))
            if near not in operators:     # positions with the same view of the patrol area share one
                operators[near] = tuple(self._belief_operator(position, s) for s in (False, True))
            blocks.append((states, *operators[near]))
        V = np.zeros((self.mdp.n, len(self.grid.points)))
        V[GOAL] = 1.0
        for self.sweeps in range(1, max_sweeps + 1):
            plain, scanned = np.zeros_like(V), np.zeros_like(V)
            plain[GOAL] = scanned[GOAL] = 1.0
            for states, K, K_scan in blocks:
                plain[states] = (K @ V[states].T).T
                scanned[states] = (K_scan @ V[states].T).T
            self.Q = np.stack([np.where(ok[:, None], self.discount * (P @ (scanned if name == SCAN else plain)), -1.0)
                               for name, P, ok in zip(ACTIONS, self.P, self.allowed)])
            new = np.maximum(self.Q.max(axis=0), 0.0)
            new[GOAL], new[FAIL] = 1.0, 0.0
            change = np.abs(new - V).max()
            V = new
            if change < tol:
                break
        else:
            raise RuntimeError("value iteration did not converge")
        self.V = V

    # ---------------------------------------------------------------- policy
    def start_belief(self) -> np.ndarray:
        return np.full(len(self.cells), 1 / len(self.cells))

    def value(self, state, b: np.ndarray) -> float:
        """Upper bound on the best expected discount**(steps to finish) from (cell, fuel, cargo)."""
        return float(sum(w * self.V[self.index[state], j] for j, w in self.grid.weights(b)))

    def action(self, state, b: np.ndarray) -> str:
        i = self.index[state]
        return ACTIONS[int(np.argmax(sum(w * self.Q[:, i, j] for j, w in self.grid.weights(b))))]
