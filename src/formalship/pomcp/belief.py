"""What the planner believes about the hidden threats. Every part is exact, not a particle filter.

**Patrolling enemies.** The ship knows each patrol area. One Bayes filter per enemy holds the chance
of every position in it: predict with the enemy's movement, then correct with what was seen.

**Mines and still enemies** can be anywhere else. Every layout starts equally likely, and each piece
of evidence is about one cell at a time:

- a scan that covers a cell multiplies the weight of a threat there by (probability of the report
  if it is there) / (probability if it is not);
- a detection is certain when the radar has no false positives;
- surviving in a cell rules out a mine there and any enemy within capture range.

The probability of a layout is then proportional to the product of its cells' weights, and layouts
are drawn from exactly that distribution.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..common.world import Cell, World
from .model import Observation, RadarConfig, Route, Threats, threat_cells


class _Kind:
    """The weights of one kind of threat (mines or enemies), by cell index."""

    def __init__(self, n_cells: int, count: int):
        self.weight, self.sure, self.count = np.ones(n_cells), set(), count

    def report(self, i: int, hit: bool, radar: RadarConfig):
        pd, pf = radar.detection_prob, radar.false_positive_prob
        if hit and pf == 0:
            self.sure.add(i)
        elif i not in self.sure:
            self.weight[i] *= pd / pf if hit else (1 - pd) / max(1 - pf, 1e-12)

    def draw(self, n: int, rng, banned=()) -> np.ndarray:
        """(n, count) cell indices. Each row is a set of distinct cells containing the certain
        ones, with probability proportional to the product of its weights.

        Cells are visited in order. ways[i, k] is the total weight of choosing k more cells from
        i onward, so cell i is taken with probability weight[i] * ways[i+1, k-1] / ways[i, k]."""
        sure = sorted(self.sure)
        w = self.weight.copy()
        w[sure + list(banned)] = 0
        k = self.count - len(sure)
        ways = np.zeros((len(w) + 1, k + 1))
        ways[:, 0] = 1
        for i in range(len(w) - 1, -1, -1):
            ways[i, 1:] = ways[i + 1, 1:] + w[i] * ways[i + 1, :-1]
        if ways[0, k] <= 0:
            raise RuntimeError("the evidence rules out every layout")
        out = np.empty((n, self.count), dtype=int)
        out[:, :len(sure)] = sure
        left = np.full(n, k)
        for i in np.flatnonzero(w):
            take = (left > 0) & (rng.random(n) * ways[i, left] < w[i] * ways[i + 1, left - 1])
            out[take, self.count - left[take]] = i
            left[take] -= 1
        return out


class Belief:
    """`world` is the public map. The planner knows how many mines and enemies there are."""

    def __init__(self, world: World, n_mines: int, n_enemies: int, size: int, radar: RadarConfig, rng,
                 routes: tuple[Route, ...] = ()):
        self.world, self.size, self.radar, self.rng = world, size, radar, rng
        self.cells, self.routes = threat_cells(world, routes), routes
        self.index = {c: i for i, c in enumerate(self.cells)}
        self.mines, self.enemies = _Kind(len(self.cells), n_mines), _Kind(len(self.cells), n_enemies)
        self.patrols = [dict.fromkeys(route, 1 / len(route)) for route in routes]
        self._particles: list[Threats] | None = None

    def predict(self):
        """The patrolling enemies make one move."""
        for i, (route, chance) in enumerate(zip(self.routes, self.patrols)):
            after = Counter()
            for cell, p in chance.items():
                for nxt in route[cell]:
                    after[nxt] += p / len(route[cell])
            self.patrols[i] = dict(after)
        self._particles = None

    def _correct(self, likelihood):
        """Bayes' rule for every patrolling enemy, given the likelihood of each position."""
        for i, chance in enumerate(self.patrols):
            weight = {c: p * likelihood(c) for c, p in chance.items()}
            total = sum(weight.values())
            if total <= 0:
                raise RuntimeError("the evidence rules out every position of a patrol")
            self.patrols[i] = {c: w / total for c, w in weight.items() if w > 0}

    def add_visit(self, position: Cell):
        """The ship is at `position` and the mission goes on."""
        for i, c in enumerate(self.cells):
            if c == position:
                self.mines.weight[i] = 0
            if self.world.captured(position, (c,)):
                self.enemies.weight[i] = 0
        self._correct(lambda c: not self.world.captured(position, (c,)))
        self._particles = None

    def reveal_still(self, threats: Threats):
        """The planner is told where the mines and still enemies are."""
        self.mines.sure = {self.index[c] for c in threats.mines}
        self.enemies.sure = {self.index[c] for c in threats.enemies}
        self._particles = None

    def reveal_patrols(self, threats: Threats):
        """The planner is told where the patrolling enemies are right now."""
        self.patrols = [{c: 1.0} for c in threats.patrols]
        self._particles = None

    def add_scan(self, obs: Observation):
        for cell in obs.cells:
            if (i := self.index.get(cell)) is not None:
                self.mines.report(i, cell in obs.mine_hits, self.radar)
                self.enemies.report(i, cell in obs.enemy_hits, self.radar)
        pd, pf = self.radar.detection_prob, self.radar.false_positive_prob
        for k, route in enumerate(self.routes):
            hits = obs.enemy_hits & route.keys()
            if pf == 0 and hits:
                self.patrols[k] = dict.fromkeys(hits, 1.0)

        def likelihood(c):
            if c not in obs.cells or pf == 0 and c in obs.enemy_hits:
                return 1.0
            return pd / pf if c in obs.enemy_hits else (1 - pd) / max(1 - pf, 1e-12)
        self._correct(likelihood)
        self._particles = None

    def draw(self, n: int, rng=None) -> list[Threats]:
        """`n` layouts. Draws where a mine and an enemy share a cell are drawn again."""
        rng = rng or self.rng
        where = [[list(chance)[i] for i in rng.choice(len(chance), n, p=list(chance.values()))]
                 for chance in self.patrols]
        patrols = list(zip(*where)) if where else [()] * n
        out: list[Threats] = []
        for _ in range(1000):
            m = self.mines.draw(n, rng, banned=self.enemies.sure)
            e = self.enemies.draw(n, rng, banned=self.mines.sure)
            for a, b in zip(m.tolist(), e.tolist()):
                if not set(a) & set(b):
                    out.append(Threats(frozenset(self.cells[i] for i in a), tuple(self.cells[i] for i in b),
                                       patrols[len(out) % n]))
            if len(out) >= n:
                return out[:n]
        raise RuntimeError("could not place the mines and enemies in different cells")

    @property
    def particles(self) -> list[Threats]:
        """`size` layouts given all the evidence so far."""
        if self._particles is None:
            self._particles = self.draw(self.size)
        return self._particles

    def sample(self, rng) -> Threats:
        return self.particles[int(rng.random() * self.size)]

    def marginals(self, n: int = 2000) -> dict:
        """Chance of a mine, and of an enemy, in each cell: [(row, column, chance)]. Uses its own random
        numbers, so recording a mission does not change it."""
        layouts = self.draw(n, np.random.default_rng(0))

        def share(counts):
            return [(*cell, k / n) for cell, k in sorted(counts.items())]
        return dict(mines=share(Counter(c for t in layouts for c in t.mines)),
                    enemies=share(Counter(c for t in layouts for c in t.enemies))
                    + [(*c, p) for chance in self.patrols for c, p in sorted(chance.items())])
