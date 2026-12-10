"""POMCP (Silver & Veness, 2010): Monte Carlo tree search over action-observation histories.

Every simulation draws one layout of the hidden threats from the belief and plays it forward. UCT
picks actions inside the tree, and a heuristic rollout estimates the value beyond it.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from itertools import permutations

from ..common.world import MOVES, Cell, World
from .model import ACTIONS, SCAN, PublicState, RadarConfig, Route, step

ENDING_REWARD = {"success": 300.0, "stranded": -80.0, "mine": -100.0, "captured": -100.0, "overloaded": -100.0}
PROGRESS_REWARD = 10.0        # for each move closer to finishing the mission
ROLLOUT_SCAN_PROB = 0.12


@dataclass
class Node:
    visits: int = 0
    action_visits: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ACTIONS, 0))
    action_value: dict[str, float] = field(default_factory=lambda: dict.fromkeys(ACTIONS, 0.0))
    children: dict[tuple, "Node"] = field(default_factory=dict)


class POMCP:
    """`world` is the public map (model.public_world): the planner never sees the real threats.

    `guidance` is the domain knowledge Silver & Veness call preferred actions: simulated missions
    head for the next port instead of moving at random, and progress earns a small reward."""

    def __init__(self, world: World, radar: RadarConfig, simulations=400, horizon=30, exploration=100.0,
                 discount=0.95, scans_per_cell=3, fuel_rule=True, avoid_known=True, guidance=True,
                 routes: tuple[Route, ...] = (), seed=0):
        self.world, self.radar, self.routes = world, radar, routes
        self.scans_per_cell, self.fuel_rule, self.avoid_known = scans_per_cell, fuel_rule, avoid_known
        self.guidance = guidance
        self.simulations, self.horizon = simulations, horizon
        self.exploration, self.discount = exploration, discount
        self.rng = random.Random(seed)
        self.expected_move_cost = ((1 - world.cfg.p_rough) * world.cfg.calm_cost
                                   + world.cfg.p_rough * world.cfg.rough_cost)
        self._distances: dict[tuple, dict[Cell, int]] = {}
        self._danger: dict[tuple, frozenset[Cell]] = {}
        self._legal: dict[tuple, list[str]] = {}
        self._targets: dict[tuple, Cell] = {}
        self._left: dict[tuple, int] = {}

    def plan(self, state: PublicState, belief) -> str:
        """The action with the best average value after `simulations` simulated missions."""
        root = Node()
        for _ in range(self.simulations):
            self._simulate(state, belief.sample(self.rng), root, self.horizon)
        tried = [a for a in self.legal_actions(state) if root.action_visits[a]]
        return max(tried, key=lambda a: (root.action_value[a], root.action_visits[a]))

    # ---------------------------------------------------------------- tree search
    def _simulate(self, state, threats, node, depth) -> float:
        if depth <= 0:
            return 0.0
        action = self._uct(node, state)
        nxt, obs, spent, outcome, threats = step(self.world, state, threats, action, self.radar, self.rng, self.routes)
        key = (action, obs and (obs.mine_hits, obs.enemy_hits))
        child = node.children.get(key)
        if outcome:
            total = ENDING_REWARD[outcome]
        elif child is None:
            total = self._reward(state, nxt, action, spent) + self.discount * self._rollout(nxt, threats, depth - 1)
        else:
            total = (self._reward(state, nxt, action, spent)
                     + self.discount * self._simulate(nxt, threats, child, depth - 1))
        if child is None:
            node.children[key] = Node()
        node.visits += 1
        node.action_visits[action] += 1
        node.action_value[action] += (total - node.action_value[action]) / node.action_visits[action]
        return total

    def legal_actions(self, state: PublicState) -> list[str]:
        """Actions that do not head into a known threat and, with the fuel rule, that leave enough
        fuel to reach a refuel port even if every sea is rough. If no action does, the fuel rule is
        dropped: a newly found threat can cut off the way to the port the ship was counting on."""
        danger = self.danger(state)
        can_scan = (self.radar.enabled and state.fuel >= self.radar.scan_cost
                    and state.scans_here() < self.scans_per_cell)
        key = (state.position, state.fuel, danger, can_scan)
        if key not in self._legal:
            self._legal[key] = self._find_legal(state, danger, can_scan)
        return self._legal[key]

    def _find_legal(self, state, danger, can_scan) -> list[str]:
        r, c = state.position
        moves = {a: (r + dr, c + dc) for a, (dr, dc) in MOVES.items()}
        legal = ["WAIT"] + [a for a, cell in moves.items() if self.world.passable(cell) and cell not in danger]
        if can_scan:
            legal.append(SCAN)
        if not self.fuel_rule:
            return legal
        cfg, refuel = self.world.cfg, self.world.refuel

        def safe(action):
            cell = moves.get(action, state.position)
            cost = {"WAIT": cfg.idle_cost, SCAN: self.radar.scan_cost}.get(action, cfg.rough_cost)
            if cell in refuel and action != SCAN:
                return state.fuel >= cost or cell == state.position
            return state.fuel - cost >= cfg.rough_cost * self._to_nearest(refuel, cell, danger)

        return [a for a in legal if safe(a)] or legal

    def danger(self, state: PublicState) -> frozenset[Cell]:
        """Cells where the mission surely ends: known mines and the capture range of known still
        enemies. A detected patrol is not included, because it may have moved on."""
        if not self.avoid_known:
            return state.known_mines
        key = (state.known_mines, state.known_enemies)
        if key not in self._danger:
            R = self.world.cfg.capture_radius
            self._danger[key] = state.known_mines | {
                (e[0] + i, e[1] + j) for e in state.known_enemies
                for i in range(-R, R + 1) for j in range(-R, R + 1)}
        return self._danger[key]

    def _uct(self, node, state) -> str:
        legal = self.legal_actions(state)
        untried = [a for a in legal if not node.action_visits[a]]
        if untried:
            return self.rng.choice(untried)
        log_n = math.log(node.visits)
        return max(legal, key=lambda a: node.action_value[a]
                   + self.exploration * math.sqrt(log_n / node.action_visits[a]))

    # ---------------------------------------------------------------- rewards
    def _reward(self, state, nxt, action, spent) -> float:
        """Reward of a step that does not end the mission: time and fuel cost, a bonus for each
        pickup and delivery, and progress toward the current target."""
        if action == SCAN:
            reward = -1.0 - 0.35 * spent
        else:
            reward = -1.0 - 0.08 * spent
            if action == "WAIT" and nxt.fuel <= state.fuel:
                reward -= 2.5
        for old, new in zip(state.cargo, nxt.cargo):
            if old != new:
                reward += 25.0 if new == 1 else 50.0
        return reward + self._progress(state, nxt)

    def _progress(self, state, nxt) -> float:
        """A reward for every move closer to finishing. It depends only on the moves left before and
        after the step, so going back and forth earns nothing."""
        if not self.guidance:
            return 0.0
        blocked = self._blocked(nxt)
        return PROGRESS_REWARD * (self.moves_left(state, blocked) - self.moves_left(nxt, blocked))

    def moves_left(self, state, blocked: frozenset[Cell] = frozenset()) -> int:
        """Moves in the shortest way to finish every delivery and get home, ignoring fuel."""
        key = (state.position, state.cargo, blocked)
        if key not in self._left:
            w, best = self.world, None
            for order in permutations(i for i, c in enumerate(state.cargo) if c < 2):
                here, moves = state.position, 0
                stops = [w.dropoffs[i] for i in order if state.cargo[i] == 1]
                stops += [p for i in order if state.cargo[i] == 0 for p in (w.pickups[i], w.dropoffs[i])]
                for stop in stops:
                    moves += self.distance(here, stop, blocked)
                    here = stop
                moves += self._to_nearest(w.homes, here, blocked)
                best = moves if best is None else min(best, moves)
            self._left[key] = best
        return self._left[key]

    # ---------------------------------------------------------------- rollouts
    def _rollout(self, state, threats, depth) -> float:
        total, weight = 0.0, 1.0
        for _ in range(depth):
            action = self._rollout_action(state)
            nxt, _, spent, outcome, threats = step(self.world, state, threats, action, self.radar, self.rng, self.routes)
            if outcome:
                return total + weight * ENDING_REWARD[outcome]
            total += weight * self._reward(state, nxt, action, spent)
            weight *= self.discount
            state = nxt
        return total

    def _rollout_action(self, state) -> str:
        """With guidance, head for the current target by the shortest way, with an occasional scan.
        Without it, any legal action."""
        legal = self.legal_actions(state)
        if not self.guidance:
            return self.rng.choice(legal)
        if (SCAN in legal and state.fuel > self.radar.scan_cost + self.world.cfg.calm_cost
                and self.rng.random() < ROLLOUT_SCAN_PROB):
            return SCAN
        target, blocked = self._target(state), self._blocked(state)
        r, c = state.position
        moves = [(self.distance((r + MOVES[a][0], c + MOVES[a][1]), target, blocked) + 0.25 * self.rng.random(), a)
                 for a in legal if a in MOVES]
        return min(moves)[1] if moves else "WAIT"

    # ---------------------------------------------------------------- targets
    def _target(self, state) -> Cell:
        """Where to head next: the nearest refuel port when fuel is short, otherwise the nearest
        drop-off for cargo on board (or pickup, if there is room), then home."""
        key = (state.position, state.fuel, state.cargo, self._blocked(state))
        if key not in self._targets:
            self._targets[key] = self._find_target(*key)
        return self._targets[key]

    def _find_target(self, here, fuel, cargo, blocked) -> Cell:
        need = self._to_nearest(self.world.refuel, here, blocked) * self.expected_move_cost + self.world.cfg.calm_cost
        if fuel < need and fuel < self.world.cfg.max_fuel:
            return min(self.world.refuel, key=lambda p: self.distance(here, p, blocked))
        w = self.world
        goals = [d for c, d in zip(cargo, w.dropoffs) if c == 1]
        if len(goals) < w.cfg.cargo_capacity:
            goals += [p for c, p in zip(cargo, w.pickups) if c == 0]
        return min(goals or sorted(w.homes), key=lambda g: self.distance(here, g, blocked))

    def _blocked(self, state) -> frozenset[Cell]:
        return self.danger(state) if self.avoid_known else frozenset()

    def distance(self, start: Cell, goal: Cell, blocked: frozenset[Cell] = frozenset()) -> int:
        """Moves from `start` to `goal` by water, around the `blocked` cells."""
        return self._to_nearest((goal,), start, blocked)

    def _to_nearest(self, goals, start: Cell, blocked: frozenset[Cell]) -> int:
        """Moves from `start` to the nearest of `goals`. If `blocked` cuts every one off, the
        distance through it plus the size of the map, so that getting closer still counts."""
        key = (goals if isinstance(goals, tuple) else frozenset(goals), blocked)
        if key not in self._distances:
            found, queue = dict.fromkeys(goals, 0), deque(goals)
            while queue:
                cell = queue.popleft()
                for dr, dc in MOVES.values():
                    n = (cell[0] + dr, cell[1] + dc)
                    if n not in found and n not in blocked and self.world.passable(n):
                        found[n] = found[cell] + 1
                        queue.append(n)
            self._distances[key] = found
        d = self._distances[key].get(start)
        if d is not None:
            return d
        far = self.world.H * self.world.W
        return far + self._to_nearest(goals, start, frozenset()) if blocked else far
