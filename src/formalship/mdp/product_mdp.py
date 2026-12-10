"""Task automaton + product MDP construction.

Physical state s = (pos, fuel, enemies)
Automaton state q = tuple with one entry per delivery: 0 = not picked up,
                    1 = carrying, 2 = delivered
Product state     = (pos, fuel, q, enemies)

Two absorbing sink states are added:
  GOAL (index 0): automaton accepting state `done` (all delivered and at home)
  FAIL (index 1): bad = captured ∨ mine ∨ stranded ∨ overloaded

The product is enumerated by BFS from the initial state, so only reachable
states are stored. Transitions are stored as one scipy sparse matrix per action.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import scipy.sparse as sp

from ..common.world import ACTIONS, World

GOAL, FAIL = 0, 1  # indices of the two absorbing sinks


class ProductMDP:
    def __init__(self, world: World):
        self.world = world
        self.actions = ACTIONS
        self.A = len(ACTIONS)
        self._build()

    # ------------------------------------------------------------- automaton
    def delta(self, q: tuple, pos) -> tuple:
        """Automaton transition on the label of the new physical state."""
        return self.world.next_cargo(q, pos)

    def overloaded(self, q: tuple) -> bool:
        return self.world.overloaded(q)

    def accepting(self, q: tuple, pos) -> bool:
        return self.world.mission_done(q, pos)

    # ------------------------------------------------------- product dynamics
    def classify(self, pos, fuel, q, enemies):
        """Return ('FAIL', reason) | ('GOAL', None) | ('STATE', product_state)."""
        outcome = self.world.outcome(pos, fuel, q, enemies)
        if outcome is None:
            return "STATE", (pos, fuel, q, enemies)
        return ("GOAL", None) if outcome == "success" else ("FAIL", outcome)

    def successors_detailed(self, state, action):
        """Every outcome of `action` as (prob, kind, payload, fuel_spent, next_state), or None if
        the action is unavailable. next_state is the physical outcome even when the mission ends
        there, so a simulation can show where and how it ended."""
        pos, fuel, q, enemies = state
        vout = self.world.vessel_outcomes(pos, fuel, action)
        if vout is None:
            return None
        eout = self.world.enemy_outcomes(enemies)
        res = []
        for pv, pos2, f2, spent in vout:
            q2 = self.delta(q, pos2)
            for pe, en2 in eout:
                next_state = (pos2, f2, q2, en2)
                kind, payload = self.classify(*next_state)
                res.append((pv * pe, kind, payload, spent, next_state))
        return res

    def successors(self, state, action):
        """successors_detailed without next_state, for building the MDP."""
        detailed = self.successors_detailed(state, action)
        return None if detailed is None else [outcome[:4] for outcome in detailed]

    def initial_state(self):
        """(s0, δ(q0, L(s0))) as in the lecture's product construction."""
        w = self.world
        q0 = tuple([0] * w.K)
        return (w.home, w.cfg.max_fuel, self.delta(q0, w.home), tuple(w.enemy_starts))

    # ----------------------------------------------------------------- build
    def goal_mask(self) -> np.ndarray:
        """F = {GOAL}: the product's accepting states, merged into one absorbing sink."""
        F = np.zeros(self.n, dtype=bool)
        F[GOAL] = True
        return F

    def not_bad_mask(self) -> np.ndarray:
        """States satisfying ¬bad: everything except the FAIL sink."""
        m = np.ones(self.n, dtype=bool)
        m[FAIL] = False
        return m

    def _build(self):
        s0 = self.initial_state()
        kind, _ = self.classify(*s0)
        assert kind == "STATE", f"initial state is already {kind} (enemy too close to home?)"

        self.states = ["GOAL", "FAIL"]
        self.index = {}
        rows = [[] for _ in range(self.A)]
        cols = [[] for _ in range(self.A)]
        vals = [[] for _ in range(self.A)]
        cost_entries = [[] for _ in range(self.A)]  # (s, expected cost)
        avail_entries = [[] for _ in range(self.A)]

        def idx_of(st):
            if st not in self.index:
                self.index[st] = len(self.states)
                self.states.append(st)
                queue.append(st)
            return self.index[st]

        queue = deque()
        idx_of(s0)
        self.s0 = self.index[s0]
        while queue:
            st = queue.popleft()
            s = self.index[st]
            for a, act in enumerate(self.actions):
                succ = self.successors(st, act)
                if succ is None:
                    continue
                avail_entries[a].append(s)
                exp_cost = 0.0
                merged: dict[int, float] = {}
                for p, kind, payload, spent in succ:
                    t = GOAL if kind == "GOAL" else FAIL if kind == "FAIL" else idx_of(payload)
                    merged[t] = merged.get(t, 0.0) + p
                    exp_cost += p * spent
                for t, p in merged.items():
                    rows[a].append(s); cols[a].append(t); vals[a].append(p)
                cost_entries[a].append((s, exp_cost))

        S = self.n = len(self.states)
        self.avail = np.zeros((self.A, S), dtype=bool)
        self.C = np.zeros((self.A, S))
        self.P = []
        for a in range(self.A):
            # absorbing sinks: every action self-loops with zero cost
            for sink in (GOAL, FAIL):
                rows[a].append(sink); cols[a].append(sink); vals[a].append(1.0)
                avail_entries[a].append(sink)
            self.avail[a, avail_entries[a]] = True
            for s, c in cost_entries[a]:
                self.C[a, s] = c
            self.P.append(sp.csr_matrix((vals[a], (rows[a], cols[a])), shape=(S, S)))
