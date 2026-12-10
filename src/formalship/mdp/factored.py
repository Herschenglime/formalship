"""Factored product MDP: the same MDP as ProductMDP, stored as ship part x enemy part.

Beyond the lectures (docs/methods.md, section 5). The explicit ProductMDP
stays the lecture-shaped reference and the test oracle; this class has the same interface, so the
solvers run on it unchanged.

Given the action, the ship's next (cell, fuel, automaton state) and the enemies' next cells are
drawn independently: the ship's outcome depends only on the ship part and the action, and each
enemy moves on its own. The only coupling is the classification of the next state (captured if an
enemy is within range; mine, overloaded, stranded or accepting depend on the ship part alone),
which is a mask on the next state. So

    P((ship', e') | (ship, e), a) = T_a(ship, ship') * E(e, e'),   E = M_1 ⊗ ... ⊗ M_K,

followed by redirecting captured, failing and accepting next states to the FAIL and GOAL sinks.

States: GOAL = 0, FAIL = 1, then the grid 2 + j * n_enemy + e over the ship states j (reachable
from the start when enemies are ignored, excluding failing and accepting ones) and the joint enemy
positions e (mixed radix, enemy 0 most significant). Grid states where an enemy is already within
capture range never occur in the explicit product; here they are bad states that behave like
FAIL (every action leads to FAIL at no cost). Stored: one sparse ship matrix per action and one
small matrix per enemy, so memory is O(states), not O(transitions).
"""
from __future__ import annotations

from collections import deque
from itertools import product as cartesian

import numpy as np
import scipy.sparse as sp

from .product_mdp import FAIL, GOAL, ProductMDP


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + l) for each (s, l)."""
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    offs = np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths)
    return offs + np.arange(total)


class _Action:
    """P[a] of the factored product, as an operator: P[a] @ v and P[a].T @ u."""

    def __init__(self, mdp: "FactoredProductMDP", a: int, transpose: bool = False):
        self.mdp, self.a, self.transpose = mdp, a, transpose
        self.shape = (mdp.n, mdp.n)

    @property
    def T(self):
        return _Action(self.mdp, self.a, not self.transpose)

    def __matmul__(self, v):
        v = np.asarray(v, dtype=float)
        return self.mdp._rmatvec(self.a, v) if self.transpose else self.mdp._matvec(self.a, v)


class _States:
    """mdp.states[i] for the factored grid, computed on demand."""

    def __init__(self, mdp):
        self.mdp = mdp

    def __len__(self):
        return self.mdp.n

    def __getitem__(self, i):
        m = self.mdp
        if i == GOAL:
            return "GOAL"
        if i == FAIL:
            return "FAIL"
        j, e = divmod(i - 2, m.n_enemy)
        pos, fuel, q = m.ship_states[j]
        return (pos, fuel, q, m.enemy_states[e])


class _Index:
    """mdp.index[(pos, fuel, q, enemies)] -> state index, for grid states that are not captured."""

    def __init__(self, mdp):
        self.mdp = mdp

    def _lookup(self, st):
        m = self.mdp
        pos, fuel, q, enemies = st
        j = m.ship_index.get((pos, fuel, q))
        e = m.enemy_index.get(tuple(enemies))
        if j is None or e is None:
            return None
        i = 2 + j * m.n_enemy + e
        return i if m._valid[i] else None

    def __contains__(self, st):
        return self._lookup(st) is not None

    def __getitem__(self, st):
        i = self._lookup(st)
        if i is None:
            raise KeyError(st)
        return i


class FactoredProductMDP(ProductMDP):
    """Same MDP and interface as ProductMDP (n, A, P, avail, C, s0, goal_mask, not_bad_mask,
    states, index, successors), stored in factored form. See the module docstring.

    all_starts=True (for a world with several homes, the map generator's pruning solve): the
    product contains the initial state of every home, and `starts[h]` is its index; homes whose
    initial state is already a capture are left out. Otherwise `starts` = {world.home: s0}."""

    def __init__(self, world, all_starts: bool = False):
        self.all_starts = all_starts
        super().__init__(world)

    def initial_state_at(self, home):
        w = self.world
        q0 = tuple([0] * w.K)
        return (home, w.cfg.max_fuel, self.delta(q0, home), tuple(w.enemy_starts))

    def _build(self):
        w = self.world
        homes = sorted(w.homes) if self.all_starts else [w.home]
        starts = {h: self.initial_state_at(h) for h in homes}
        starts = {h: st for h, st in starts.items() if self.classify(*st)[0] == "STATE"}
        assert starts, "initial state is already a capture or a failure (enemy too close to home?)"

        # ------------------------------------------------ enemy part
        self.enemy_cells = [sorted(r) for r in w.patrol_regions]
        mats = []
        for i, cells in enumerate(self.enemy_cells):
            k = {c: t for t, c in enumerate(cells)}
            M = np.zeros((len(cells), len(cells)))
            for c in cells:
                nxt = w.enemy_moves[i][c]
                for d in nxt:
                    M[k[c], k[d]] += 1.0 / len(nxt)
            mats.append(M)
        self.enemy_P = mats
        self.enemy_shape = tuple(len(c) for c in self.enemy_cells)
        self.n_enemy = int(np.prod(self.enemy_shape)) if mats else 1
        self.enemy_states = list(cartesian(*self.enemy_cells)) if mats else [()]
        self.enemy_index = {e: t for t, e in enumerate(self.enemy_states)}

        # ------------------------------------------------ ship part (BFS ignoring enemies)
        self.ship_states, self.ship_index = [], {}
        queue = deque()

        def idx_of(sh):
            if sh not in self.ship_index:
                self.ship_index[sh] = len(self.ship_states)
                self.ship_states.append(sh)
                queue.append(sh)
            return self.ship_index[sh]

        for st in starts.values():
            idx_of(st[:3])
        entries = [([], [], []) for _ in range(self.A)]
        cost = [[] for _ in range(self.A)]
        while queue:
            sh = queue.popleft()
            j = self.ship_index[sh]
            pos, fuel, q = sh
            for a, act in enumerate(self.actions):
                vout = w.vessel_outcomes(pos, fuel, act)
                if vout is None:
                    continue
                exp_cost, merged = 0.0, {}
                for p, pos2, f2, spent in vout:
                    q2 = self.delta(q, pos2)
                    exp_cost += p * spent
                    if pos2 in w.mines or self.overloaded(q2) or w.stranded(pos2, f2):
                        col = "FAIL"
                    elif self.accepting(q2, pos2):
                        col = ("GOAL", pos2)
                    else:
                        col = idx_of((pos2, f2, q2))
                    merged[col] = merged.get(col, 0.0) + p
                for col, p in merged.items():
                    entries[a][0].append(j); entries[a][1].append(col); entries[a][2].append(p)
                cost[a].append((j, exp_cost))
        ns = self.n_ship = len(self.ship_states)
        # Columns: ship states 0..ns-1, then SFAIL = ns (fails whatever the enemies do) and one
        # SGOAL column per home, ns + 1 + k (accepting at home k; still captured if an enemy is
        # in range of that home).
        self.home_list = sorted(w.homes)
        col_of = {"FAIL": ns, **{("GOAL", h): ns + 1 + k for k, h in enumerate(self.home_list)}}
        self.n_cols = ns + 1 + len(self.home_list)
        self.ship_P, ship_avail, ship_C = [], np.zeros((self.A, ns), bool), np.zeros((self.A, ns))
        for a in range(self.A):
            r, c, p = entries[a]
            c = [x if isinstance(x, (int, np.integer)) else col_of[x] for x in c]
            self.ship_P.append(sp.csr_matrix((p, (r, c)), shape=(ns, self.n_cols)))
            for j, ec in cost[a]:
                ship_avail[a, j] = True
                ship_C[a, j] = ec

        # ------------------------------------------------ capture masks
        R = w.cfg.capture_radius
        E = np.array([[c for cell in e for c in cell] for e in self.enemy_states], dtype=int) \
            .reshape(self.n_enemy, -1, 2)

        def captured(cells):  # (m, 2) ship cells -> (m, n_enemy) bool
            cells = np.asarray(cells, dtype=int)
            if E.shape[1] == 0:
                return np.zeros((len(cells), self.n_enemy), bool)
            d = np.abs(cells[:, None, None, :] - E[None, :, :, :]).max(axis=3)
            return (d <= R).any(axis=2)

        cap = captured([s[0] for s in self.ship_states])                 # (ns, n_enemy)
        self._cap_next = np.vstack([cap, np.ones((1, self.n_enemy), bool),  # SFAIL: always FAIL
                                    captured(self.home_list)])                # SGOAL per home
        self.n = 2 + ns * self.n_enemy
        self._valid = np.ones(self.n, bool)
        self._valid[2:] = ~cap.ravel()
        self._valid[FAIL] = False

        self.avail = np.ones((self.A, self.n), bool)
        self.C = np.zeros((self.A, self.n))
        grid_valid = ~cap
        for a in range(self.A):
            self.avail[a, 2:] = np.where(grid_valid, ship_avail[a][:, None], True).ravel()
            self.C[a, 2:] = np.where(grid_valid, ship_C[a][:, None], 0.0).ravel()
        self._ship_avail = ship_avail
        # Predecessor lists: column j' of T_a (ship states that can move to j') and of the joint
        # enemy matrix (enemy positions that can move to e').
        self._ship_pred = [T.T.tocsr() for T in self.ship_P]
        Ejoint = sp.csr_matrix([[1.0]])
        for M in self.enemy_P:
            Ejoint = sp.kron(Ejoint, sp.csr_matrix(M), format="csr")
        self._enemy_pred = Ejoint.T.tocsr()
        self.P = [_Action(self, a) for a in range(self.A)]
        self.states = _States(self)
        self.index = _Index(self)
        self.starts = {h: self.index[st] for h, st in starts.items()}
        self.s0 = self.starts.get(w.home, next(iter(self.starts.values())))

    # ---------------------------------------------------------------- masks
    def not_bad_mask(self) -> np.ndarray:
        """¬bad: everything except FAIL and the captured grid states (FAIL copies)."""
        m = self._valid.copy()
        m[GOAL] = True
        return m

    # ---------------------------------------------------------------- operators
    def _enemy_step(self, W, transpose=False):
        """W (rows, n_enemy) -> W @ E^T (expected value after the enemies move), or W @ E."""
        if not self.enemy_P:
            return W
        rows = W.shape[0]
        X = W.reshape((rows, *self.enemy_shape))
        for i, M in enumerate(self.enemy_P):
            X = np.moveaxis(np.tensordot(X, M if transpose else M.T, axes=([1 + i], [0])), -1, 1 + i)
        return X.reshape(rows, self.n_enemy)

    def _matvec(self, a, v):
        ns, ne = self.n_ship, self.n_enemy
        # Value of each (ship', e') next state after classification.
        W = np.empty((self.n_cols, ne))
        W[:ns] = v[2:].reshape(ns, ne)
        W[ns] = v[FAIL]
        W[ns + 1:] = v[GOAL]
        W[self._cap_next] = v[FAIL]
        out_grid = self.ship_P[a] @ self._enemy_step(W)
        out_grid[~self._ship_avail[a]] = 0.0
        out = np.empty(self.n)
        out[GOAL], out[FAIL] = v[GOAL], v[FAIL]
        out[2:] = np.where(self._valid[2:].reshape(ns, ne), out_grid, v[FAIL]).ravel()
        return out

    def _rmatvec(self, a, u):
        ns, ne = self.n_ship, self.n_enemy
        valid = self._valid[2:].reshape(ns, ne)
        U = u[2:].reshape(ns, ne)
        Uv = np.where(valid & self._ship_avail[a][:, None], U, 0.0)
        W = self._enemy_step(np.asarray(self.ship_P[a].T @ Uv), transpose=True)  # (n_cols, ne)
        out = np.zeros(self.n)
        to_fail = W[self._cap_next].sum()
        W[self._cap_next] = 0.0
        out[2:] = W[:ns].ravel()
        out[GOAL] = u[GOAL] + W[ns + 1:].sum()
        out[FAIL] = u[FAIL] + to_fail + U[~valid].sum()
        return out

    def predecessors(self, a: int, targets) -> np.ndarray:
        """States s with P(t | s, a) > 0 for some t in `targets` (may contain repeats).

        Grid targets (j', e'): every (j, e) with T_a(j, j') > 0 and E(e, e') > 0 that is not
        captured, enumerated as ship predecessors x enemy predecessors without storing the
        product's transitions. GOAL: the SGOAL columns of T_a with enemy moves that leave that
        home out of range, plus GOAL itself. FAIL: one mat-vec P[a] @ 1_FAIL (rarely needed)."""
        targets = np.asarray(targets, dtype=np.int64)
        ne = self.n_enemy
        out = []
        grid = targets[targets >= 2]
        grid = grid[self._valid[grid]]  # captured grid states are never successors
        if grid.size:
            j2, e2 = np.divmod(grid - 2, ne)
            out.append(self._pairs(self._ship_pred[a], j2, e2))
        if (targets == GOAL).any():
            for col in range(self.n_ship + 1, self.n_cols):
                ok = np.flatnonzero(~self._cap_next[col])
                out.append(self._pairs(self._ship_pred[a], np.full(ok.size, col), ok))
            out.append(np.array([GOAL]))
        if (targets == FAIL).any():
            ind = np.zeros(self.n)
            ind[FAIL] = 1.0
            out.append(np.flatnonzero(self._matvec(a, ind) > 0))
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def _pairs(self, ship_pred, j2, e2) -> np.ndarray:
        """Grid indices of (j, e) for j in ship_pred[j2[t]], e in enemy_pred[e2[t]], over all t,
        keeping those that are not captured."""
        sp_ptr, sp_idx = ship_pred.indptr, ship_pred.indices
        ep_ptr, ep_idx = self._enemy_pred.indptr, self._enemy_pred.indices
        lj = sp_ptr[j2 + 1] - sp_ptr[j2]
        # one row per (target, ship predecessor)
        t1 = np.repeat(np.arange(j2.size), lj)
        js = sp_idx[_ranges(sp_ptr[j2], lj)]
        le = (ep_ptr[e2 + 1] - ep_ptr[e2])[t1]
        # one row per (target, ship predecessor, enemy predecessor)
        jj = np.repeat(js, le)
        ee = ep_idx[_ranges(ep_ptr[e2][t1], le)]
        idx = 2 + jj * self.n_enemy + ee
        return idx[self._valid[idx]]
