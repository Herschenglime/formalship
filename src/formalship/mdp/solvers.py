"""Policy synthesis, following the course lectures step by step.

The functions work on any MDP object with these attributes, so the lecture
examples in tests/ run through exactly the same code as the product MDP:

    n      number of states
    A      number of actions
    P      list of A scipy.sparse (n x n) matrices, P[a][s, s'] = P(s' | s, a)
    avail  (A, n) bool, avail[a, s] = action a is enabled at s
    C      (A, n) expected fuel spent (only needed by the reward-based solvers)

Pipeline for the overall requirement  (not bad) U done:

1. invariance_region      Win(G p) by the removal algorithm.
                          Lecture "Safety and product MDP" (lecture_15_safety_and_productMDP).
2. almost_sure_attractor  Attr(F) by the nested fixed point over APre(X, Y),
                          with Y0 = S shrinking (outer) and X0 = F ∩ Y growing (inner).
                          Lecture 13 (Lecture_AlmostSureReachability).
                          Also records the rank rho(s), the witness (almost-sure) policy,
                          and A_safe(s) = {a : P(Attr(F) | s, a) = 1}.
3. maxsat                 MaxSat reduction for s not in Attr(F): Attr(F) made absorbing and
                          reward-free, R(s, a) = one-step probability of entering Attr(F),
                          solved by value iteration with gamma = 1.  Lecture 14 (Lecture_MaxSat).
4. softmax_policy         Inside Attr(F): softmax Bellman restricted to A_safe(s) at temperature
                          tau, reward R = -fuel spent, gamma = 1 (reward counted until F is
                          reached).  Lecture 15 (Lecture_ConstraintSat).
   min_fuel_policy        The tau -> 0+ limit of the same backup (hard max over A_safe).
5. switching_policy       Almost-sure policy inside Attr(F), MaxSat policy outside. Lecture 14.

Beyond the lectures (stated explicitly, as the course asks; arguments and sources for each are in
docs/methods.md):
- MaxSat policy extraction breaks ties among value-optimal actions by progress towards
  Attr(F) inside the graph of optimal actions (Baier & Katoen, Principles of Model Checking,
  §10.6). A plain argmax can pick an optimal-valued self-loop (e.g. WAIT) forever.
- softmax_policy checks convergence and raises if the iteration diverges, and
  softmax_tau_bound gives a sufficient temperature bound for gamma = 1 (see its docstring).
- reaches_floor stops MaxSat value iteration early once Pr_max(s) >= floor is certain.
- almost_sure_attractor computes the lecture's X_i sequence incrementally from predecessor
  lists (same result; almost_sure_attractor_reference is the literal loop).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..common.world import ACTIONS, World

EPS = 1e-12  # tolerance for "probability is exactly 0 / exactly 1"


# --------------------------------------------------------------------- helpers
def _prob_into(mdp, a: int, mask: np.ndarray) -> np.ndarray:
    """P(s, a, mask) for every s, as a vector."""
    return mdp.P[a] @ mask.astype(float)


def _stays_in(mdp, a: int, Y: np.ndarray) -> np.ndarray:
    """P(s, a, Y) = 1, i.e. Post(s, a) ⊆ Y, for every s (and action a enabled)."""
    return mdp.avail[a] & (_prob_into(mdp, a, ~Y) < EPS)


# ------------------------------------------------------- 1. invariance Win(G p)
def invariance_region(mdp, safe: np.ndarray):
    """Removal algorithm for Win(G p), where `safe` marks the states satisfying p.

    Remove every state outside `safe`; then repeat: remove each action whose Post
    contains a removed state, and remove each state left with no action; until
    nothing changes. Returns (W, permissible) with permissible[a, s] = a keeps s in W.
    """
    W = safe.copy()
    while True:
        permissible = np.stack([W & _stays_in(mdp, a, W) for a in range(mdp.A)])
        W_new = W & permissible.any(axis=0)
        if np.array_equal(W_new, W):
            return W, permissible
        W = W_new


# --------------------------------------------- 2. almost-sure attractor Attr(F)
@dataclass
class Attractor:
    attr: np.ndarray     # (n,) bool, Attr(F)
    rank: np.ndarray     # (n,) int, rho(s) = inner round in which s entered; 0 on F; -1 outside
    witness: np.ndarray  # (n,) int, action that witnessed APre for s (almost-sure policy); -1 if none
    safe: np.ndarray     # (A, n) bool, A_safe(s) = {a : P(Attr(F) | s, a) = 1} for s in Attr(F)


def apre(mdp, X: np.ndarray, Y: np.ndarray):
    """APre(X, Y) = {s ∈ Y \\ X : ∃a, P(X | s, a) > 0 and P(Y | s, a) = 1}.

    Returns (mask of the states in APre(X, Y), witness action for each of them; -1 elsewhere).
    """
    candidates = Y & ~X
    added = np.zeros(mdp.n, dtype=bool)
    witness = np.full(mdp.n, -1)
    for a in range(mdp.A):
        ok = candidates & (_prob_into(mdp, a, X) > EPS) & _stays_in(mdp, a, Y)
        witness[ok & ~added] = a
        added |= ok
    return added, witness


def _predecessor_fn(mdp):
    """pred(a, targets) -> states s with P(t | s, a) > 0 for some t in targets (repeats allowed).

    Uses mdp.predecessors if the MDP provides it (the factored product enumerates them without
    storing transitions); otherwise transposes the explicit sparse matrices once."""
    if hasattr(mdp, "predecessors"):
        return mdp.predecessors
    pred = []
    for a in range(mdp.A):
        Pa = sp.csr_matrix(mdp.P[a], dtype=float, copy=True)
        Pa.data[Pa.data <= EPS] = 0.0
        Pa.eliminate_zeros()
        pred.append(Pa.T.tocsr())
    return lambda a, targets: pred[a][targets].indices


def almost_sure_attractor(mdp, F: np.ndarray) -> Attractor:
    """The same nested fixed point as `almost_sure_attractor_reference` (Lecture 13), computed
    incrementally. Beyond the lectures: docs/methods.md, section 4.

    Within one outer pass Y is fixed, so stays[a] = {s : P(Y | s, a) = 1} is computed once. A state
    s not yet in X_i is in APre(X_i, Y) iff some a has s ∈ stays[a] and an edge s -a-> X_i; since s
    was not in APre(X_{i-1}, Y), that edge must end in X_i minus X_{i-1}. So each inner round only
    looks at the predecessors of the states added in the previous round. The X_i sequence, the
    ranks and the witnesses (lowest-numbered qualifying action) are identical to the reference;
    each outer pass costs O(transitions) instead of O(rank depth × transitions) (B&K Alg. 45).
    """
    pred = _predecessor_fn(mdp)
    Y = np.ones(mdp.n, dtype=bool)
    while True:
        stays = [Y & _stays_in(mdp, a, Y) for a in range(mdp.A)]
        X = F & Y
        rank = np.where(X, 0, -1)
        witness = np.full(mdp.n, -1)
        frontier = np.flatnonzero(X)
        i = 0
        while frontier.size:
            i += 1
            added = []
            for a in range(mdp.A):
                s = np.unique(pred(a, frontier))
                s = s[stays[a][s] & ~X[s] & (witness[s] < 0)]
                witness[s] = a
                added.append(s)
            frontier = np.unique(np.concatenate(added))
            X[frontier] = True
            rank[frontier] = i
        if np.array_equal(X, Y):
            break
        Y = X
    return _finish_attractor(mdp, F, Y, rank, witness)


def almost_sure_attractor_reference(mdp, F: np.ndarray) -> Attractor:
    """Nested fixed point, exactly as in Lecture 13 (the reference for `almost_sure_attractor`):

    1. Y0 = S.
    2. For the current Y, start X0 = F ∩ Y and repeat X_{i+1} = X_i ∪ APre(X_i, Y) to a fixed point X*.
    3. Y_{k+1} = X*; stop when Y_{k+1} = Y_k. Then Attr(F) = Y.

    The witness actions of the last inner loop form an almost-sure reaching policy, and
    the inner round in which a state entered is its rank rho(s) (Lecture 15).
    """
    Y = np.ones(mdp.n, dtype=bool)
    while True:
        X = F & Y
        rank = np.where(X, 0, -1)
        witness = np.full(mdp.n, -1)
        i = 0
        while True:
            added, wit = apre(mdp, X, Y)
            if not added.any():
                break
            i += 1
            rank[added] = i
            witness[added] = wit[added]
            X = X | added
        if np.array_equal(X, Y):
            break
        Y = X
    return _finish_attractor(mdp, F, Y, rank, witness)


def _finish_attractor(mdp, F, Y, rank, witness) -> Attractor:
    safe = np.stack([Y & _stays_in(mdp, a, Y) for a in range(mdp.A)])
    # States in F are absorbing for the objective: give them any enabled action.
    in_F = F & Y
    witness[in_F] = mdp.avail[:, in_F].argmax(axis=0)
    return Attractor(attr=Y, rank=rank, witness=witness, safe=safe)


# ------------------------------------------------------------------ 3. MaxSat
@dataclass
class MaxSat:
    V_hat: np.ndarray  # (n,) value of the reduced MDP: Pr_max of ever entering Attr(F); 0 on Attr(F)
    Q_hat: np.ndarray  # (A, n) Q of the reduced MDP (-inf for disabled actions)
    pr_max: np.ndarray  # (n,) value of the switching policy: 1 on Attr(F), V_hat elsewhere
    policy: np.ndarray  # (n,) MaxSat action for s outside Attr(F); -1 on Attr(F)
    iterations: int


def _maxsat_reward(mdp, attr: np.ndarray) -> np.ndarray:
    """R(s, a) = P(Attr(F) | s, a) outside Attr(F), 0 on it; -inf for disabled actions."""
    R = np.stack([np.where(mdp.avail[a], _prob_into(mdp, a, attr), -np.inf) for a in range(mdp.A)])
    R[:, attr] = 0.0
    return R


def _maxsat_sweeps(mdp, R, attr, tol, max_sweeps, stop=None):
    """Value iteration on the reduced MDP from V = 0. Returns (V, sweeps, converged).

    `stop(V)` is checked after every sweep; if it returns True the iteration ends early
    (converged = False). From V = 0 the iterates rise monotonically towards V̂, so each one is a
    lower bound on the true value (see docs/methods.md)."""
    V = np.zeros(mdp.n)
    for it in range(1, max_sweeps + 1):
        # P̂ = P outside Attr(F); successors inside Attr(F) are reward-free sinks with V̂ = 0.
        Q = np.stack([R[a] + mdp.P[a] @ V for a in range(mdp.A)])
        V_new = Q.max(axis=0)
        V_new[attr] = 0.0
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if stop is not None and stop(V):
            return V, it, False
        if delta <= tol:
            return V, it, True
    raise RuntimeError(f"MaxSat value iteration did not converge in {max_sweeps} sweeps")


def reaches_floor(mdp, attr: np.ndarray, state: int, floor: float, tol=1e-10,
                  max_sweeps=1_000_000, slack=1e-9) -> bool:
    """Is Pr_max(state) >= floor? For accepting generated maps without solving MaxSat fully.

    True at once if `state` is in Attr(F). Otherwise runs the MaxSat value iteration and stops as
    soon as the (monotonically rising) lower bound at `state` reaches the floor; if it converges
    first, the converged value decides, with `slack` for the last bit of convergence error.
    Goes beyond the lectures: see docs/methods.md, section 3."""
    if attr[state]:
        return True
    R = _maxsat_reward(mdp, attr)
    V, _, _ = _maxsat_sweeps(mdp, R, attr, tol, max_sweeps, stop=lambda V: V[state] >= floor)
    return V[state] >= floor - slack


def maxsat(mdp, attr: np.ndarray, tol=1e-10, max_sweeps=1_000_000, opt_tol=1e-7) -> MaxSat:
    """MaxSat reduction (Lecture 14), solved by value iteration with gamma = 1.

    Reduced MDP M̂: for s ∉ Attr(F) keep P(s' | s, a); every s ∈ Attr(F) becomes an
    absorbing, reward-free sink. Reward R(s, a) = sum_{s' ∈ Attr(F)} P(s' | s, a) for
    s ∉ Attr(F), 0 on Attr(F). Then V̂(s) = Pr_max_s(eventually enter Attr(F)) = Pr_max_s(F).

    Policy extraction goes beyond the slides (see module docstring): among actions with
    Q̂(s, a) ≥ V̂(s) - opt_tol, pick one that moves closer to Attr(F) in the graph of
    optimal actions. States with V̂ = 0 cannot reach F at all; any action will do there.
    """
    R = _maxsat_reward(mdp, attr)
    V, it, _ = _maxsat_sweeps(mdp, R, attr, tol, max_sweeps)
    Q = np.stack([R[a] + mdp.P[a] @ V for a in range(mdp.A)])

    # Tie-break by progress inside the optimal-action graph.
    optimal = mdp.avail & (Q >= V - opt_tol)
    policy = np.where(attr, -1, Q.argmax(axis=0))
    done = attr.copy()
    hopeless = (~attr) & (V <= opt_tol)
    done |= hopeless
    while True:
        layer = np.zeros(mdp.n, dtype=bool)
        for a in range(mdp.A):
            step = ~done & ~layer & optimal[a] & (_prob_into(mdp, a, done & ~hopeless) > EPS)
            policy[step] = a
            layer |= step
        if not layer.any():
            break
        done |= layer
    pr_max = np.where(attr, 1.0, V)
    return MaxSat(V_hat=V, Q_hat=Q, pr_max=pr_max, policy=policy, iterations=it)


# ----------------------------------------- 4. reward inside Attr(F) over A_safe
def softmax_tau_bound(mdp, A_safe: np.ndarray, F: np.ndarray) -> float:
    """Sufficient temperature bound for the gamma = 1 softmax backup to converge.

    The log-sum-exp backup equals max over stochastic pi of E[R] + tau * H(pi(.|s)), so
    each step earns at most tau * ln|A_safe(s)| of entropy bonus. With reward -fuel, every
    step outside F costs at least c_min. If tau * ln(max |A_safe|) < c_min, every policy
    that never reaches F has value -inf, which is the stochastic-shortest-path condition
    behind the lecture's contraction theorem (Bertsekas & Tsitsiklis 1991). Above this
    bound the iteration may diverge: a policy that loops forever looks profitable.
    """
    rows = ~F & A_safe.any(axis=0)
    k = A_safe[:, rows].sum(axis=0).max()
    c_min = mdp.C[A_safe & rows[None, :]].min()
    return float(c_min / np.log(k)) if k > 1 else float("inf")


def softmax_policy(mdp, A_safe: np.ndarray, F: np.ndarray, tau: float,
                   tol=1e-8, max_iter=50_000):
    """Softmax Bellman restricted to A_safe(s), Lecture 15:

        Q_tau(s, a) = R(s, a) + sum_s' P(s' | s, a) V_tau(s'),   R(s, a) = -fuel spent
        V_tau(s)    = tau * log sum_{a ∈ A_safe(s)} exp(Q_tau(s, a) / tau),   V_tau = 0 on F
        pi_tau(a|s) = exp(Q_tau(s, a) / tau) / sum_{a' ∈ A_safe(s)} exp(Q_tau(s, a') / tau)

    gamma = 1. Every safe action keeps positive probability, so P(reach F) = 1 exactly.
    Returns (V_tau, pi_tau (A, n)); pi_tau is all zeros at states outside Attr(F) and on F.
    Raises RuntimeError if the iteration does not converge (see softmax_tau_bound).
    """
    rows = A_safe.any(axis=0) & ~F
    R = -mdp.C
    V = np.zeros(mdp.n)
    for _ in range(max_iter):
        Q = np.stack([np.where(A_safe[a], R[a] + mdp.P[a] @ V, -np.inf) for a in range(mdp.A)])
        m = np.where(rows, Q.max(axis=0), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            lse = m + tau * np.log(np.exp((Q - m) / tau).sum(axis=0))
        V_new = np.where(rows, lse, 0.0)
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta <= tol:
            break
    else:
        raise RuntimeError(
            f"softmax Bellman iteration did not converge at tau={tau} (gamma = 1). "
            f"tau below {softmax_tau_bound(mdp, A_safe, F):.3f} is guaranteed to converge.")
    probs = np.exp((Q - m) / tau)
    probs[:, ~rows] = 0.0
    probs /= np.maximum(probs.sum(axis=0, keepdims=True), 1e-300)
    return V, probs


def min_fuel_policy(mdp, A_safe: np.ndarray, F: np.ndarray, tol=1e-8, max_iter=100_000):
    """The tau -> 0+ limit of softmax_policy: hard-max Bellman over A_safe(s), R = -fuel, gamma = 1.

    Every action costs at least 1 fuel, so a policy that never reaches F has value -inf;
    the optimal deterministic policy over A_safe therefore reaches F with probability 1.
    Returns (expected fuel to completion (n,), policy (n,); -1 where undefined).
    """
    rows = A_safe.any(axis=0) & ~F
    R = -mdp.C
    V = np.zeros(mdp.n)
    for _ in range(max_iter):
        Q = np.stack([np.where(A_safe[a], R[a] + mdp.P[a] @ V, -np.inf) for a in range(mdp.A)])
        V_new = np.where(rows, Q.max(axis=0), 0.0)
        delta = np.max(np.abs(V_new - V))
        V = V_new
        if delta <= tol:
            break
    else:
        raise RuntimeError("min-fuel value iteration did not converge")
    policy = np.where(rows, Q.argmax(axis=0), -1)
    return -V, policy


# ------------------------------------------------------ 5. switching policy
def switching_policy(inside: np.ndarray, attr: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Lecture 14: follow the almost-sure policy `inside` on Attr(F) and the MaxSat policy
    `outside` elsewhere. Both are (n,) action indices; returns the combined (n,) table."""
    return np.where(attr, inside, outside)


# ------------------------------------------- fuel-only safety map Win(G ¬e)
def fuel_safety_region(world: World) -> dict:
    """Win(G ¬e) on the (cell, fuel) graph alone, ignoring mines, enemies and cargo, by the
    removal algorithm. Returns {cell: minimum fuel from which stranding can be avoided
    forever, or None if no fuel level suffices}. Used for the fuel map in the plot."""
    cfg = world.cfg
    cells = [(r, c) for r in range(world.H) for c in range(world.W) if world.passable((r, c))]
    safe = {(p, f): not world.stranded(p, f) for p in cells for f in range(cfg.max_fuel + 1)}
    changed = True
    while changed:
        changed = False
        for (p, f), ok in safe.items():
            if not ok:
                continue
            good = False
            for act in ACTIONS:
                outs = world.vessel_outcomes(p, f, act)
                if outs and all(safe[(p2, f2)] for _, p2, f2, _ in outs):
                    good = True
                    break
            if not good:
                safe[(p, f)] = False
                changed = True
    return {p: min((f for f in range(cfg.max_fuel + 1) if safe[(p, f)]), default=None)
            for p in cells}


# ------------------------------------------------------------------ the whole pipeline
@dataclass
class Synthesis:
    at: Attractor
    ms: MaxSat
    fuel: np.ndarray    # (n,) expected fuel to completion inside Attr(F)
    policy: np.ndarray  # (n,) the main policy: min-fuel inside Attr(F), MaxSat outside


def synthesize(mdp) -> Synthesis:
    """Attr(F), MaxSat and min-fuel over A_safe, combined into the switching policy."""
    F = mdp.goal_mask()
    at = almost_sure_attractor(mdp, F)
    ms = maxsat(mdp, at.attr)
    fuel, inside = min_fuel_policy(mdp, at.safe, F)
    return Synthesis(at, ms, fuel, switching_policy(inside, at.attr, ms.policy))
