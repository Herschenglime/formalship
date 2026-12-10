"""Monte Carlo evaluation and simple baselines ."""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from .product_mdp import ProductMDP
from ..common.world import ACTIONS, MOVES


def rollout(mdp: ProductMDP, policy, rng, max_steps=400, record=False) -> dict:
    """Simulate one mission. `policy(state)` returns an action name.

    Returns outcome ("success", "timeout" or the failure), steps, fuel, and trajectory: the state
    after every step, or (home, None, None, None) for the final step of a success. `end` is the
    cell where the mission ended. With record=True, also the exact transitions, for a replay.
    """
    state = mdp.initial_state()
    result = dict(outcome="timeout", steps=max_steps, fuel=0, trajectory=[state], end=state[0])
    if record:
        result.update(initial_state=state, transitions=[])
    for t in range(1, max_steps + 1):
        action = policy(state)
        succ = mdp.successors_detailed(state, action)
        if succ is None:
            action = "WAIT"
            succ = mdp.successors_detailed(state, action)
        probs = np.array([s[0] for s in succ], dtype=float)
        probability, kind, payload, spent, next_state = succ[rng.choice(len(succ), p=probs / probs.sum())]
        outcome = {"GOAL": "success", "FAIL": payload}.get(kind)
        result["fuel"] += spent
        result["end"] = next_state[0]
        if record:
            result["transitions"].append(dict(
                step=t, action=action, probability=float(probability), fuel_spent=int(spent),
                state_before=state, state_after=next_state, outcome=outcome))
        if kind == "GOAL":
            result["trajectory"].append((mdp.world.home, None, None, None))
        if outcome:
            result.update(outcome=outcome, steps=t)
            break
        state = payload
        result["trajectory"].append(state)
    return result


def evaluate(mdp, policy, n=1000, seed=0, max_steps=400):
    rng = np.random.default_rng(seed)
    runs = [rollout(mdp, policy, rng, max_steps) for _ in range(n)]
    outcomes = Counter(r["outcome"] for r in runs)
    succ = [r for r in runs if r["outcome"] == "success"]
    return dict(
        success_rate=outcomes["success"] / n,
        outcomes=dict(outcomes),
        mean_steps=float(np.mean([r["steps"] for r in succ])) if succ else float("nan"),
        mean_fuel=float(np.mean([r["fuel"] for r in succ])) if succ else float("nan"),
        example=succ[0] if succ else runs[0],
    )


# ----------------------------------------------------------------- policies
def table_policy(mdp: ProductMDP, action_idx: np.ndarray):
    return lambda st: ACTIONS[action_idx[mdp.index[st]]]


def switching_stochastic_policy(mdp: ProductMDP, probs: np.ndarray, attr: np.ndarray,
                                outside: np.ndarray, rng):
    """Switching policy with a stochastic policy inside Attr(F) (e.g. softmax over A_safe)
    and a deterministic table (e.g. MaxSat) outside."""
    def pi(st):
        s = mdp.index[st]
        if attr[s]:
            return ACTIONS[rng.choice(len(ACTIONS), p=probs[:, s])]
        return ACTIONS[outside[s]]
    return pi


_BFS_CACHE: dict = {}


def _bfs(world, start, goals, blocked):
    """Shortest path on water; returns (distance, first action) to the nearest goal."""
    key = (id(world), start, frozenset(goals), frozenset(blocked))
    if key not in _BFS_CACHE:
        if len(_BFS_CACHE) > 200_000:
            _BFS_CACHE.clear()
        _BFS_CACHE[key] = _bfs_uncached(world, start, goals, blocked)
    return _BFS_CACHE[key]


def _bfs_uncached(world, start, goals, blocked):
    if start in goals:
        return 0, "WAIT"
    seen = {start: None}
    dq = deque([(start, 0)])
    while dq:
        p, d = dq.popleft()
        for act, (dr, dc) in MOVES.items():
            q = (p[0] + dr, p[1] + dc)
            if q in seen or not world.passable(q) or q in blocked:
                continue
            seen[q] = (p, act)
            if q in goals:
                first = act
                cur = q
                while seen[cur][0] != start:
                    cur = seen[cur][0]
                    first = seen[cur][1]
                return d + 1, first
            dq.append((q, d + 1))
    return None, "WAIT"


def _refuel_route(w, pos, fuel, targets, blocked, exp_move):
    """Dijkstra over {current cell, refuel ports, targets}. A leg u->v is allowed if its
    *expected* fuel cost fits in the tank at u (current fuel, or full at a port); a leg
    into a target must also leave enough to reach some port afterwards. Returns the
    first action of the shortest such route, or None if there is none."""
    import heapq
    cap = w.cfg.max_fuel
    nodes = [pos] + [p for p in w.refuel if p != pos]
    back = {t: _bfs(w, t, w.refuel, blocked)[0] or 0 for t in targets}
    first_act = {}
    dist = {pos: 0}
    heap = [(0, 0, pos, None)]
    k = 1
    while heap:
        d0, _, u, first = heapq.heappop(heap)
        if u in targets:
            return first
        if d0 > dist.get(u, 1e9):
            continue
        tank = fuel if u == pos else cap
        for v in nodes[1:] + list(targets):
            if v == u:
                continue
            duv, a = _bfs(w, u, {v}, blocked)
            if duv is None:
                continue
            need = exp_move * (duv + (back[v] if v in targets else 0))
            if need > tank:
                continue
            nd = d0 + duv
            if nd < dist.get(v, 1e9):
                dist[v] = nd
                heapq.heappush(heap, (nd, k, v, a if u == pos else first)); k += 1
    return None


def greedy_policy(mdp: ProductMDP, fuel_aware: bool):
    """Nearest-task-first shortest-path routing that avoids known mines and enemy
    danger zones. fuel_aware=False ignores fuel entirely. fuel_aware=True routes
    through refuel ports using *expected* sea costs (no worst-case reasoning), so it
    is a reasonable heuristic that can still be caught out by a run of rough seas."""
    w = mdp.world
    cfg = w.cfg
    exp_move = (1 - cfg.p_rough) * cfg.calm_cost + cfg.p_rough * cfg.rough_cost

    def pi(state):
        pos, fuel, q, enemies = state
        danger = {(r, c) for r in range(w.H) for c in range(w.W) if w.captured((r, c), enemies)}
        carrying = [i for i, x in enumerate(q) if x == 1]
        blocked = set(w.mines) | danger
        if len(carrying) >= cfg.cargo_capacity:   # don't overload by stepping on a pickup
            blocked |= {w.pickups[i] for i, x in enumerate(q) if x == 0}
        if all(x == 2 for x in q):
            targets = {w.home}
        else:
            targets = {w.dropoffs[i] for i in carrying}
            if len(carrying) < cfg.cargo_capacity:
                targets |= {w.pickups[i] for i, x in enumerate(q) if x == 0}
        d, act = _bfs(w, pos, targets, blocked)
        if fuel_aware and d is not None:
            act = _refuel_route(w, pos, fuel, targets, blocked, exp_move) or act
        return act
    return pi
