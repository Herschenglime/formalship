"""Missions with the belief MDP's policy, in the same simulated world as the POMCP planner."""
from __future__ import annotations

import random
from collections import Counter

import numpy as np

from ..common.world import World
from ..pomcp.model import SCAN, PublicState, Threats, public_world, step, still_enemies
from .solver import BeliefMDP


def rollout(world: World, model: BeliefMDP, seed: int, max_steps=600, record=False) -> dict:
    """One mission. The patrol starts anywhere in its area. Same result format as pomcp.simulate.rollout,
    plus the cells the ship scanned from."""
    rng, public, mines, still = random.Random(seed), public_world(world), frozenset(world.mines), still_enemies(world)
    truth = Threats(mines, still, (rng.choice(model.cells),))
    b = model.start_belief()

    def full(s: PublicState):
        return (s.position, s.fuel, s.cargo, truth.enemies + truth.patrols)

    def chances():
        return dict(mines=[(*c, 1.0) for c in sorted(mines)],
                    enemies=[(*c, 1.0) for c in still] + [(*c, float(p)) for c, p in zip(model.cells, b) if p > 0])

    state = PublicState(world.home, world.cfg.max_fuel, (0,) * world.K, known_mines=mines, known_enemies=frozenset(still))
    result = dict(outcome="timeout", steps=max_steps, fuel=0, scans=0, scanned_from=[], trajectory=[full(state)],
                  end=state.position)
    if record:
        result.update(initial_state=full(state), transitions=[], initial_belief=chances())
    for t in range(1, max_steps + 1):
        action, before = model.action((state.position, state.fuel, state.cargo), b), full(state)
        state, obs, spent, outcome, truth = step(public, state, truth, action, model.radar, rng, (model.route,))
        if not outcome:
            hit = next((model.cells.index(c) for c in obs.enemy_hits if c in model.route), None) if obs else None
            b = next(after for _, after, seen in model.posteriors(b, state.position, obs is not None) if seen == hit)
        result["fuel"] += spent
        if action == SCAN:
            result["scans"] += 1
            result["scanned_from"].append(state.position)
        result["trajectory"].append(full(state))
        if record:
            result["transitions"].append(dict(
                step=t, action=action, fuel_spent=spent, state_before=before, state_after=full(state),
                outcome=outcome, belief=chances(),
                scan=obs and dict(cells=sorted(obs.cells), mine_hits=sorted(obs.mine_hits),
                                  enemy_hits=sorted(obs.enemy_hits))))
        if outcome:
            result.update(outcome=outcome, steps=t)
            break
    result["end"] = state.position
    return result


def evaluate(world: World, model: BeliefMDP, seeds, max_steps=600) -> dict:
    """Run one mission per seed and summarise them. `bound` and `achieved` are the computed upper
    bound on discount**steps and its simulated average, which shows how close to optimal the policy is."""
    runs = [rollout(world, model, seed, max_steps) for seed in seeds]
    outcomes = Counter(r["outcome"] for r in runs)
    start = (world.home, world.cfg.max_fuel, (0,) * world.K)
    return dict(
        episodes=len(runs), success_rate=outcomes["success"] / len(runs), outcomes=dict(outcomes),
        mean_steps=float(np.mean([r["steps"] for r in runs])), mean_fuel=float(np.mean([r["fuel"] for r in runs])),
        mean_scans=float(np.mean([r["scans"] for r in runs])),
        bound=model.value(start, model.start_belief()),
        achieved=float(np.mean([model.discount ** r["steps"] if r["outcome"] == "success" else 0 for r in runs])),
        scanned_from=sorted([*cell, n] for cell, n in Counter(c for r in runs for c in r["scanned_from"]).items()),
        runs=runs)
