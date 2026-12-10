"""Closed-loop missions with the POMCP planner, and their evaluation."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np

from ..common.world import World
from .belief import Belief
from .model import SCAN, PublicState, RadarConfig, Threats, patrol_routes, public_world, step, still_enemies
from .planner import POMCP


@dataclass(frozen=True)
class Settings:
    """Planner settings. More particles and simulations plan better and run slower."""
    particles: int = 400
    simulations: int = 400
    horizon: int = 30
    discount: float = 0.95
    exploration: float = 100.0   # on the scale of the rewards, which are in the hundreds
    scans_per_cell: int = 3      # how often the ship may scan from the same cell
    fuel_rule: bool = True       # only actions that keep a refuel port reachable in rough seas
    avoid_known: bool = True     # treat the capture range of detected still enemies as blocked
    guidance: bool = True        # domain knowledge in the search, see planner.POMCP
    radar: RadarConfig = field(default_factory=RadarConfig)
    still_known: bool = False    # the ship knows the mines and still enemies: only patrols are hidden
    reveal: bool = False         # tell the planner where every threat is, for comparison


def rollout(world: World, settings: Settings, seed: int, max_steps=400, record=False) -> dict:
    """One mission: plan, act in the real world, update the belief, repeat.

    A patrolling enemy starts anywhere in its patrol area, which is what the planner assumes. Same
    result format as mdp.simulate.rollout, plus the number of scans. With record=True each
    transition also holds the scan's report and the belief after the step."""
    public, radar, routes = public_world(world), settings.radar, patrol_routes(world)
    rng = np.random.default_rng(seed)
    places = [sorted(c for c in route if not world.captured(world.home, (c,))) for route in routes]
    truth = Threats(frozenset(world.mines), still_enemies(world), tuple(p[rng.integers(len(p))] for p in places))
    belief = Belief(public, len(truth.mines), len(truth.enemies), settings.particles, radar, rng, routes)
    planner = POMCP(public, radar, settings.simulations, settings.horizon, settings.exploration,
                    settings.discount, scans_per_cell=settings.scans_per_cell, fuel_rule=settings.fuel_rule,
                    avoid_known=settings.avoid_known, guidance=settings.guidance, routes=routes, seed=seed)

    def full(s: PublicState):
        return (s.position, s.fuel, s.cargo, truth.enemies + truth.patrols)

    state = PublicState(world.home, world.cfg.max_fuel, world.next_cargo((0,) * world.K, world.home))
    if settings.reveal:
        belief.reveal_patrols(truth)
    if settings.reveal or settings.still_known:
        belief.reveal_still(truth)
        state = replace(state, known_mines=truth.mines, known_enemies=frozenset(truth.enemies))
    belief.add_visit(state.position)
    result = dict(outcome="timeout", steps=max_steps, fuel=0, scans=0, trajectory=[full(state)], end=state.position)
    if record:
        result.update(initial_state=full(state), transitions=[], initial_belief=belief.marginals())
    for t in range(1, max_steps + 1):
        action, before = planner.plan(state, belief), full(state)
        nxt, obs, spent, outcome, truth = step(world, state, truth, action, radar, rng, routes)
        if not outcome:
            belief.predict()
            belief.add_visit(nxt.position)
            if settings.reveal:
                belief.reveal_patrols(truth)
            elif obs:
                belief.add_scan(obs)
        result["fuel"] += spent
        result["scans"] += action == SCAN
        result["trajectory"].append(full(nxt))
        if record:
            result["transitions"].append(dict(
                step=t, action=action, fuel_spent=spent, state_before=before, state_after=full(nxt),
                outcome=outcome, belief=belief.marginals(),
                scan=obs and dict(cells=sorted(obs.cells), mine_hits=sorted(obs.mine_hits),
                                  enemy_hits=sorted(obs.enemy_hits))))
        state = nxt
        if outcome:
            result.update(outcome=outcome, steps=t)
            break
    result["end"] = state.position
    return result


def evaluate(world: World, settings: Settings, seeds, max_steps=400, workers: int | None = None) -> dict:
    """Run one mission per seed, in parallel, and summarise them."""
    seeds = list(seeds)
    with ProcessPoolExecutor(workers) as pool:
        runs = list(pool.map(partial(rollout, world, settings, max_steps=max_steps), seeds))
    outcomes = Counter(r["outcome"] for r in runs)
    return dict(
        episodes=len(runs), success_rate=outcomes["success"] / len(runs), outcomes=dict(outcomes),
        mean_steps=float(np.mean([r["steps"] for r in runs])),
        mean_fuel=float(np.mean([r["fuel"] for r in runs])),
        mean_scans=float(np.mean([r["scans"] for r in runs])),
        mean_deliveries=float(np.mean([r["trajectory"][-1][2].count(2) for r in runs])),
        runs=runs)
