"""Run the missions behind every figure and table, and save the results as JSON.

    uv run formalship experiments                 # everything (about 45 minutes on 24 cores)
    uv run formalship experiments tank policies   # only these
    uv run formalship experiments --missions 10   # a quick look

Each experiment writes one file to results/data/. `formalship figures` draws from those files.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ..belief_mdp import simulate as belief_simulate
from ..belief_mdp.solver import BeliefMDP
from ..common.recording import save_recording
from ..common.world import Config, World, map_patrols
from ..mdp import simulate, solvers
from ..mdp.factored import FactoredProductMDP
from ..mdp.product_mdp import ProductMDP
from ..pomcp.model import RadarConfig, threat_cells
from ..pomcp.simulate import Settings, evaluate
from ..pomcp.simulate import rollout as radar_rollout

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "results" / "data"
DEFAULT_MAP, RADAR_MAP = REPO / "maps" / "default_10x10.txt", REPO / "maps" / "pomcp_10x10.txt"
PATROL_MAP, ONE_PATROL_MAP = REPO / "maps" / "radar_patrol_10x10.txt", REPO / "maps" / "one_patrol_10x10.txt"
TANK = 18               # the default tank, used for both planners unless stated
MAX_STEPS = 1500        # high enough that a slow mission is not counted as a failure
RADAR_STEPS = 600       # radar missions are slow to simulate, and completed ones take 100 to 200 steps
FRESH_SEED = 1000       # radar missions start here; lower seeds were used while tuning


def load_map(path, patrol=True, **cfg) -> World:
    text = Path(path).read_text()
    return World(Config(text, patrols=map_patrols(text) if patrol else {}, **cfg))


def _summary(runs) -> dict:
    """Outcome counts, and mean steps and fuel over the missions that were completed."""
    done = [r for r in runs if r["outcome"] == "success"]
    mean = {k: float(np.mean([r[k] for r in done])) if done else None for k in ("steps", "fuel")}
    return dict(missions=len(runs), outcomes=dict(Counter(r["outcome"] for r in runs)), **mean)


def _missions(mdp, policy, n, seed=0) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [simulate.rollout(mdp, policy, rng, MAX_STEPS) for _ in range(n)]


def _planner_and_heuristic(n, label, path, tank, factored=False) -> dict:
    """Our planner and the refuel heuristic on one map with one tank size."""
    world = load_map(path, max_fuel=tank)
    mdp = (FactoredProductMDP if factored else ProductMDP)(world)
    syn = solvers.synthesize(mdp)
    return dict(map=label, tank=tank, guaranteed=bool(syn.at.attr[mdp.s0]), predicted=float(syn.ms.pr_max[mdp.s0]),
                planner=_summary(_missions(mdp, simulate.table_policy(mdp, syn.policy), n)),
                heuristic=_summary(_missions(mdp, simulate.greedy_policy(mdp, fuel_aware=True), n)))


# ------------------------------------------------------------------ fully observable
def policies(n=1000) -> list[dict]:
    """Every policy on the default map with patrols."""
    mdp = ProductMDP(load_map(DEFAULT_MAP))
    F, syn = mdp.goal_mask(), solvers.synthesize(mdp)
    _, probs = solvers.softmax_policy(mdp, syn.at.safe, F, tau=0.5)
    table = {
        "Min-fuel": simulate.table_policy(mdp, syn.policy),
        "Softmax": simulate.switching_stochastic_policy(mdp, probs, syn.at.attr, syn.ms.policy,
                                                        np.random.default_rng(1)),
        "APre witness": simulate.table_policy(
            mdp, solvers.switching_policy(syn.at.witness, syn.at.attr, syn.ms.policy)),
        "Greedy + refuel": simulate.greedy_policy(mdp, fuel_aware=True),
        "Greedy nearest": simulate.greedy_policy(mdp, fuel_aware=False),
    }
    return [dict(policy=name, **_summary(_missions(mdp, pi, n))) for name, pi in table.items()]


def tank(n=1000) -> list[dict]:
    """The default map with patrols, for every tank size from 9 to 24."""
    with ProcessPoolExecutor() as pool:
        return list(pool.map(partial(_planner_and_heuristic, n, "default", DEFAULT_MAP), range(9, 25)))


def unsafe(n=500) -> list[dict]:
    """The generated 16x16 maps with tanks too small for the guarantee they were built with."""
    paths = sorted((REPO / "maps" / "generated").glob("*.txt"))
    jobs = [(f"Map {i + 1}", p, t) for t in (24, 27) for i, p in enumerate(paths)]
    with ProcessPoolExecutor() as pool:
        return list(pool.map(partial(_planner_and_heuristic, n, factored=True), *zip(*jobs)))


def routes(n=1000) -> dict:
    """Where missions sail and where they end, for our planner and the refuel heuristic."""
    mdp = ProductMDP(load_map(DEFAULT_MAP))
    out = {}
    for name, pi in (("planner", simulate.table_policy(mdp, solvers.synthesize(mdp).policy)),
                     ("heuristic", simulate.greedy_policy(mdp, fuel_aware=True))):
        runs, legs, ends = _missions(mdp, pi, n), Counter(), Counter()
        for r in runs:
            cells = [s[0] for s in r["trajectory"]]
            if r["outcome"] != "success":
                cells.append(r["end"])
                ends[r["outcome"], r["end"]] += 1
            legs.update({tuple(sorted(leg)) for leg in zip(cells, cells[1:]) if leg[0] != leg[1]})
        out[name] = dict(_summary(runs), legs=[(*a, *b, k / n) for (a, b), k in sorted(legs.items())],
                         ends=[(outcome, *cell, k) for (outcome, cell), k in sorted(ends.items())])
    return out


# ------------------------------------------------------------------ hidden threats
def _radar_row(label, world, settings, n) -> dict:
    res = evaluate(world, settings, range(FRESH_SEED, FRESH_SEED + n), max_steps=RADAR_STEPS)
    row = {k: v for k, v in res.items() if k != "runs"}
    print(f"    {label}: {res['success_rate']:.0%} {res['outcomes']}", flush=True)
    return dict(label=label, tank=world.cfg.max_fuel, **row)


def _belief_row(label, world, n, radar=RadarConfig(), **kw) -> dict:
    """Solve the belief MDP and simulate its policy."""
    t = time.perf_counter()
    model = BeliefMDP(world, radar, **kw)
    solved = time.perf_counter() - t
    res = belief_simulate.evaluate(world, model, range(FRESH_SEED, FRESH_SEED + n), RADAR_STEPS)
    row = {k: v for k, v in res.items() if k != "runs"}
    print(f"    {label}: {res['success_rate']:.0%} {res['outcomes']} bound {res['bound']:.3f} "
          f"achieved {res['achieved']:.3f}", flush=True)
    return dict(label=label, tank=world.cfg.max_fuel, solve_seconds=solved, **row)


def one_patrol(n=1000) -> list[dict]:
    """One hidden patrol, everything else known: the belief MDP and POMCP on the same problem. POMCP is
    much slower, so it runs a fifth of the missions."""
    world, s = load_map(ONE_PATROL_MAP, max_fuel=TANK), Settings(still_known=True)
    off, few = RadarConfig(enabled=False), max(n // 5, 1)
    visible = _planner_and_heuristic(n, "one patrol", ONE_PATROL_MAP, TANK)
    return [_belief_row("belief MDP, radar", world, n), _belief_row("belief MDP, no radar", world, n, off),
            _radar_row("POMCP, radar", world, s, few), _radar_row("POMCP, no radar", world, replace(s, radar=off), few),
            _radar_row("POMCP, told the position", world, replace(s, reveal=True), few),
            dict(label="MDP, patrol visible", **visible["planner"]),
            dict(label="refuel heuristic, patrol visible", **visible["heuristic"])]


def tradeoff(n=1000) -> dict:
    """What scanning is worth to the belief MDP as scans cost more fuel or detect less."""
    world, r = load_map(ONE_PATROL_MAP, max_fuel=TANK), RadarConfig()

    def vary(name, values):
        return [dict(_belief_row(f"{name} {v}", world, n, replace(r, **{name: v})), value=v) for v in values]
    return dict(scan_cost=vary("scan_cost", (0, 1, 2, 4, 8)),
                detection_prob=vary("detection_prob", (0.25, 0.5, 0.7, 0.85, 1.0)),
                no_radar=_belief_row("no radar", world, n, replace(r, enabled=False)))


def accuracy(n=1000) -> list[dict]:
    """How the belief MDP's grid and discount affect the result."""
    world = load_map(ONE_PATROL_MAP, max_fuel=TANK)
    return [dict(_belief_row(f"discount {g}, grid {k}", world, n, discount=g, resolution=k), discount=g, resolution=k)
            for g, k in ((0.99, 4), (0.99, 8), (0.99, 12), (0.98, 8), (0.995, 8), (0.995, 12))]


def patrols(n=100) -> list[dict]:
    """The radar planner against patrols that cross its routes, with their positions hidden."""
    world, s = load_map(PATROL_MAP, max_fuel=TANK), Settings()
    return [_radar_row("radar", world, s, n),
            _radar_row("no radar", world, replace(s, radar=RadarConfig(enabled=False)), n),
            _radar_row("told every threat", world, replace(s, reveal=True), n),
            _radar_row("radar, no guidance", world, replace(s, guidance=False), n)]


def radar(n=100) -> list[dict]:
    """The radar planner with still enemies, on both maps and two tanks, against no radar, perfect
    knowledge, and a search without domain knowledge."""
    main, s = load_map(RADAR_MAP, patrol=False, max_fuel=TANK), Settings()
    no_radar = replace(s, radar=RadarConfig(enabled=False))
    return [
        _radar_row("radar", main, s, n),
        _radar_row("no radar", main, no_radar, n),
        _radar_row("told every threat", main, replace(s, reveal=True), n),
        _radar_row("radar, no guidance", main, replace(s, guidance=False), n),
        _radar_row("radar, 100-unit tank", load_map(RADAR_MAP, patrol=False, max_fuel=100), s, n),
        _radar_row("radar, default map", load_map(DEFAULT_MAP, patrol=False, max_fuel=TANK), s, n),
    ]


def scanning(n=60) -> dict:
    """What scanning is worth as scans cost more fuel or detect less."""
    world, s = load_map(RADAR_MAP, patrol=False, max_fuel=TANK), Settings()

    def vary(name, values):
        return [dict(_radar_row(f"{name} {v}", world, replace(s, radar=replace(s.radar, **{name: v})), n), value=v)
                for v in values]
    return dict(scan_cost=vary("scan_cost", (0, 1, 2, 4, 8)),
                detection_prob=vary("detection_prob", (0.5, 0.7, 0.85, 0.95, 1.0)),
                no_radar=_radar_row("no radar", world, replace(s, radar=RadarConfig(enabled=False)), n))


def random_layout(seed: int, max_fuel=TANK) -> World:
    """The radar map with its threats moved to random cells, such that a planner who can see them
    is sure to finish the mission."""
    base, rng = load_map(RADAR_MAP, patrol=False, max_fuel=max_fuel), np.random.default_rng(seed)
    cells, n_mines = threat_cells(base), len(base.mines)
    while True:
        picked = [cells[i] for i in rng.choice(len(cells), n_mines + len(base.enemy_starts), replace=False)]
        symbol = {c: "M" if i < n_mines else "E" for i, c in enumerate(picked)}
        rows = [[symbol.get((r, c), "." if ch in "ME" else ch) for c, ch in enumerate(row)]
                for r, row in enumerate(base.grid)]
        try:
            world = World(replace(base.cfg, map_text="\n".join(map(" ".join, rows))))
            mdp = FactoredProductMDP(world)
        except AssertionError:   # a mine in a port's entrance, or an enemy next to home
            continue
        if solvers.almost_sure_attractor(mdp, mdp.goal_mask()).attr[mdp.s0]:
            return world


def _layout_mission(settings, seed) -> dict:
    run = radar_rollout(random_layout(seed), settings, seed, RADAR_STEPS)
    return dict(seed=seed, outcome=run["outcome"], steps=run["steps"], scans=run["scans"])


def layouts(n=100) -> dict:
    """One mission on each of many random threat layouts, with the radar and with full knowledge."""
    seeds, out = range(FRESH_SEED, FRESH_SEED + n), {}
    for name, s in (("radar", Settings()), ("told every threat", Settings(reveal=True))):
        with ProcessPoolExecutor() as pool:
            runs = list(pool.map(partial(_layout_mission, s), seeds))
        out[name] = dict(missions=n, outcomes=dict(Counter(r["outcome"] for r in runs)), runs=runs)
        print(f"    {name}: {out[name]['outcomes']}", flush=True)
    return out


def record_missions(out: Path, max_steps=MAX_STEPS) -> None:
    """Record one mission of each planner, for the animations and the belief figure."""
    world = load_map(DEFAULT_MAP)
    mdp = ProductMDP(world)
    policy = simulate.table_policy(mdp, solvers.synthesize(mdp).policy)
    run = simulate.rollout(mdp, policy, np.random.default_rng(1), max_steps, record=True)
    save_recording(out / "mission_mdp.json", world, run, "Min-fuel switching policy")
    world, s = load_map(RADAR_MAP, patrol=False, max_fuel=TANK), Settings()
    run = radar_rollout(world, s, FRESH_SEED, max_steps, record=True)
    save_recording(out / "mission_radar.json", world, run, "POMCP", radar=s.radar)
    world, model = load_map(ONE_PATROL_MAP, max_fuel=TANK), BeliefMDP(load_map(ONE_PATROL_MAP, max_fuel=TANK))
    run = belief_simulate.rollout(world, model, FRESH_SEED, max_steps, record=True)
    save_recording(out / "mission_belief.json", world, run, "Belief MDP", radar=model.radar)


EXPERIMENTS = {f.__name__: f for f in (policies, tank, unsafe, routes, one_patrol, tradeoff, accuracy, patrols, radar, layouts, scanning)}
NAMES = (*EXPERIMENTS, "recordings")


def main(argv=None, prog=None) -> None:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="NAME", help=f"any of: {', '.join(NAMES)} (default: all)")
    ap.add_argument("--missions", type=int, default=None, help="missions per setting (default: depends on the experiment)")
    ap.add_argument("--out", type=Path, default=DATA)
    args = ap.parse_args(argv)
    if unknown := set(args.names) - set(NAMES):
        ap.error(f"unknown experiment: {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names or NAMES:
        print(f"{name} ...", flush=True)
        t = time.perf_counter()
        if name == "recordings":
            record_missions(args.out)
        else:
            result = EXPERIMENTS[name](**({"n": args.missions} if args.missions else {}))
            (args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
        print(f"{name} done in {time.perf_counter() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
