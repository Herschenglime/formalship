"""Sweep runner: `formalship sweep`.

Generates maps for every combination of the swept settings and seeds, solves each one, and runs
Monte Carlo missions for the planner and the baselines. Reports the mission success rate, threat-encounter rate, steps to completion, and solver runtime.

Policies:
    planner        switching policy: min-fuel over A_safe inside Attr(F), MaxSat outside
    greedy         nearest-task-first shortest-path routing that ignores fuel
    greedy-refuel  the same, routing through refuel ports by expected fuel cost

Threat encounter (our definition): the mission ends in capture, or the
ship is at some step within one move of capture range of an enemy (Chebyshev distance
<= capture radius + 1).
"""
from __future__ import annotations

import csv
import itertools
import time
from pathlib import Path

import numpy as np

from . import mapgen, simulate, solvers
from .factored import FactoredProductMDP
from ..common.world import World, map_patrols

POLICIES = ("planner", "greedy", "greedy-refuel")
METRICS = ("success_rate", "threat_rate", "mean_steps", "mean_fuel", "solve_s")


def threat_encounter(world: World, trajectory, outcome: str) -> bool:
    if outcome == "captured":
        return True
    near = world.cfg.capture_radius + 1
    for pos, _, _, enemies in trajectory:
        if enemies is None:  # the GOAL marker at the end of a successful run
            continue
        if any(max(abs(pos[0] - e[0]), abs(pos[1] - e[1])) <= near for e in enemies):
            return True
    return False


def evaluate_map(text: str, p: mapgen.Params, episodes: int, seed: int = 0, max_steps: int = 400):
    """Solve one map (factored product) and simulate every policy. One dict per policy."""
    world = World(p.config(text, patrols=map_patrols(text)))
    t0 = time.perf_counter()
    mdp = FactoredProductMDP(world)
    syn = solvers.synthesize(mdp)
    solve_s = time.perf_counter() - t0
    policies = {
        "planner": simulate.table_policy(mdp, syn.policy),
        "greedy": simulate.greedy_policy(mdp, fuel_aware=False),
        "greedy-refuel": simulate.greedy_policy(mdp, fuel_aware=True),
    }
    rows = []
    for name in POLICIES:
        rng = np.random.default_rng(seed)
        runs = [simulate.rollout(mdp, policies[name], rng, max_steps) for _ in range(episodes)]
        ok = [r for r in runs if r["outcome"] == "success"]
        rows.append(dict(
            policy=name,
            success_rate=len(ok) / episodes,
            threat_rate=sum(threat_encounter(world, r["trajectory"], r["outcome"]) for r in runs) / episodes,
            mean_steps=float(np.mean([r["steps"] for r in ok])) if ok else float("nan"),
            mean_fuel=float(np.mean([r["fuel"] for r in ok])) if ok else float("nan"),
            solve_s=solve_s,
            pr_max=float(syn.ms.pr_max[mdp.s0]),
            start_in_attr=bool(syn.at.attr[mdp.s0]),
            outcomes=";".join(f"{k}={sum(r['outcome'] == k for r in runs)}"
                              for k in sorted({r["outcome"] for r in runs})),
        ))
    return rows


def summarize(rows):
    """Mean of each metric over the maps of each (setting, policy); NaNs (no success) skipped."""
    groups = {}
    for r in rows:
        groups.setdefault((r["setting"], r["policy"]), []).append(r)
    out = []
    for (setting, policy), rs in groups.items():
        s = dict(setting=setting, policy=policy, maps=len(rs))
        for m in METRICS:
            vals = [float(r[m]) for r in rs if not np.isnan(float(r[m]))]
            s[m] = float(np.mean(vals)) if vals else float("nan")
        out.append(s)
    return out


def main(argv=None, prog=None) -> None:
    """Sweep generated maps over settings and report the evaluation metrics:
    `formalship sweep --seeds 10 --enemies 1 2 --deliveries 1 2 --out out/sweep.csv`."""
    import argparse

    d = mapgen.Params()
    ap = argparse.ArgumentParser(prog=prog, description=main.__doc__)
    ap.add_argument("--seeds", type=int, default=5, help="maps per setting (seeds 0..N-1)")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--size", type=int, nargs="+", default=[d.H])
    ap.add_argument("--deliveries", type=int, nargs="+", default=[d.deliveries])
    ap.add_argument("--enemies", type=int, nargs="+", default=[d.enemies])
    ap.add_argument("--zone-size", type=int, default=d.zone_size)
    ap.add_argument("--mines", type=int, default=d.mines)
    ap.add_argument("--land-fraction", type=float, default=d.land_fraction)
    ap.add_argument("--island-size", type=int, nargs=2, default=list(d.island_size), metavar=("MIN", "MAX"))
    ap.add_argument("--island-gap", type=int, default=d.island_gap)
    ap.add_argument("--max-fuel", type=int, default=None)
    ap.add_argument("--min-pr", type=float, default=d.min_pr)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("out/sweep.csv"))
    ap.add_argument("--save-maps", type=Path, default=None, help="also write each map here")
    a = ap.parse_args(argv)

    rows = []
    for size, k, e in itertools.product(a.size, a.deliveries, a.enemies):
        p = mapgen.Params(H=size, W=size, deliveries=k, enemies=e, zone_size=a.zone_size, mines=a.mines,
                          land_fraction=a.land_fraction, island_size=tuple(a.island_size),
                          island_gap=a.island_gap, max_fuel=a.max_fuel, min_pr=a.min_pr)
        setting = f"{size}x{size} k{k} e{e}"
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            t0 = time.perf_counter()
            g = mapgen.generate(p, seed)
            gen_s = time.perf_counter() - t0
            if a.save_maps:
                a.save_maps.mkdir(parents=True, exist_ok=True)
                (a.save_maps / f"{size}x{size}_{g.name}_home_{g.home[0]}_{g.home[1]}.txt").write_text(g.instance)
            for r in evaluate_map(g.instance, p, a.episodes, seed=seed):
                rows.append(dict(setting=setting, size=size, deliveries=k, enemies=e, seed=seed,
                                 home=f"{g.home[0]},{g.home[1]}", gen_s=round(gen_s, 2), **r))
            print(f"{setting} seed {seed}: " + ", ".join(
                f"{r['policy']} {r['success_rate']:.0%}" for r in rows[-len(POLICIES):]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {a.out}\n")
    print(f"{'setting':16s} {'policy':14s} {'maps':>4s} {'success':>8s} {'threat':>7s} "
          f"{'steps':>7s} {'fuel':>7s} {'solve s':>8s}")
    for s in summarize(rows):
        print(f"{s['setting']:16s} {s['policy']:14s} {s['maps']:4d} {s['success_rate']:8.1%} "
              f"{s['threat_rate']:7.1%} {s['mean_steps']:7.1f} {s['mean_fuel']:7.1f} {s['solve_s']:8.2f}")
