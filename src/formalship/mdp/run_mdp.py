"""The fully observable planner: build the product MDP, synthesise policies, evaluate them.

    uv run formalship mdp                             # stationary enemies
    uv run formalship mdp --patrol                    # enemies follow the map's patrol lines
    uv run formalship mdp --map maps/other.txt --p-rough 0.4 --capacity 2

Pipeline (see solvers.py for the lecture behind each step):
    Win(G ¬bad)  ->  Attr(F), F = {done}  ->  MaxSat outside Attr(F)
    ->  min-fuel / softmax over A_safe inside Attr(F)  ->  switching policy  ->  Monte Carlo
"""
import argparse
import time
from pathlib import Path

import numpy as np

from ..common.world import Config, World, map_patrols
from ..common import render
from ..common.recording import save_recording
from .factored import FactoredProductMDP
from .product_mdp import ProductMDP
from . import simulate, solvers, viz

REPO = Path(__file__).resolve().parents[3]


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, default=REPO / "maps" / "default_10x10.txt")
    ap.add_argument("--p-rough", type=float, default=0.2)
    ap.add_argument("--max-fuel", type=int, default=18)
    ap.add_argument("--capacity", type=int, default=1)
    ap.add_argument("--tau", type=float, default=0.5, help="softmax temperature")
    ap.add_argument("--patrol", action="store_true",
                    help="enemies patrol the cells given by the map's `patrol` lines (default: stationary)")
    ap.add_argument("--open-ports", action="store_true",
                    help="allow pass-through ports, for maps/open_ports_10x10.txt")
    ap.add_argument("--factored", action="store_true",
                    help="use the factored product (fast build; same MDP, see factored.py)")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--plot", type=Path, default=Path("out/mission.png"))
    ap.add_argument("--record", type=Path, default=None, 
                    help="save one exact rollout as a replay JSON for `formalship watch`")
    args = ap.parse_args(argv)

    map_text = args.map.read_text()
    patrols = map_patrols(map_text) if args.patrol else {}
    if args.patrol and not patrols:
        ap.error(f"--patrol: {args.map} has no `patrol` lines")
    cfg = Config(map_text, max_fuel=args.max_fuel, p_rough=args.p_rough,
                 cargo_capacity=args.capacity, patrols=patrols, dead_end_ports=not args.open_ports)
    world = World(cfg)
    print(viz.ascii_map(world), "\n")
    print(f"fuel: max {cfg.max_fuel}, calm {cfg.calm_cost}, rough {cfg.rough_cost} (p={cfg.p_rough}), "
          f"idle {cfg.idle_cost}; cargo capacity {cfg.cargo_capacity}\n")

    t0 = time.perf_counter()
    mdp = FactoredProductMDP(world) if args.factored else ProductMDP(world)
    kind = "grid states (factored)" if args.factored else "reachable states"
    print(f"Product MDP: {mdp.n:,} {kind} x {mdp.A} actions "
          f"({world.K} deliveries, {len(world.enemy_starts)} enemies)  built in {time.perf_counter() - t0:.2f}s")

    F = mdp.goal_mask()
    s0 = mdp.s0
    n_real = mdp.n - 2  # excluding the GOAL and FAIL sinks

    t0 = time.perf_counter()
    win_safe, _ = solvers.invariance_region(mdp, mdp.not_bad_mask())
    print(f"Win(G ¬bad), removal algorithm:        {win_safe[2:].sum():,}/{n_real:,} states  "
          f"({time.perf_counter() - t0:.2f}s)")

    t0 = time.perf_counter()
    at = solvers.almost_sure_attractor(mdp, F)
    print(f"Attr(F), nested fixed point over APre: {at.attr[2:].sum():,}/{n_real:,} states  "
          f"({time.perf_counter() - t0:.2f}s), max rank {at.rank.max()}")

    t0 = time.perf_counter()
    ms = solvers.maxsat(mdp, at.attr)
    print(f"MaxSat (gamma = 1): {ms.iterations} sweeps ({time.perf_counter() - t0:.2f}s)")
    print(f"Start state in Attr(F)? {bool(at.attr[s0])}   Pr_max(¬bad U done) from start = {ms.pr_max[s0]:.4f}")

    t0 = time.perf_counter()
    fuel, pi_fuel = solvers.min_fuel_policy(mdp, at.safe, F)
    print(f"Min-fuel over A_safe (tau -> 0): ({time.perf_counter() - t0:.2f}s)"
          + (f", expected fuel from start = {fuel[s0]:.2f}" if at.attr[s0] else ""))
    bound = solvers.softmax_tau_bound(mdp, at.safe, F)
    if args.tau >= bound:
        print(f"WARNING: tau={args.tau} is above the sufficient bound {bound:.3f}; "
              "the gamma = 1 softmax iteration may diverge.")
    t0 = time.perf_counter()
    _, probs = solvers.softmax_policy(mdp, at.safe, F, tau=args.tau)
    print(f"Softmax over A_safe (tau={args.tau}, bound {bound:.3f}): ({time.perf_counter() - t0:.2f}s)\n")

    pi_main = solvers.switching_policy(pi_fuel, at.attr, ms.policy)
    pi_witness = solvers.switching_policy(at.witness, at.attr, ms.policy)

    q0 = mdp.states[s0][2]
    first_pickup = tuple(1 if i == 0 else x for i, x in enumerate(q0))
    for q in [q0, first_pickup]:
        print(f"Policy slice, cargo status={q} (0=not picked, 1=carrying, 2=delivered), "
              "highest reachable fuel per cell; x = outside Attr(F)")
        print(viz.ascii_policy(mdp, pi_main, at.attr, q), "\n")

    rng = np.random.default_rng(1)
    policies = {
        "Switching: min-fuel | MaxSat": simulate.table_policy(mdp, pi_main),
        f"Switching: softmax {args.tau} | MaxSat": simulate.switching_stochastic_policy(
            mdp, probs, at.attr, ms.policy, rng),
        "Switching: APre witness | MaxSat": simulate.table_policy(mdp, pi_witness),
        "Greedy nearest-task": simulate.greedy_policy(mdp, fuel_aware=False),
        "Greedy + refuel heuristic": simulate.greedy_policy(mdp, fuel_aware=True),
    }
    print(f"Monte Carlo, {args.episodes} episodes each (Pr_max from start = {ms.pr_max[s0]:.4f})")
    print(f"{'policy':34s} {'success':>8s} {'steps':>7s} {'fuel':>7s}   failures")
    results = {}
    for name, pi in policies.items():
        r = simulate.evaluate(mdp, pi, n=args.episodes, seed=0, max_steps=args.max_steps)
        results[name] = r
        fails = {k: v for k, v in r["outcomes"].items() if k != "success"}
        print(f"{name:34s} {r['success_rate']:8.1%} {r['mean_steps']:7.1f} {r['mean_fuel']:7.1f}   {fails or '-'}")

    main_policy_name = next(iter(policies))
    ex = results[main_policy_name]["example"]

    if args.record:
        replay = simulate.rollout(mdp, policies[main_policy_name], np.random.default_rng(1),
                                  max_steps=args.max_steps, record=True)
        save_recording(args.record, world, replay, main_policy_name)
        print(f"Saved replay: {args.record} ({replay['outcome']}, {replay['steps']} steps)")

    args.plot.parent.mkdir(parents=True, exist_ok=True)
    render.mission_figure(world, ex["trajectory"], solvers.fuel_safety_region(world), args.plot,
                          title=f"{args.map.name}: switching policy (min-fuel | MaxSat)")
    print(f"\nSaved {args.plot}")


if __name__ == "__main__":
    main()
