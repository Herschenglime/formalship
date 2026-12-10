"""Solve the belief MDP for one hidden patrol and report how the missions end.

    uv run formalship belief                             # solve and simulate 1000 missions
    uv run formalship belief --no-radar-enabled          # the same ship without a radar
    uv run formalship belief --record out/belief.json    # save the first mission for `watch`
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..common.recording import save_recording
from ..common.world import Config, World, map_patrols
from ..pomcp.model import RadarConfig
from ..pomcp.run_pomcp import add_radar_arguments
from .simulate import evaluate, rollout
from .solver import BeliefMDP

REPO = Path(__file__).resolve().parents[3]


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, default=REPO / "maps" / "one_patrol_10x10.txt",
                    help="a map with exactly one patrol line")
    ap.add_argument("--max-fuel", type=int, default=18)
    ap.add_argument("--p-rough", type=float, default=0.2)
    ap.add_argument("--discount", type=float, default=0.99, help="how much the value of finishing shrinks per step")
    ap.add_argument("--resolution", type=int, default=8, help="beliefs are stored in steps of 1/RESOLUTION")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    add_radar_arguments(ap)
    ap.add_argument("--record", type=Path, default=None, metavar="PATH", help="save the first mission for `watch`")
    args = ap.parse_args(argv)
    text = args.map.read_text()
    world = World(Config(text, patrols=map_patrols(text), max_fuel=args.max_fuel, p_rough=args.p_rough))
    t = time.perf_counter()
    try:
        radar = RadarConfig(args.radar_enabled, args.radar_detection, 0.0, args.radar_cost, args.radar_radius)
        model = BeliefMDP(world, radar, args.resolution, args.discount)
    except ValueError as e:
        ap.error(str(e))
    print(f"{args.map.name}: one hidden patrol over {len(model.cells)} cells")
    print(f"solved {model.mdp.n:,} known states x {len(model.grid.points):,} beliefs in "
          f"{time.perf_counter() - t:.0f}s ({model.sweeps} sweeps)\n")
    res = evaluate(world, model, range(args.seed, args.seed + args.episodes), args.max_steps)
    print(f"{res['episodes']} missions: {res['success_rate']:.1%} completed   {res['outcomes']}")
    print(f"means: {res['mean_steps']:.1f} steps, {res['mean_fuel']:.1f} fuel, {res['mean_scans']:.1f} scans")
    print(f"expected discounted value: {res['achieved']:.3f} simulated, at most {res['bound']:.3f} possible")
    print("most scans from:", ", ".join(f"({r}, {c}) x{n}" for r, c, n in
                                         sorted(res["scanned_from"], key=lambda x: -x[2])[:5]) or "never")
    if args.record:
        run = rollout(world, model, args.seed, args.max_steps, record=True)
        save_recording(args.record, world, run, "Belief MDP", radar=radar)
        print(f"Saved replay: {args.record} ({run['outcome']}, {run['steps']} steps)")


if __name__ == "__main__":
    main()
