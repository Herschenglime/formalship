"""Plan with hidden mines and enemies and a faulty radar, and report how the missions end.

    uv run formalship pomcp                                   # 20 missions on the default radar map
    uv run formalship pomcp --simulations 100 --particles 100 # think less, run faster
    uv run formalship pomcp --record out/radar.json           # save the first mission for `watch`
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.recording import save_recording
from ..common.world import Config, World, map_patrols
from .model import RadarConfig
from .simulate import Settings, evaluate, rollout

REPO = Path(__file__).resolve().parents[3]


def add_radar_arguments(ap):
    r = RadarConfig()
    ap.add_argument("--radar-detection", type=float, default=r.detection_prob)
    ap.add_argument("--radar-cost", type=int, default=r.scan_cost, help="fuel per scan")
    ap.add_argument("--radar-radius", type=int, default=r.radius, help="2 scans the 5x5 square around the ship")
    ap.add_argument("--radar-enabled", action=argparse.BooleanOptionalAction, default=True)


def main(argv=None, prog=None):
    s, r = Settings(), RadarConfig()
    ap = argparse.ArgumentParser(prog=prog, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=Path, default=REPO / "maps" / "pomcp_10x10.txt")
    ap.add_argument("--patrol", action="store_true", help="enemies move along the map's patrol lines")
    ap.add_argument("--no-guidance", action="store_true", help="search without domain knowledge, for comparison")
    ap.add_argument("--p-rough", type=float, default=0.2)
    ap.add_argument("--max-fuel", type=int, default=18)
    ap.add_argument("--capacity", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0, help="seed of the first mission; the next uses seed + 1, ...")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: one per core)")
    ap.add_argument("--particles", type=int, default=s.particles, help="threat layouts in the belief")
    ap.add_argument("--simulations", type=int, default=s.simulations, help="simulated missions per decision")
    ap.add_argument("--horizon", type=int, default=s.horizon, help="steps each simulation looks ahead")
    ap.add_argument("--exploration", type=float, default=s.exploration, help="UCT exploration constant")
    ap.add_argument("--scans-per-cell", type=int, default=s.scans_per_cell)
    ap.add_argument("--still-known", action="store_true", help="the ship knows the mines and still enemies")
    ap.add_argument("--reveal", action="store_true", help="tell the planner where every threat is, for comparison")
    add_radar_arguments(ap)
    ap.add_argument("--radar-false-positive", type=float, default=r.false_positive_prob)
    ap.add_argument("--record", type=Path, default=None, metavar="PATH", help="save the first mission for `watch`")
    args = ap.parse_args(argv)
    for name in ("episodes", "max_steps", "particles", "simulations", "horizon"):
        if getattr(args, name) < 1:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    try:
        radar = RadarConfig(args.radar_enabled, args.radar_detection, args.radar_false_positive,
                            args.radar_cost, args.radar_radius)
    except ValueError as e:
        ap.error(str(e))
    settings = Settings(particles=args.particles, simulations=args.simulations, horizon=args.horizon,
                        exploration=args.exploration, scans_per_cell=args.scans_per_cell,
                        radar=radar, still_known=args.still_known, reveal=args.reveal,
                        guidance=not args.no_guidance)
    text = args.map.read_text()
    world = World(Config(text, patrols=map_patrols(text) if args.patrol else {}, max_fuel=args.max_fuel,
                         p_rough=args.p_rough, cargo_capacity=args.capacity))

    print(f"{args.map.name}: {len(world.mines)} hidden mines, {len(world.enemy_starts)} hidden enemies")
    print(f"radar: {'on' if radar.enabled else 'off'}, radius {radar.radius}, detection {radar.detection_prob:.0%}, "
          f"false positives {radar.false_positive_prob:.0%}, {radar.scan_cost} fuel per scan")
    print(f"search: {settings.simulations} simulations per decision, horizon {settings.horizon}, "
          f"{settings.particles} particles\n")
    res = evaluate(world, settings, range(args.seed, args.seed + args.episodes), args.max_steps, args.workers)
    print(f"{res['episodes']} missions: {res['success_rate']:.1%} completed   {res['outcomes']}")
    print(f"means: {res['mean_steps']:.1f} steps, {res['mean_fuel']:.1f} fuel, {res['mean_scans']:.1f} scans, "
          f"{res['mean_deliveries']:.2f} of {world.K} deliveries")
    if args.record:
        run = rollout(world, settings, args.seed, args.max_steps, record=True)
        save_recording(args.record, world, run, "POMCP", radar=radar)
        print(f"Saved replay: {args.record} ({run['outcome']}, {run['steps']} steps)")


if __name__ == "__main__":
    main()
