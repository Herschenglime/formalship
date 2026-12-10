"""Save a mission to JSON and load it back, for `formalship watch`. Both planners use this format."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .world import Config, World

FORMAT = "mission-replay"
VERSION = 2


def _state_to_json(state) -> dict:
    pos, fuel, cargo, enemies = state
    return {"position": pos, "fuel": fuel, "cargo": cargo, "enemies": enemies}


def _state_from_json(s) -> tuple:
    return (tuple(s["position"]), s["fuel"], tuple(s["cargo"]), tuple(map(tuple, s["enemies"])))


def save_recording(path, world: World, run: dict, planner: str, radar=None) -> Path:
    """Write a run made by `rollout(..., record=True)` of either planner, with everything needed
    to draw it later. `radar` is the POMCP planner's RadarConfig."""
    if "transitions" not in run:
        raise ValueError("run must come from rollout(..., record=True)")
    run = {k: v for k, v in run.items() if k != "trajectory"}
    run["initial_state"] = _state_to_json(run["initial_state"])
    run["transitions"] = [{**t, "state_before": _state_to_json(t["state_before"]),
                           "state_after": _state_to_json(t["state_after"])} for t in run["transitions"]]
    payload = {"format": FORMAT, "version": VERSION, "planner": planner, "world": asdict(world.cfg),
               "radar": asdict(radar) if radar else None, "run": run}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return path


def load_recording(path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != FORMAT or payload.get("version") != VERSION:
        raise ValueError(f"{path} is not a version {VERSION} replay; record the mission again")
    return payload


def make_world(payload) -> World:
    """The recorded World, rebuilt without the original map file."""
    cfg = dict(payload["world"])
    cfg["patrols"] = {int(i): [tuple(c) for c in cells] for i, cells in cfg["patrols"].items()}
    cfg["homes"] = [tuple(c) for c in cfg["homes"]]
    return World(Config(**cfg))


def replay_states(payload) -> list[tuple]:
    """The initial state and the state after every step, as (position, fuel, cargo, enemies)."""
    run = payload["run"]
    return [_state_from_json(run["initial_state"])] + [_state_from_json(t["state_after"]) for t in run["transitions"]]
