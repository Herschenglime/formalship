"""Replays: saved missions load back unchanged, and the viewer can show them."""
import json

import numpy as np
import pytest
from PIL import Image

from formalship import Config, World, simulate
from formalship.common import viewer
from formalship.common.recording import load_recording, make_world, replay_states, save_recording
from formalship.pomcp.model import RadarConfig
from formalship.pomcp.simulate import Settings
from formalship.pomcp.simulate import rollout as radar_rollout


@pytest.fixture(scope="module")
def mdp_run(solved):
    policy = simulate.table_policy(solved.mdp, solved.at.witness)
    return simulate.rollout(solved.mdp, policy, np.random.default_rng(7), max_steps=200, record=True)


@pytest.fixture(scope="module")
def radar_run(radar_map):
    """A recorded radar mission that includes at least one scan."""
    world = World(Config(radar_map, max_fuel=100))
    runs = (radar_rollout(world, Settings(20, 20, 10), seed, 15, record=True) for seed in range(20))
    return world, next(r for r in runs if r["scans"])


@pytest.fixture(scope="module")
def replays(tmp_path_factory, world, mdp_run, radar_run):
    d = tmp_path_factory.mktemp("replays")
    return {"mdp": load_recording(save_recording(d / "mdp.json", world, mdp_run, "Min-fuel")),
            "pomcp": load_recording(save_recording(d / "pomcp.json", *radar_run, "POMCP", radar=RadarConfig()))}


def test_states_survive_the_round_trip(replays, mdp_run, radar_run):
    for name, run in (("mdp", mdp_run), ("pomcp", radar_run[1])):
        assert replay_states(replays[name]) == [run["initial_state"]] + [t["state_after"] for t in run["transitions"]]


def test_a_successful_mission_ends_at_home(replays, world, mdp_run):
    assert mdp_run["outcome"] == "success"
    assert replay_states(replays["mdp"])[-1][0] == world.home == mdp_run["end"]


def test_the_whole_configuration_survives(tmp_path, default_map, mdp_run):
    cfg = Config(default_map, cargo_capacity=2, max_fuel=21, patrols={1: [(6, 3), (6, 4)]})
    path = save_recording(tmp_path / "r.json", World(cfg), mdp_run, "x")
    assert make_world(load_recording(path)).cfg == cfg


def test_scans_and_beliefs_are_recorded(replays):
    transitions = replays["pomcp"]["run"]["transitions"]
    assert [bool(t["scan"]) for t in transitions] == [t["action"] == "SCAN" for t in transitions]
    assert all(sum(p for *_, p in t["belief"]["mines"]) == pytest.approx(3) for t in transitions)


def test_old_replay_files_are_rejected(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"format_version": 1}))
    with pytest.raises(ValueError, match="record the mission again"):
        load_recording(path)


def test_a_run_without_transitions_is_rejected(tmp_path, world):
    with pytest.raises(ValueError, match="record=True"):
        save_recording(tmp_path / "r.json", world, {"outcome": "success"}, "x")


@pytest.mark.parametrize("name", ["mdp", "pomcp"])
class TestViewer:
    def test_one_frame_per_state(self, replays, name):
        assert len(viewer.frames(replays[name])) == len(replay_states(replays[name]))

    def test_info_shows_the_step_and_fuel(self, replays, name):
        states = replay_states(replays[name])
        lines = viewer.info(replays[name], states, 1)
        assert f"Fuel: {states[1][1]} / {replays[name]['world']['max_fuel']}" in lines
        assert f"Step: 1 / {replays[name]['run']['steps']}" in lines

    def test_status_ends_with_the_outcome(self, replays, name):
        states = replay_states(replays[name])
        assert replays[name]["run"]["outcome"] in viewer.status(replays[name], states, len(states) - 1, True)[0]


def test_watch_saves_a_gif(tmp_path, radar_run):
    path = save_recording(tmp_path / "r.json", *radar_run, "POMCP", radar=RadarConfig())
    viewer.main([str(path), "--gif", str(tmp_path / "r.gif")])
    with Image.open(tmp_path / "r.gif") as gif:
        assert gif.is_animated


def test_player_keys(monkeypatch, replays):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")
    player = viewer.Player(replays["pomcp"], "test")
    last = len(player.states) - 1
    for key, expected in ((pg.K_RIGHT, 1), (pg.K_LEFT, 0), (pg.K_LEFT, 0), (pg.K_END, last), (pg.K_HOME, 0)):
        assert player.key(key) and player.i == expected
    player.key(pg.K_SPACE)
    player.advance(viewer.STEP_MS)
    assert player.i == 1
    player.draw()
    assert not player.key(pg.K_ESCAPE)
    pg.quit()
