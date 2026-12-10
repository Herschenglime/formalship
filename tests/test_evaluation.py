"""The experiments behind the results, and the figures drawn from them."""
import json

import numpy as np
import pytest
from PIL import Image

from formalship import FactoredProductMDP, solvers
from formalship.evaluation import experiments, figures

BINOMIAL_4_SIGMA = 4 * 0.5 / np.sqrt(100)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A small run of the fully observable experiments, and made-up radar results."""
    d = tmp_path_factory.mktemp("data")
    experiments.main(["policies", "routes", "--missions", "100", "--out", str(d)])
    rows = [experiments._planner_and_heuristic(20, "default", experiments.DEFAULT_MAP, t) for t in (13, 18)]
    (d / "tank.json").write_text(json.dumps(rows))

    def row(label, success, **kw):
        return dict(label=label, episodes=10, mean_scans=4.0, outcomes=dict(success=success, captured=10 - success), **kw)
    (d / "radar.json").write_text(json.dumps([row("no radar", 1), row("radar", 8), row("told every threat", 10)]))
    (d / "layouts.json").write_text(json.dumps({"radar": row("", 7), "told every threat": row("", 10)}))
    (d / "unsafe.json").write_text(json.dumps(
        [dict(map=f"Map {i}", tank=24, planner=row("", 8), heuristic=row("", 1)) for i in (1, 2, 3)]))
    (d / "patrols.json").write_text((d / "radar.json").read_text())
    (d / "one_patrol.json").write_text(json.dumps(
        [row(f"{p}, {r}", 5, scanned_from=[[4, 1, 9], [8, 2, 3]]) for p in ("belief MDP", "POMCP") for r in ("radar", "no radar")]
        + [row("MDP, patrol visible", 10)]))
    for name in ("scanning", "tradeoff"):
        (d / f"{name}.json").write_text(json.dumps(dict(
            scan_cost=[row("", 8, value=1), row("", 5, value=4)], no_radar=row("", 1),
            detection_prob=[row("", 5, value=0.5), row("", 9, value=1.0)])))
    experiments.record_missions(d, max_steps=6)
    return d


class TestExperiments:
    def test_guaranteed_policies_complete_every_mission(self, data):
        rows = {r["policy"]: r for r in json.loads((data / "policies.json").read_text())}
        assert all(rows[p]["outcomes"] == {"success": 100} for p in ("Min-fuel", "Softmax", "APre witness"))
        assert rows["Greedy nearest"]["outcomes"] == {"stranded": 100} and rows["Greedy nearest"]["steps"] is None

    def test_prediction_matches_simulation(self):
        """Tank 14 is below the guarantee, so MaxSat's predicted probability is put to the test."""
        row = experiments._planner_and_heuristic(100, "default", experiments.DEFAULT_MAP, 14)
        assert not row["guaranteed"]
        assert row["planner"]["outcomes"]["success"] / 100 == pytest.approx(row["predicted"], abs=BINOMIAL_4_SIGMA)

    def test_every_failed_mission_has_an_end_cell(self, data):
        d = json.loads((data / "routes.json").read_text())["heuristic"]
        assert sum(n for *_, n in d["ends"]) == 100 - d["outcomes"]["success"]

    def test_random_layouts_can_be_won(self):
        world = experiments.random_layout(1, max_fuel=100)
        mdp = FactoredProductMDP(world)
        assert (len(world.mines), len(world.enemy_starts)) == (3, 3)
        assert solvers.almost_sure_attractor(mdp, mdp.goal_mask()).attr[mdp.s0]

    def test_unknown_names_are_rejected(self, capsys):
        with pytest.raises(SystemExit):
            experiments.main(["nonsense"])
        assert "unknown experiment: nonsense" in capsys.readouterr().err


@pytest.mark.parametrize("name", figures.CHARTS)
@pytest.mark.parametrize("theme", [figures.LIGHT, figures.DARK], ids=lambda t: t.name)
def test_chart_is_drawn_on_the_theme_background(data, tmp_path, name, theme):
    figures.main([name, "--data", str(data), "--out", str(tmp_path)])
    with Image.open(tmp_path / theme.name / f"{name}.png") as img:
        corner = img.convert("RGB").getpixel((img.width - 1, 0))
    assert "#%02x%02x%02x" % corner == theme.surface


@pytest.mark.parametrize("name", figures.ANIMATIONS)
def test_animation_has_one_frame_per_step(data, tmp_path, name):
    figures.main([name, "--data", str(data), "--out", str(tmp_path)])
    with Image.open(tmp_path / "dark" / f"{name}.gif") as gif:
        assert 1 < gif.n_frames <= 7      # identical frames are merged


def test_threats_are_faint_until_found(radar_map):
    world = experiments.load_map(experiments.RADAR_MAP, patrol=False)
    state, nothing = (world.home, 18, (0, 0), tuple(world.enemy_starts)), dict(mines=[], enemies=[])
    mine = next(iter(world.mines))
    r, c = (v * 32 for v in mine)
    hidden, found = (figures.belief_map(world, state, nothing, f)[r:r + 32, c:c + 32].astype(int)
                     for f in (set(), {mine}))
    assert (hidden != found).any() and hidden[16, 16].sum() > found[16, 16].sum()
