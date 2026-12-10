"""The sweep runner and its metrics."""
import csv

import pytest

from formalship import Config, World, mapgen, sweep

SMALL = mapgen.Params(H=10, W=10, deliveries=1, enemies=1, zone_size=3, mines=2,
                      land_fraction=0.25, island_size=(5, 12), island_gap=1, fuel_budget=4, max_fuel=24)


@pytest.fixture(scope="module")
def world():
    return World(Config("H . . . .\n# . . E .", max_fuel=18))


@pytest.mark.parametrize("traj, outcome, expected", [
    ([((0, 1), 18, (), ((1, 4),)), ((0, 2), 16, (), ((1, 4),))], "success", True),   # 2 cells away
    ([((0, 1), 18, (), ((1, 4),))], "success", False),                                # 3 cells away
    ([((0, 1), 18, (), ((1, 4),))], "captured", True),
    ([((0, 1), 18, (), ((1, 4),)), ((0, 0), None, None, None)], "success", False),    # GOAL marker
], ids=["within one move of capture", "far", "captured", "goal marker ignored"])
def test_threat_encounter(world, traj, outcome, expected):
    assert sweep.threat_encounter(world, traj, outcome) == expected


@pytest.fixture(scope="module")
def rows():
    g = mapgen.generate(SMALL, 0)
    return sweep.evaluate_map(g.instance, SMALL, episodes=30, seed=0)


def test_one_row_per_policy(rows):
    assert [r["policy"] for r in rows] == list(sweep.POLICIES)


@pytest.mark.parametrize("key", ["success_rate", "threat_rate", "mean_steps", "mean_fuel",
                                 "solve_s", "pr_max", "start_in_attr"])
def test_rows_carry_every_metric(rows, key):
    assert all(key in r for r in rows)


def test_planner_always_succeeds_on_a_guaranteed_map(rows):
    """Monte Carlo check of the almost-sure claim."""
    planner = next(r for r in rows if r["policy"] == "planner")
    assert planner["start_in_attr"] and planner["success_rate"] == 1.0


def test_summary_averages_over_maps():
    rows = [dict(setting="k1", policy="planner", success_rate=1.0, threat_rate=0.0, mean_steps=10.0,
                 mean_fuel=20.0, solve_s=1.0),
            dict(setting="k1", policy="planner", success_rate=0.5, threat_rate=0.5, mean_steps=20.0,
                 mean_fuel=40.0, solve_s=3.0)]
    (s,) = sweep.summarize(rows)
    assert (s["maps"], s["success_rate"], s["mean_steps"], s["solve_s"]) == (2, 0.75, 15.0, 2.0)


def test_cli_writes_one_row_per_map_and_policy(tmp_path):
    out = tmp_path / "sweep.csv"
    sweep.main(["--seeds", "2", "--size", "10", "--deliveries", "1", "--enemies", "0", "1",
                "--zone-size", "3", "--mines", "2", "--land-fraction", "0.25", "--max-fuel", "24", "--island-gap", "1",
                "--episodes", "10", "--out", str(out)])
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * len(sweep.POLICIES)
    assert {r["enemies"] for r in rows} == {"0", "1"}
