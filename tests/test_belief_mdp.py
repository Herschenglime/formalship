"""The belief MDP for one hidden patrol: the grid, the belief update, the values and the policy."""
import numpy as np
import pytest

from formalship import Config, World, map_patrols
from formalship.belief_mdp.simulate import evaluate, rollout
from formalship.belief_mdp.solver import ACTIONS, BeliefGrid, BeliefMDP
from formalship.pomcp.belief import Belief
from formalship.pomcp.model import SCAN, Observation, RadarConfig, patrol_routes, public_world, scan_cells

from conftest import MAPS


def load(**cfg) -> World:
    text = (MAPS / "one_patrol_10x10.txt").read_text()
    return World(Config(text, patrols=map_patrols(text), **cfg))


@pytest.fixture(scope="module")
def one_patrol() -> World:
    return load()


@pytest.fixture(scope="module")
def model(one_patrol) -> BeliefMDP:
    return BeliefMDP(one_patrol, resolution=4)


class TestGrid:
    def test_has_every_belief_of_that_resolution(self):
        grid = BeliefGrid(3, 4)
        assert len(grid.points) == 15 and np.allclose(grid.points.sum(axis=1), 1)

    @pytest.mark.parametrize("seed", range(20))
    def test_weights_average_to_the_belief(self, seed):
        grid, b = BeliefGrid(5, 8), np.random.default_rng(seed).dirichlet(np.ones(5) * 0.5)
        weights = grid.weights(b)
        assert sum(w for _, w in weights) == pytest.approx(1) and all(w > 0 for _, w in weights)
        assert sum(w * grid.points[i] for i, w in weights) == pytest.approx(b)

    def test_a_grid_point_is_its_own_weight(self):
        grid = BeliefGrid(4, 5)
        assert all(grid.weights(p) == [(i, pytest.approx(1.0))] for i, p in enumerate(grid.points))


class TestBeliefUpdate:
    @pytest.mark.parametrize("scanned", [False, True])
    def test_probabilities_add_up_to_not_being_captured(self, model, scanned):
        b = model.start_belief()
        safe = [c for c in model.cells if not model.known.captured((5, 1), (c,))]
        expected = sum((b @ model.move)[model.cells.index(c)] for c in safe)
        assert sum(p for p, _, _ in model.posteriors(b, (5, 1), scanned)) == pytest.approx(expected)

    @pytest.mark.parametrize("hit", [None, 0, 1])
    def test_agrees_with_the_filter_used_by_pomcp(self, one_patrol, model, hit):
        """Two separate implementations of Bayes' rule, after a step to (4, 1) and a scan there."""
        position, public = (4, 1), public_world(one_patrol)
        other = Belief(public, 0, 0, 1, RadarConfig(), np.random.default_rng(0), patrol_routes(one_patrol))
        other.predict()
        other.add_visit(position)
        hits = frozenset() if hit is None else frozenset({model.cells[hit]})
        other.add_scan(Observation(scan_cells(public, position, 2), frozenset(), hits))
        mine = next(b for _, b, seen in model.posteriors(model.start_belief(), position, True) if seen == hit)
        assert [other.patrols[0].get(c, 0) for c in model.cells] == pytest.approx(mine.tolist())


class TestValues:
    @pytest.mark.parametrize("position, fuel", [((0, 0), 18), ((3, 1), 9), ((4, 1), 12)])
    def test_satisfies_the_bellman_equation(self, model, position, fuel):
        """At a grid belief, the value is the best action's expected value, worked out from the rules."""
        w, b, cargo = model.known, model.grid.points[7], (0, 0)
        values = []
        for a, name in enumerate(ACTIONS):
            if not model.allowed[a, model.index[position, fuel, cargo]]:
                continue
            after = ([(1.0, position, w.cfg.max_fuel if position in w.refuel else fuel - 1, 1)] if name == SCAN
                     else w.vessel_outcomes(position, fuel, name))
            values.append(model.discount * sum(
                p * q * model.value((cell, f, w.next_cargo(cargo, cell)), post)
                for p, cell, f, _ in after for q, post, _ in model.posteriors(b, cell, name == SCAN)))
        assert len(values) > 1 and model.value((position, fuel, cargo), b) == pytest.approx(max(values), abs=1e-5)

    def test_knowing_more_is_never_worse(self, model):
        """The value is convex: the average over known positions is at least the value of not knowing."""
        for state in list(model.index)[::400]:
            known = np.mean([model.value(state, row) for row in np.eye(len(model.cells))])
            assert known >= model.value(state, model.start_belief()) - 1e-6

    def test_radar_is_worth_having(self, one_patrol, model):
        blind = BeliefMDP(one_patrol, RadarConfig(enabled=False), resolution=4)
        start = (one_patrol.home, 18, (0, 0))
        assert model.value(start, model.start_belief()) > blind.value(start, blind.start_belief()) + 0.02

    def test_a_finer_grid_gives_a_tighter_bound(self, one_patrol, model):
        start = (one_patrol.home, 18, (0, 0))
        finer = BeliefMDP(one_patrol, resolution=8)      # a multiple of 4, so it contains the coarser grid
        assert finer.value(start, finer.start_belief()) <= model.value(start, model.start_belief()) + 1e-6


@pytest.fixture(scope="module")
def result(one_patrol, model):
    return evaluate(one_patrol, model, range(300))


class TestPolicy:
    def test_the_bound_holds_in_simulation(self, result):
        assert result["achieved"] <= result["bound"] + 4 * 0.5 / np.sqrt(300)

    def test_known_dangers_never_end_a_mission(self, result):
        """Fuel, cargo and mines are covered by Win(G ¬bad). Only the hidden patrol can win."""
        assert set(result["outcomes"]) <= {"success", "captured", "timeout"}

    def test_it_chooses_to_scan(self, result):
        assert result["mean_scans"] > 0.5

    def test_a_blind_ship_cannot_scan(self, one_patrol):
        blind = BeliefMDP(one_patrol, RadarConfig(enabled=False), resolution=2)
        assert not blind.allowed[-1].any() and rollout(one_patrol, blind, 0)["scans"] == 0

    def test_recording_does_not_change_the_mission(self, one_patrol, model):
        plain, recorded = (rollout(one_patrol, model, 1, record=r) for r in (False, True))
        assert plain["trajectory"] == recorded["trajectory"]
        assert sum(t["action"] == SCAN for t in recorded["transitions"]) == recorded["scans"]


@pytest.mark.parametrize("patrols, message", [
    ({}, "exactly one"), ({0: [(4, 5), (4, 4)], 1: [(6, 4), (6, 3)]}, "exactly one")], ids=["none", "two"])
def test_other_numbers_of_patrols_are_rejected(default_map, patrols, message):
    with pytest.raises(ValueError, match=message):
        BeliefMDP(World(Config(default_map, patrols=patrols)), resolution=2)


def test_false_positives_are_rejected(one_patrol):
    with pytest.raises(ValueError, match="false positives"):
        BeliefMDP(one_patrol, RadarConfig(false_positive_prob=0.1), resolution=2)
