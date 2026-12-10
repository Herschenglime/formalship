"""The radar planner: what it may know, what a step and a scan do, and the belief update."""
import random
from dataclasses import replace

import numpy as np
import pytest

from formalship import Config, World, map_patrols
from formalship.mdp.solvers import fuel_safety_region
from formalship.pomcp.model import (SCAN, Observation, PublicState, RadarConfig, Threats, patrol_routes,
                                    public_world, scan, scan_cells, step, still_enemies)
from formalship.pomcp.belief import Belief
from formalship.pomcp.planner import POMCP
from formalship.pomcp.simulate import Settings, evaluate, rollout

from conftest import MAPS

QUICK = Settings(particles=20, simulations=10, horizon=10)


@pytest.fixture(scope="module")
def radar_world(radar_map) -> World:
    return World(Config(radar_map, max_fuel=100))


@pytest.fixture(scope="module")
def public(radar_world) -> World:
    return public_world(radar_world)


@pytest.fixture(scope="module")
def patrol_world() -> World:
    text = (MAPS / "radar_patrol_10x10.txt").read_text()
    return World(Config(text, patrols=map_patrols(text)))


def start(world) -> PublicState:
    return PublicState(world.home, world.cfg.max_fuel, (0,) * world.K)


def truth(world) -> Threats:
    return Threats(frozenset(world.mines), tuple(world.enemy_starts))


class TestHiddenInformation:
    def test_public_world_has_no_threats(self, public):
        assert not public.mines and not public.enemy_starts

    def test_public_world_keeps_everything_else(self, radar_world, public):
        for name in ("land", "ports", "refuel", "home", "pickups", "dropoffs", "H", "W"):
            assert getattr(public, name) == getattr(radar_world, name)

    def test_moving_the_real_threats_does_not_change_the_first_decisions(self, radar_map):
        """Until a scan or the end of the mission, the planner has no way to tell two maps apart."""
        no_radar = replace(QUICK, radar=RadarConfig(enabled=False))
        moved = radar_map.replace("# . # . . M . . . #", "# . # . . . M . . #")
        a, b = (rollout(World(Config(m, max_fuel=100)), no_radar, seed=3, max_steps=8, record=True)
                for m in (radar_map, moved))
        assert [t["action"] for t in a["transitions"]] == [t["action"] for t in b["transitions"]]


class TestStep:
    @pytest.mark.parametrize("position, count", [((4, 4), 25), ((0, 0), 9), ((0, 4), 15)],
                             ids=["open water", "corner", "edge"])
    def test_scan_covers_a_square_clipped_at_the_edge(self, public, position, count):
        assert len(scan_cells(public, position, 2)) == count

    @pytest.mark.parametrize("detection, found", [(1.0, True), (0.0, False)])
    def test_scan_finds_threats_in_range_with_the_detection_probability(self, public, detection, found):
        threats = Threats(frozenset({(4, 5)}), ((5, 4), (9, 9)))
        obs = scan(public, (4, 4), threats, RadarConfig(detection_prob=detection), random.Random(0))
        assert obs.mine_hits == ({(4, 5)} if found else set())
        assert obs.enemy_hits == ({(5, 4)} if found else set())

    def test_scan_costs_fuel_and_stays_put(self, public):
        state = replace(start(public), position=(1, 0))
        nxt, obs, spent, outcome, _ = step(public, state, Threats(frozenset(), ()), SCAN,
                                           RadarConfig(scan_cost=2), random.Random(0))
        assert (nxt.position, nxt.fuel, spent, outcome) == ((1, 0), 98, 2, None) and obs is not None

    def test_scanning_in_a_port_refuels_like_waiting(self, public):
        state = replace(start(public), fuel=5)
        for action in (SCAN, "WAIT"):
            nxt = step(public, state, Threats(frozenset(), ()), action, RadarConfig(), random.Random(0))[0]
            assert nxt.fuel == public.cfg.max_fuel

    @pytest.mark.parametrize("threats, outcome", [
        (Threats(frozenset({(1, 0)}), ()), "mine"),
        (Threats(frozenset(), ((2, 1),)), "captured"),
        (Threats(frozenset(), ()), None),
    ], ids=["mine", "enemy in range", "clear"])
    def test_hidden_threats_decide_the_outcome(self, public, threats, outcome):
        assert step(public, start(public), threats, "S", RadarConfig(), random.Random(0))[3] == outcome

    @pytest.mark.parametrize("field", ["detection_prob", "false_positive_prob"])
    def test_probabilities_are_validated(self, field):
        with pytest.raises(ValueError):
            RadarConfig(**{field: 1.1})


def enemy_shares(belief) -> dict:
    return {(r, c): p for r, c, p in belief.marginals(20_000)["enemies"]}


class TestBelief:
    CORRIDOR = "H . . . . . ."   # home, then six water cells

    def belief(self, mines=0, enemies=1, radar=RadarConfig(detection_prob=0.8), grid=CORRIDOR, size=200):
        return Belief(World(Config(grid, capture_radius=0)), mines, enemies, size, radar, np.random.default_rng(0))

    def test_prior_has_the_right_number_of_distinct_threats(self, public):
        belief = Belief(public, 3, 3, 100, RadarConfig(), np.random.default_rng(2))
        assert all(len(t.mines) == 3 and len(t.mines | set(t.enemies)) == 6 for t in belief.particles)

    def test_a_miss_matches_bayes_rule(self):
        """One enemy in one of six cells; a scan of the first three finds nothing. By hand: the
        weights are 0.2 three times and 1 three times, so 0.2/3.6 and 1/3.6."""
        belief = self.belief()
        belief.add_scan(Observation(frozenset({(0, 1), (0, 2), (0, 3)}), frozenset(), frozenset()))
        share = enemy_shares(belief)
        assert share[0, 1] == pytest.approx(0.2 / 3.6, abs=0.01) and share[0, 5] == pytest.approx(1 / 3.6, abs=0.01)

    def test_two_misses_count_twice(self):
        belief = self.belief()
        for _ in range(2):
            belief.add_scan(Observation(frozenset({(0, 1)}), frozenset(), frozenset()))
        assert enemy_shares(belief)[0, 1] == pytest.approx(0.04 / 5.04, abs=0.005)

    def test_a_detection_is_never_forgotten(self):
        """The old planner lost earlier detections when a later scan ruled out every particle."""
        belief = self.belief(mines=1, enemies=2, size=20)
        belief.add_scan(Observation(frozenset({(0, 2)}), frozenset(), frozenset({(0, 2)})))
        for cell in ((0, 4), (0, 5), (0, 6)):
            belief.add_scan(Observation(frozenset({cell}), frozenset(), frozenset()))
        belief.add_scan(Observation(frozenset({(0, 6)}), frozenset({(0, 6)}), frozenset()))
        assert all((0, 2) in t.enemies and t.mines == {(0, 6)} for t in belief.particles)

    def test_surviving_a_cell_rules_out_threats_there(self):
        belief = self.belief(mines=1)
        belief.add_visit((0, 1))
        assert all((0, 1) not in t.mines and (0, 1) not in t.enemies for t in belief.particles)

    def test_surviving_rules_out_enemies_within_capture_range(self, public):
        belief = Belief(public, 0, 3, 200, RadarConfig(), np.random.default_rng(0))
        belief.add_visit((4, 4))
        assert not any(public.captured((4, 4), t.enemies) for t in belief.particles)

    def test_a_report_that_may_be_false_is_not_certain(self):
        """Detection 0.8, false positives 0.1. A hit on one of six cells: 8 against 5 others."""
        belief = self.belief(radar=RadarConfig(detection_prob=0.8, false_positive_prob=0.1))
        belief.add_scan(Observation(frozenset({(0, 1)}), frozenset(), frozenset({(0, 1)})))
        assert enemy_shares(belief)[0, 1] == pytest.approx(8 / 13, abs=0.015)

    def test_matches_enumeration(self):
        """Two mines and one enemy after mixed evidence, against the posterior by enumeration."""
        belief = self.belief(mines=2, enemies=1)
        belief.add_scan(Observation(frozenset({(0, 1), (0, 2)}), frozenset(), frozenset()))
        belief.add_scan(Observation(frozenset({(0, 2), (0, 3)}), frozenset({(0, 3)}), frozenset()))
        cells = [(0, c) for c in range(1, 7)]
        misses = {(0, 1): 1, (0, 2): 2}
        weights = {}
        for e in cells:
            for other in cells:
                if e != other and (0, 3) not in (e, other):
                    weights[e, other] = 0.2 ** (misses.get(e, 0) + misses.get(other, 0))
        total = sum(weights.values())
        exact = {e: sum(w for (x, _), w in weights.items() if x == e) / total for e in cells}
        share = enemy_shares(belief)
        assert [share.get(e, 0) for e in cells] == pytest.approx([exact[e] for e in cells], abs=0.015)


class TestPatrols:
    """Enemies that move inside a known patrol area, at a hidden position."""
    CORRIDOR = "H . . . . . E"
    ROUTE = {(0, 4): [(0, 4), (0, 5)], (0, 5): [(0, 4), (0, 5), (0, 6)], (0, 6): [(0, 5), (0, 6)]}

    def belief(self, size=50, pd=0.8, mines=0):
        return Belief(World(Config(self.CORRIDOR.replace("E", "."), capture_radius=0)), mines, 0, size,
                      RadarConfig(detection_prob=pd), np.random.default_rng(0), routes=(self.ROUTE,))

    def test_routes_come_from_the_patrol_lines(self):
        world = World(Config(self.CORRIDOR, patrols={0: [(0, 4), (0, 5), (0, 6)]}))
        assert [{c: sorted(n) for c, n in r.items()} for r in patrol_routes(world)] == [self.ROUTE]
        assert still_enemies(world) == ()

    def test_overlapping_patrol_areas_are_rejected(self):
        world = World(Config("H . . E . E .", patrols={0: [(0, 3), (0, 4)], 1: [(0, 4), (0, 5)]}))
        with pytest.raises(ValueError, match="overlap"):
            patrol_routes(world)

    def test_a_patrol_moves_on_every_step_even_during_a_scan(self, public):
        threats, rng = Threats(frozenset(), (), ((0, 4),)), random.Random(0)
        route = {(0, 4): [(0, 5)], (0, 5): [(0, 4)]}
        for action in (SCAN, "WAIT"):
            moved = step(public, start(public), threats, action, RadarConfig(), rng, (route,))[4]
            assert moved.patrols == ((0, 5),)

    def test_prediction_spreads_the_belief(self):
        """From a uniform start, one move by hand: 1/3(1/2 + 1/3), 1/3(1/2 + 1/3 + 1/2), 1/3(1/3 + 1/2)."""
        belief = self.belief()
        belief.predict()
        assert [belief.patrols[0][c] for c in sorted(self.ROUTE)] == pytest.approx([5 / 18, 8 / 18, 5 / 18])

    def test_detection_then_a_move(self):
        belief = self.belief()
        belief.add_scan(Observation(frozenset(self.ROUTE), frozenset(), frozenset({(0, 4)})))
        assert belief.patrols[0] == {(0, 4): 1.0}
        belief.predict()
        assert belief.patrols[0] == pytest.approx({(0, 4): 0.5, (0, 5): 0.5})

    def test_a_miss_shifts_the_belief_elsewhere(self):
        belief = self.belief()
        belief.add_scan(Observation(frozenset({(0, 4)}), frozenset(), frozenset()))
        assert belief.patrols[0][0, 4] == pytest.approx(0.2 / 2.2)

    def test_surviving_rules_out_the_enemy_in_range(self):
        belief = self.belief()
        belief.add_visit((0, 5))
        assert (0, 5) not in belief.patrols[0]

    def test_mines_are_never_placed_in_a_patrol_area(self):
        assert all(not t.mines & set(self.ROUTE) for t in self.belief(mines=2).particles)

    def test_belief_matches_the_real_enemy(self, patrol_world):
        """Over many missions, the belief's chance for each cell matches how often the enemy is there."""
        runs = [rollout(patrol_world, replace(QUICK, simulations=6), seed, 12, record=True) for seed in range(150)]
        predicted, actual = 0.0, 0
        for run in runs:
            for t in run["transitions"]:
                if t["outcome"] is None:
                    chance = {(r, c): p for r, c, p in t["belief"]["enemies"]}
                    predicted += chance.get((6, 3), 0.0)
                    actual += (6, 3) in t["state_after"][3]
        assert predicted == pytest.approx(actual, rel=0.2) and actual > 50

    def test_detected_patrols_do_not_block_the_way(self, public):
        """The enemy may have moved on, so only still enemies are treated as obstacles."""
        planner = POMCP(public, RadarConfig(), routes=({(3, 2): [(3, 2)]},), seed=0)
        scan_hit = Threats(frozenset(), (), ((3, 2),))
        state = replace(start(public), position=(1, 1))
        nxt = step(public, state, scan_hit, SCAN, RadarConfig(detection_prob=1.0), random.Random(0),
                   ({(3, 2): [(3, 2)]},))[0]
        assert nxt.known_enemies == frozenset() and "S" in planner.legal_actions(nxt)


class TestProgress:
    """The bonus for progress toward finishing the mission."""

    def test_moves_left_covers_the_whole_mission(self, public):
        planner, w = POMCP(public, RadarConfig(), seed=0), public
        done = replace(start(public), cargo=(2, 2), position=(1, 4))
        assert planner.moves_left(done) == planner.distance((1, 4), w.home)
        assert planner.moves_left(start(public)) > planner.moves_left(replace(start(public), cargo=(0, 2)))

    def test_going_back_and_forth_earns_nothing(self, public):
        planner = POMCP(public, RadarConfig(), seed=0)
        a, b = (replace(start(public), position=p, fuel=9) for p in ((1, 4), (1, 5)))
        assert planner._progress(a, b) + planner._progress(b, a) == 0

    def test_no_guidance_means_no_bonus(self, public):
        planner = POMCP(public, RadarConfig(), guidance=False, seed=0)
        a, b = (replace(start(public), position=p) for p in ((1, 4), (1, 5)))
        assert planner._progress(a, b) == 0


class TestPlanner:
    def planner(self, public, **kw):
        return POMCP(public, RadarConfig(), seed=0, **kw)

    def test_carried_cargo_is_delivered_before_the_next_pickup(self, public):
        state = replace(start(public), position=(1, 4), cargo=(0, 1))
        assert self.planner(public)._target(state) == public.dropoffs[1]

    def test_only_pickups_and_dropoffs_still_needed_are_targets(self, public):
        planner = self.planner(public)
        assert planner._target(replace(start(public), cargo=(2, 0))) == public.pickups[1]
        assert planner._target(replace(start(public), cargo=(2, 2), position=(1, 4))) == public.home

    def test_low_fuel_heads_for_a_refuel_port(self, public):
        assert self.planner(public)._target(replace(start(public), position=(5, 1), fuel=8)) in public.refuel

    def test_fuel_rule_matches_the_fuel_safety_region(self, public):
        """A move is allowed iff its worst outcome stays in Win(G not stranded)."""
        need = fuel_safety_region(World(replace(public.cfg, max_fuel=18)))
        planner = self.planner(World(replace(public.cfg, max_fuel=18)))
        for position, least in need.items():
            if position in public.refuel or least is None or least + 1 > 18:
                continue
            state = PublicState(position, least + 1, (0, 0))
            assert "WAIT" in planner.legal_actions(state)
            if least >= 3:
                assert "WAIT" not in planner.legal_actions(replace(state, fuel=least))

    def test_known_threats_are_avoided(self, public):
        state = replace(start(public), position=(1, 1), known_mines=frozenset({(1, 2)}),
                        known_enemies=frozenset({(3, 2)}))
        assert not {"E", "S"} & set(self.planner(public).legal_actions(state))

    def test_distances_go_around_known_threats(self, public):
        planner, wall = self.planner(public), frozenset({(1, 3)})
        assert planner.distance((1, 0), (1, 6), wall) > planner.distance((1, 0), (1, 6)) == 6

    def test_scans_per_cell_are_limited(self, public):
        planner, state = self.planner(public, scans_per_cell=2), start(public)
        for expected in (True, True, False):
            assert (SCAN in planner.legal_actions(state)) == expected
            state = step(public, state, Threats(frozenset(), ()), SCAN, RadarConfig(), random.Random(0))[0]


def test_planner_returns_a_legal_action(public):
    belief = Belief(public, 3, 3, 30, RadarConfig(), np.random.default_rng(3))
    planner = POMCP(public, RadarConfig(), simulations=30, horizon=4, seed=4)
    assert planner.plan(start(public), belief) in planner.legal_actions(start(public))


def test_planner_told_every_threat_finishes_the_mission(radar_world):
    run = rollout(radar_world, Settings(simulations=100, reveal=True), seed=0)
    assert (run["outcome"], run["trajectory"][-1][2]) == ("success", (2, 2))


def test_same_seed_gives_the_same_mission(radar_world):
    a, b = (rollout(radar_world, QUICK, seed=5, max_steps=30) for _ in range(2))
    assert a == b


def test_recording_a_mission_does_not_change_it(radar_world):
    plain, recorded = (rollout(radar_world, QUICK, seed=5, max_steps=30, record=r) for r in (False, True))
    assert plain["trajectory"] == recorded["trajectory"]


def test_evaluate_summarises_every_mission(radar_world):
    res = evaluate(radar_world, QUICK, range(4), max_steps=10, workers=2)
    assert res["episodes"] == 4 == sum(res["outcomes"].values())


def test_still_known_hides_only_the_patrols(patrol_world):
    run = rollout(patrol_world, replace(QUICK, still_known=True), seed=0, max_steps=3, record=True)
    belief = run["initial_belief"]
    assert {(r, c) for r, c, p in belief["mines"] if p == 1} == patrol_world.mines
    assert max(p for *_, p in belief["enemies"]) < 1
