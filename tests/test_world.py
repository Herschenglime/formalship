"""Map loading and validation."""
import pytest

from formalship import Config, World, map_home_candidates, map_patrols


def test_default_map_loads(world):
    assert (world.H, world.W) == (10, 10)


def test_home_is_not_a_delivery_port(world):
    assert world.home not in world.pickups + world.dropoffs


def test_every_port_has_exactly_one_water_entrance(world):
    for port in world.ports:
        assert world.entrance(port) not in world.ports | world.mines


def test_row_starting_with_land_is_not_a_comment():
    w = World(Config("# H #\n# . #"))
    assert w.H == 2


def test_comment_lines_are_skipped():
    w = World(Config("// a comment\n# H #\n# . #"))
    assert w.H == 2


def test_open_port_map_loads_with_dead_end_check_off(open_ports_map):
    World(Config(open_ports_map, dead_end_ports=False))


INVALID = {
    "pass-through port": ("H . #\n. . #", {}, "must be a dead end"),
    "port entered from a port": ("H F #\n# . #\n# . #", {}, "entered from open water"),
    "port entered from a mine": ("H M #\n# . #", {}, "entered from open water"),
    "two homes": ("H . H\n# . #", {"dead_end_ports": False}, "exactly one home"),
    "no home": ("# . #\n# . #", {}, "needs a home"),
    "pickup without drop-off": ("H . a\n# . #", {"dead_end_ports": False}, "needs a drop-off"),
    "ragged rows": ("H . #\n# .", {}, "equal length"),
    "multi-character symbol": ("H .. #\n# . #", {}, "single characters"),
}


@pytest.mark.parametrize("text, kwargs, message", INVALID.values(), ids=INVALID.keys())
def test_invalid_map_is_rejected(text, kwargs, message):
    with pytest.raises(AssertionError, match=message):
        World(Config(text, **kwargs))


def test_old_open_port_map_fails_the_dead_end_check(open_ports_map):
    with pytest.raises(AssertionError, match="must be a dead end"):
        World(Config(open_ports_map))


def test_patrol_lines_are_parsed(default_map):
    assert map_patrols(default_map) == {1: [(6, 3), (6, 4), (6, 5)]}


def test_patrol_region_includes_listed_cells(patrol_world):
    assert patrol_world.patrol_regions[1] == {(6, 3), (6, 4), (6, 5)}


def test_enemy_without_patrol_line_is_stationary(patrol_world):
    assert patrol_world.patrol_regions[0] == {patrol_world.enemy_starts[0]}


def test_patrol_cell_on_land_is_rejected(default_map):
    with pytest.raises(AssertionError, match="patrol cells must be open water"):
        World(Config(default_map, patrols={1: [(6, 5), (6, 6), (6, 7)]}))


# ------------------------------------------------------------- proto-maps and placed homes
PROTO = """// a proto-map: no H; home candidates are coastal land cells
# # # # #
# . . . F
# . # . #
# # # . #
home-candidate 0,1 pr=1
home-candidate 3,4 pr<1
"""


def test_home_is_placed_on_a_proto_map():
    w = World(Config(PROTO, homes=[(0, 1)]))
    assert w.home == (0, 1) and w.grid[0][1] == "H"


def test_placed_home_refuels():
    assert (0, 1) in World(Config(PROTO, homes=[(0, 1)])).refuel


def test_placed_home_is_a_dead_end_port():
    w = World(Config(PROTO, homes=[(0, 1)]))
    assert w.entrance((0, 1)) == (1, 1)


def test_home_candidate_lines_are_skipped():
    assert World(Config(PROTO, homes=[(0, 1)])).H == 4


def test_home_candidates_are_parsed():
    assert map_home_candidates(PROTO) == {(0, 1): "1", (3, 4): "<1"}


def test_several_homes_all_count_as_home():
    w = World(Config(PROTO, homes=[(0, 1), (3, 4)], dead_end_ports=False))
    assert w.homes == {(0, 1), (3, 4)} and w.home == (0, 1)


@pytest.mark.parametrize("text, homes, message", [
    ("# H #\n# . #", [(0, 0)], "already has a home"),
    (PROTO, [(1, 1)], "must be land"),
], ids=["map with H", "home on water"])
def test_invalid_home_placement_is_rejected(text, homes, message):
    with pytest.raises(AssertionError, match=message):
        World(Config(text, homes=homes))
