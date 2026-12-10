"""The map generator."""
from dataclasses import replace

import numpy as np
import pytest

from formalship import Config, FactoredProductMDP, World, map_home_candidates, map_patrols, mapgen, solvers
from formalship.common.world import MOVES

SMALL = mapgen.Params(H=10, W=10, deliveries=1, enemies=1, zone_size=3, mines=2,
                      land_fraction=0.25, island_size=(5, 12), island_gap=1, fuel_budget=4, max_fuel=24)
SEEDS = [0, 1, 2]


def _land(text: str) -> np.ndarray:
    return np.array([[ch == "#" for ch in row.split()] for row in text.strip().splitlines()])


@pytest.fixture(scope="module", params=SEEDS)
def gen(request):
    return mapgen.generate(SMALL, request.param)


def _world(g) -> World:
    return World(Config(g.instance, max_fuel=SMALL.fuel, patrols=map_patrols(g.instance)))


# ---------------------------------------------------------------- land and sites
def _grow(seed, p=None) -> np.ndarray:
    return mapgen.grow_land(np.random.default_rng(seed), p or mapgen.Params())


def _islands(land, diagonal=False) -> list[np.ndarray]:
    from scipy import ndimage
    lab, n = ndimage.label(land, structure=np.ones((3, 3)) if diagonal else None)
    return [np.argwhere(lab == k + 1) for k in range(n)]


@pytest.mark.parametrize("seed", range(8))
def test_grown_land_has_no_single_cell_specks(seed):
    land = _grow(seed)
    H, W = land.shape
    for r, c in zip(*np.nonzero(land)):
        nbrs = [(r + dr, c + dc) for dr, dc in MOVES.values()]
        assert any(0 <= a < H and 0 <= b < W and land[a, b] for a, b in nbrs)


@pytest.mark.parametrize("seed", range(8))
def test_grown_land_is_near_the_target_fraction(seed):
    p = mapgen.Params()
    assert abs(_grow(seed, p).mean() - p.land_fraction) < 0.05


@pytest.mark.parametrize("seed", range(8))
def test_islands_stay_within_the_size_range(seed):
    lo, hi = mapgen.Params().island_size
    assert all(lo <= len(i) <= hi for i in _islands(_grow(seed)))


@pytest.mark.parametrize("seed", range(8))
def test_default_maps_have_many_small_islands(seed):
    assert len(_islands(_grow(seed))) >= 4


@pytest.mark.parametrize("island_size", [(3, 6), (20, 35)])
def test_island_size_is_configurable(island_size):
    p = mapgen.Params(island_size=island_size, land_fraction=0.25)
    assert all(island_size[0] <= len(i) <= island_size[1] for s in range(4) for i in _islands(_grow(s, p)))


@pytest.mark.parametrize("seed", range(8))
def test_islands_are_separated_by_open_water(seed):
    """At least island_gap water cells between islands, diagonals included."""
    p = mapgen.Params()
    isl = _islands(_grow(seed, p))
    for a in range(len(isl)):
        for b in range(a + 1, len(isl)):
            cheb = np.abs(isl[a][:, None, :] - isl[b][None, :, :]).max(axis=2).min()
            assert cheb > p.island_gap


@pytest.mark.parametrize("seed", range(8))
def test_islands_do_not_touch_the_map_edge(seed):
    land = _grow(seed)
    assert not (land[0].any() or land[-1].any() or land[:, 0].any() or land[:, -1].any())


@pytest.mark.parametrize("seed", range(8))
def test_islands_are_not_rectangles(seed):
    """Coastline smoothness, part 1: an island of 6+ cells never fills its bounding box."""
    for i in _islands(_grow(seed)):
        if len(i) >= 6:
            h, w = np.ptp(i, axis=0) + 1
            assert len(i) < h * w


@pytest.mark.parametrize("seed", range(8))
def test_islands_are_compact(seed):
    """Coastline smoothness, part 3: no one-cell-wide arms. An island of 6+ cells has at most one
    spur (a cell touching the rest of the island on one side only)."""
    land = _grow(seed)
    pad = np.pad(land, 1)
    n = pad[:-2, 1:-1].astype(int) + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
    for i in _islands(land):
        if len(i) >= 6:
            assert sum(n[r, c] == 1 for r, c in i) <= 1


@pytest.mark.parametrize("seed", range(8))
def test_no_one_cell_inlets(seed):
    """Coastline smoothness, part 2: no water cell has land on three or four sides."""
    land = _grow(seed)
    pad = np.pad(land, 1)
    n = pad[:-2, 1:-1].astype(int) + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
    assert not (~land & (n >= 3)).any()


@pytest.mark.parametrize("text, connected", [
    (". . #\n# . #\n# . .", True),
    (". . #\n# # #\n# . .", False),
    (". # .\n. # .\n. # .", False),
], ids=["winding channel", "wall", "split in two"])
def test_water_connected(text, connected):
    assert mapgen.water_connected(_land(text)) == connected


def test_water_connected_respects_blocked_cells():
    assert not mapgen.water_connected(_land(". . .\n# # #"), blocked={(0, 1)})


def test_port_sites_have_exactly_one_water_neighbour():
    land = _land("# # # #\n# . . #\n# # . #")
    sites = mapgen.port_sites(land)
    # (2, 1) touches two water cells, so it is not a dead end.
    assert sites == {(0, 1): (1, 1), (0, 2): (1, 2), (1, 0): (1, 1), (1, 3): (1, 2), (2, 3): (2, 2)}


# ------------------------------------------------------------------ range rule
CORRIDOR = """
# # # # # # # # # #
. . . . . . . . . .
# # # # # # # # # #
"""


@pytest.mark.parametrize("cargo, refuel, R, ok", [
    ({(0, 4): (1, 4)}, {(2, 4): (1, 4)}, 4, True),      # shared entrance: in and out = 2 + 2
    ({(0, 4): (1, 4)}, {(2, 5): (1, 5)}, 6, True),      # one move apart: 3 there, 3 back
    ({(0, 4): (1, 4)}, {(2, 5): (1, 5)}, 5, False),
    ({(0, 4): (1, 4)}, {(2, 0): (1, 0), (2, 9): (1, 9)}, 20, True),
    ({(0, 1): (1, 1)}, {(2, 0): (1, 0), (2, 9): (1, 9)}, 10, False),  # legs of 11 between fuel
], ids=["shared entrance", "next door", "next door, short range", "far apart", "fuel too sparse"])
def test_range_rule(cargo, refuel, R, ok):
    assert mapgen.range_rule_ok(_land(CORRIDOR), set(), cargo, refuel, R) == ok


def test_range_rule_counts_mines_as_blocked():
    land = _land(CORRIDOR)
    assert not mapgen.range_rule_ok(land, {(1, 2)}, {(0, 0): (1, 0)}, {(0, 4): (1, 4)}, 30)


# -------------------------------------------------------------- generated maps
def test_same_seed_gives_the_same_map(gen):
    assert mapgen.generate(SMALL, gen.seed).instance == gen.instance


def test_different_seeds_give_different_maps():
    assert mapgen.generate(SMALL, 0).instance != mapgen.generate(SMALL, 1).instance


def test_instance_loads_with_dead_end_ports(gen):
    w = _world(gen)
    assert (w.H, w.W) == (SMALL.H, SMALL.W) and w.home == gen.home


def test_instance_has_the_requested_features(gen):
    w = _world(gen)
    assert (w.K, len(w.enemy_starts), len(w.mines)) == (SMALL.deliveries, SMALL.enemies, SMALL.mines)


def test_instance_start_is_in_the_attractor(gen):
    """Independent check of acceptance with min_pr = 1: re-solve the saved instance."""
    fa = FactoredProductMDP(_world(gen))
    assert solvers.almost_sure_attractor(fa, fa.goal_mask()).attr[fa.s0]


def test_instance_meets_the_range_rule(gen):
    w = _world(gen)
    cargo = {p: w.entrance(p) for p in w.pickups + w.dropoffs}
    refuel = {p: w.entrance(p) for p in w.refuel}
    assert mapgen.range_rule_ok(mapgen.land_of(w), w.mines, cargo, refuel, SMALL.R)


def test_patrol_zones_have_the_requested_size(gen):
    assert all(len(z) == SMALL.zone_size for z in map_patrols(gen.instance).values())


def test_patrol_zones_are_connected(gen):
    for zone in map_patrols(gen.instance).values():
        assert mapgen.water_connected(~mapgen.mask(zone, (SMALL.H, SMALL.W)))


def test_patrol_zones_stay_out_of_capture_range_of_ports(gen):
    w = _world(gen)
    for zone in w.patrol_regions:
        for z in zone:
            assert all(max(abs(z[0] - p[0]), abs(z[1] - p[1])) > w.cfg.capture_radius for p in w.ports)


def test_proto_map_has_no_home(gen):
    rows = [ln.split() for ln in gen.proto.splitlines()
            if ln and not ln.startswith(("//", "patrol", "home-candidate"))]
    assert len(rows) == SMALL.H and not any("H" in r for r in rows)


def test_proto_map_records_the_chosen_home_as_winning(gen):
    assert map_home_candidates(gen.proto)[gen.home] == "1"


def test_proto_plus_home_is_the_instance(gen):
    placed = World(Config(gen.proto, homes=[gen.home], max_fuel=SMALL.fuel))
    assert placed.grid == _world(gen).grid


def test_header_records_seed_and_parameters(gen):
    head = "\n".join(ln for ln in gen.instance.splitlines() if ln.startswith("//"))
    assert f"seed {gen.seed}" in head and f"--max-fuel {SMALL.fuel}" in head and "zone_size=3" in head


def test_default_tank_scales_with_the_map():
    assert (mapgen.Params(H=10, W=10).fuel, mapgen.Params().fuel) == (18, 30)


def test_maxsat_instance_has_pr_in_the_band():
    g = mapgen.generate(replace(SMALL, min_pr=0.5), 0)
    pr = float(map_home_candidates(g.proto)[g.home])
    assert 0.5 <= pr < 1.0


# ------------------------------------------------------------------------- CLI
def test_cli_writes_proto_and_instance(tmp_path):
    mapgen.main(["--seed", "0", "--size", "10", "--deliveries", "1", "--enemies", "1",
                 "--zone-size", "3", "--mines", "2", "--land-fraction", "0.25", "--max-fuel", "24", "--island-gap", "1",
                 "--out", str(tmp_path / "gen"), "--proto-out", str(tmp_path / "proto")])
    (inst,) = (tmp_path / "gen").iterdir()
    (proto,) = (tmp_path / "proto").iterdir()
    assert inst.name.startswith("k1_e1_s0000_home_") and proto.name == "k1_e1_s0000.txt"


# ------------------------------------------------------- filters and the candidate-home figure
def _min_fuel_at_start(text, patrols):
    w = World(Config(text, max_fuel=SMALL.fuel, patrols=patrols))
    fa = FactoredProductMDP(w)
    at = solvers.almost_sure_attractor(fa, fa.goal_mask())
    return solvers.min_fuel_policy(fa, at.safe, fa.goal_mask())[0][fa.s0], fa, at


@pytest.fixture(scope="module")
def filtered():
    p = replace(SMALL, filters=("patrol-matters", "detour", "attr-share"), max_attr_share=0.6)
    return mapgen.generate(p, 0)


def test_filter_patrol_matters(filtered):
    with_patrol, _, _ = _min_fuel_at_start(filtered.instance, map_patrols(filtered.instance))
    without, _, _ = _min_fuel_at_start(filtered.instance, {})
    assert with_patrol > without + 1e-6


def test_filter_detour(filtered):
    fuel, _, _ = _min_fuel_at_start(filtered.instance, map_patrols(filtered.instance))
    w = World(Config(filtered.instance, max_fuel=SMALL.fuel))
    assert fuel >= 1.1 * mapgen.shortest_tour_fuel(w)


def test_filter_attr_share(filtered):
    _, fa, at = _min_fuel_at_start(filtered.instance, map_patrols(filtered.instance))
    assert at.attr.sum() <= 0.6 * fa.not_bad_mask().sum()


def test_header_records_filters(filtered):
    assert "filters=patrol-matters,detour,attr-share" in filtered.instance


def test_unknown_filter_is_rejected():
    with pytest.raises(ValueError, match="unknown filter"):
        mapgen.generate(replace(SMALL, filters=("pretty",)), 0)


def test_shortest_tour_fuel_on_a_corridor():
    # home (0,0) entrance (1,0); pickup (0,3) entrance (1,3); drop-off (2,5) entrance (1,5).
    w = World(Config("H # # a # # #\n. . . . . . .\n# # # # # A #", max_fuel=30))
    # home -> a: 3 + 2 moves; a -> A: 2 + 2; A -> home: 5 + 2. Expected cost per move 2.2.
    assert mapgen.shortest_tour_fuel(w) == pytest.approx(16 * 2.2)


def test_render_draws_a_proto_map_with_candidates(gen, tmp_path):
    from formalship import render
    proto = tmp_path / "proto.txt"
    proto.write_text(gen.proto)
    out = tmp_path / "proto.png"
    render.main([str(proto), "--out", str(out)])
    from PIL import Image
    with Image.open(out) as im:
        assert im.size == (SMALL.W * 64, SMALL.H * 64)


# ---------------------------------------------------------------- grid of generated maps
@pytest.mark.parametrize("n, cols, rows", [(1, 3, 1), (3, 3, 1), (4, 3, 2), (9, 3, 3)])
def test_map_grid_layout(gen, tmp_path, n, cols, rows):
    from PIL import Image
    from formalship import render
    w = _world(gen)
    out = tmp_path / "grid.png"
    render.map_grid([(w, "caption")] * n, out, cols=cols, cell_px=32)
    t = 32
    pad, cap = render.GRID_PAD, render.GRID_CAPTION
    with Image.open(out) as im:
        assert im.size == (cols * (SMALL.W * t + pad) + pad, rows * (SMALL.H * t + cap + pad) + pad)


def test_cli_writes_a_grid(tmp_path):
    grid = tmp_path / "grid.png"
    mapgen.main(["--seed", "0", "--count", "2", "--size", "10", "--deliveries", "1", "--enemies", "1",
                 "--zone-size", "3", "--mines", "2", "--land-fraction", "0.25", "--max-fuel", "24", "--island-gap", "1",
                 "--out", str(tmp_path / "gen"), "--proto-out", str(tmp_path / "proto"),
                 "--grid", str(grid)])
    assert grid.exists()
