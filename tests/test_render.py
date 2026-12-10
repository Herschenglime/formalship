"""The pixel-art assets are well formed and renders are pixel-exact."""
import numpy as np
import pytest

from formalship import Config, World, render
from formalship.common.sprites import badge, colour, font, palette, sprites, text, tile_size

REQUIRED = ["water", "land", "shore", "shore_corner", "shore_round", "jetty", "home", "fuel", "pickup", "dropoff",
            "pennant", "mine", "ship", "enemy", "capture", "patrol"]
TILES = ["water", "land"]


@pytest.mark.parametrize("name", REQUIRED)
def test_required_sprite_exists(name):
    assert name in sprites()


@pytest.mark.parametrize("name", sorted(sprites()))
class TestSpriteFile:
    def test_is_square_at_tile_size(self, name):
        assert sprites()[name].shape == (tile_size(), tile_size(), 4)

    def test_alpha_is_fully_on_or_off(self, name):
        assert set(np.unique(sprites()[name][..., 3])) <= {0, 255}

    def test_uses_only_palette_colours(self, name):
        a = sprites()[name]
        used = {tuple(px) for px in a[a[..., 3] == 255][:, :3]}
        assert used <= set(palette().values())


@pytest.mark.parametrize("name", TILES)
def test_tile_is_opaque(name):
    assert (sprites()[name][..., 3] == 255).all()


@pytest.mark.parametrize("glyph", sorted(font()))
def test_font_glyph_is_3x5(glyph):
    assert font()[glyph].shape == (5, 3)


@pytest.mark.parametrize("overlay", [badge("AB"), text("18")], ids=["badge", "text"])
def test_overlay_is_tile_sized(overlay):
    assert overlay.shape == (tile_size(), tile_size(), 4)


def test_tiles_are_32_pixels():
    assert tile_size() == 32


@pytest.mark.parametrize("cells, heading", [
    ([(0, 0), (0, 1)], (0, 1)),
    ([(0, 1), (0, 0)], (0, -1)),
    ([(0, 0), (1, 0)], (1, 0)),
    ([(1, 0), (0, 0)], (-1, 0)),
    ([(0, 0), (1, 0), (1, 0)], (1, 0)),
    ([(0, 0)], (0, 1)),
], ids=["east", "west", "south", "north", "last-move-before-a-wait", "no-move"])
def test_heading_is_the_last_move(cells, heading):
    assert render.heading_of(cells) == heading


@pytest.mark.parametrize("port, side", [((0, 0), (1, 0)), ((3, 0), (0, 1)), ((1, 9), (0, -1))],
                         ids=["home faces south", "pickup b faces east", "fuel faces west"])
def test_port_jetty_faces_its_entrance(world, port, side):
    assert render._water_side(world, port) == side


def test_frame_is_one_tile_per_cell(world):
    assert render.mission_frame(world).shape == (world.H * tile_size(), world.W * tile_size(), 3)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_upscale_turns_each_pixel_into_a_kxk_block(world, k):
    img = render.mission_frame(world)
    assert np.array_equal(render.upscale(img, k)[::k, ::k], img)


def test_mission_figure_writes_a_png(world, tmp_path):
    traj = [(world.home, 18, (0, 0), tuple(world.enemy_starts)),
            ((1, 0), 16, (0, 0), tuple(world.enemy_starts))]
    out = tmp_path / "fig.png"
    render.mission_figure(world, traj, {(1, 0): 3}, out)
    assert out.stat().st_size > 0


# H is the port; (1,1) has water to the south; (0,1) touches water only diagonally (at (1,0));
# (0,2) touches no water at all.
SHORE_MAP = "H # # #\n. # # #\n. . . ."


@pytest.fixture(scope="module")
def shore_img():
    return render.base_map(World(Config(SHORE_MAP)))


def _cell(img, r, c):
    T = tile_size()
    return img[r * T:(r + 1) * T, c * T:(c + 1) * T]


def _has_sand(cell) -> bool:
    sand = {colour("sand"), colour("dark-sand")}
    return any(tuple(px) in sand for px in cell.reshape(-1, 3))


def test_land_beside_water_gets_wet_sand_on_that_edge(shore_img):
    # middle of the south edge (the west strip also covers the south-west corner)
    assert tuple(_cell(shore_img, 1, 1)[-1, tile_size() // 2]) == colour("dark-sand")


def test_land_touching_water_diagonally_gets_a_sand_corner(shore_img):
    assert tuple(_cell(shore_img, 0, 1)[-1, 0]) == colour("dark-sand")


def test_land_away_from_water_has_no_sand(shore_img):
    assert not _has_sand(_cell(shore_img, 0, 2))


# A 2x2 island at rows 2-3, columns 3-4, water all round: every island cell is a convex corner.
ISLAND_MAP = "H # . . . .\n# # . . . .\n. . . # # .\n. . . # # .\n. . . . . ."
WATER = {colour(n) for n in ("water", "deep-water", "wave", "foam")}


@pytest.fixture(scope="module")
def island_img():
    return render.base_map(World(Config(ISLAND_MAP, dead_end_ports=False)))


@pytest.mark.parametrize("cell, corner", [((3, 4), (-1, -1)), ((2, 3), (0, 0)), ((2, 4), (0, -1)),
                                          ((3, 3), (-1, 0))], ids=["SE", "NW", "NE", "SW"])
def test_convex_coast_corner_is_rounded_off(island_img, cell, corner):
    assert tuple(_cell(island_img, *cell)[corner]) in WATER


@pytest.mark.parametrize("cell, corner", [((3, 4), (0, -1)), ((3, 4), (-1, 0))], ids=["NE", "SW"])
def test_corner_next_to_more_land_stays_sandy(island_img, cell, corner):
    """(3, 4) has land to the north and west, so only its south-east corner is convex."""
    assert tuple(_cell(island_img, *cell)[corner]) not in WATER


def test_render_command_writes_the_map(default_map, tmp_path):
    src, out = tmp_path / "m.txt", tmp_path / "m.png"
    src.write_text(default_map)
    render.main([str(src), "--patrol", "--out", str(out)])
    assert out.stat().st_size > 0
