"""Pixel-exact rendering of maps, policies and trajectories with the assets in `assets/`.

Everything is composed at the sprites' native resolution (T px per cell, from the sprite files)
as a numpy array and only then upscaled by an integer factor with nearest-neighbour, so every art
pixel stays a square on the grid. Pillow writes the PNGs and GIFs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sprites import badge, colour, sprites, text, tile_size

# Sprites that face a direction are drawn for one heading and rotated with np.rot90 (k quarter
# turns counter-clockwise): the jetty is drawn with its water to the south, ships head east.
_JETTY_TURNS = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}
_SHIP_TURNS = {(0, 1): 0, (-1, 0): 1, (0, -1): 2, (1, 0): 3}
# shore_corner is drawn for water to the south-east; quarter turns move that corner round.
_CORNER_TURNS = {(1, 1): 0, (-1, 1): 1, (-1, -1): 2, (1, -1): 3}


# ------------------------------------------------------------------ helpers
def _blend(img: np.ndarray, rgba: np.ndarray, r0: int, c0: int) -> None:
    """Alpha-composite an RGBA patch onto an RGB image in place."""
    h, w = rgba.shape[:2]
    a = rgba[..., 3:4].astype(float) / 255
    region = img[r0:r0 + h, c0:c0 + w].astype(float)
    img[r0:r0 + h, c0:c0 + w] = (rgba[..., :3] * a + region * (1 - a)).round().astype(np.uint8)


def _put(img: np.ndarray, sprite, cell) -> None:
    """Composite a sprite (by name, or an RGBA array) onto grid cell `cell`."""
    T = tile_size()
    _blend(img, sprites()[sprite] if isinstance(sprite, str) else sprite, cell[0] * T, cell[1] * T)


def _canvas(world) -> np.ndarray:
    T = tile_size()
    return np.zeros((world.H * T, world.W * T, 3), dtype=np.uint8)


def _tile(*layers) -> np.ndarray:
    """A single cell with the given sprites stacked bottom to top."""
    T = tile_size()
    out = np.zeros((T, T, 3), dtype=np.uint8)
    for layer in layers:
        _blend(out, sprites()[layer] if isinstance(layer, str) else layer, 0, 0)
    return out


def _shift(rgba: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Move an overlay by (dy, dx) pixels inside its tile; what falls off is dropped."""
    out = np.zeros_like(rgba)
    T = rgba.shape[0]
    ys, xs = slice(max(dy, 0), T + min(dy, 0)), slice(max(dx, 0), T + min(dx, 0))
    out[ys, xs] = rgba[max(-dy, 0):T - max(dy, 0), max(-dx, 0):T - max(dx, 0)]
    return out


def _water_side(world, port) -> tuple[int, int]:
    """Direction from a port to its entrance (any open neighbour on old open-port maps)."""
    sides = [(dr, dc) for dr, dc in ((1, 0), (0, 1), (-1, 0), (0, -1))
             if world.passable((port[0] + dr, port[1] + dc))]
    water = [d for d in sides if (port[0] + d[0], port[1] + d[1]) not in world.ports]
    return (water or sides or [(1, 0)])[0]


def _is_water(world, cell) -> bool:
    return world.passable(cell) and cell not in world.ports


def draw_shores(img: np.ndarray, world, cells) -> None:
    """Sandy edges on each of `cells` (land or port) wherever it touches water: a strip along
    every side with water, a corner piece where water touches only diagonally, and a rounded
    corner (shore_round) where water lies on two adjacent sides and the diagonal between them."""
    shore, corner, rounded = sprites()["shore"], sprites()["shore_corner"], sprites()["shore_round"]
    for r, c in cells:
        for side, k in _JETTY_TURNS.items():
            if _is_water(world, (r + side[0], c + side[1])):
                _put(img, np.rot90(shore, k), (r, c))
        for (dr, dc), k in _CORNER_TURNS.items():
            if (_is_water(world, (r + dr, c + dc)) and not _is_water(world, (r + dr, c))
                    and not _is_water(world, (r, c + dc))):
                _put(img, np.rot90(corner, k), (r, c))
        for (dr, dc), k in _CORNER_TURNS.items():
            if (_is_water(world, (r + dr, c + dc)) and _is_water(world, (r + dr, c))
                    and _is_water(world, (r, c + dc))):
                _put(img, np.rot90(rounded, k), (r, c))


def _port_icon(world, port, name: str) -> np.ndarray:
    """A port's icon, nudged away from the water so the jetty stays visible."""
    unit = max(tile_size() // 16, 1)
    dr, dc = _water_side(world, port)
    return _shift(sprites()[name], -3 * unit * dr if dr < 0 else 0, -2 * unit * dc)


def upscale(img: np.ndarray, k: int) -> np.ndarray:
    return img.repeat(k, axis=0).repeat(k, axis=1)


def save_png(img: np.ndarray, path, scale: int = 4) -> None:
    Image.fromarray(upscale(img, scale)).save(path)


# ------------------------------------------------------------------- layers
def base_map(world) -> np.ndarray:
    """Water and land with sandy shores; a port is land with a jetty out to its water entrance."""
    img = _canvas(world)
    for r in range(world.H):
        for c in range(world.W):
            p = (r, c)
            _put(img, "land" if p in world.land or p in world.ports else "water", p)
    draw_shores(img, world, world.land | world.ports)
    for p in world.ports:
        _put(img, np.rot90(sprites()["jetty"], _JETTY_TURNS[_water_side(world, p)]), p)
    return img


def draw_features(img: np.ndarray, world) -> None:
    """Port icons, letter badges and mines (drawn above paths so the path never hides them)."""
    _put(img, _port_icon(world, world.home, "home"), world.home)
    for p in world.refuel - {world.home}:
        _put(img, _port_icon(world, p, "fuel"), p)
    for name, p, q in zip(world.task_names, world.pickups, world.dropoffs):
        _put(img, _port_icon(world, p, "pickup"), p)
        _put(img, _port_icon(world, q, "dropoff"), q)
        _put(img, badge(name), p)
        _put(img, badge(name), q)
    for p in world.mines:
        _put(img, "mine", p)


def draw_capture_zones(img: np.ndarray, world, enemies) -> None:
    """Hatch every water or port cell from which the given enemy positions would capture the ship."""
    for r in range(world.H):
        for c in range(world.W):
            if (r, c) not in world.land and world.captured((r, c), enemies):
                _put(img, "capture", (r, c))


def draw_patrols(img: np.ndarray, world) -> None:
    """Mark every patrol cell of a moving enemy."""
    for region in world.patrol_regions:
        if len(region) > 1:
            for cell in region:
                _put(img, "patrol", cell)


def draw_path(img: np.ndarray, cells: list, legs: list[int] | None = None) -> None:
    """A yellow line with a dark border through the centres of `cells`.

    `legs` (same length as `cells`) shifts each mission leg slightly so legs that retrace the
    same water stay distinguishable."""
    T = tile_size()
    unit = max(T // 16, 1)
    legs = legs or [0] * len(cells)
    offsets = [2 * unit * ((l % 3) - 1) for l in legs]
    mid = T // 2 - 1

    def pts():
        for (a, b), o in zip(zip(cells, cells[1:]), offsets[1:]):
            ya, xa = a[0] * T + mid + o, a[1] * T + mid + o
            yb, xb = b[0] * T + mid + o, b[1] * T + mid + o
            n = max(abs(yb - ya), abs(xb - xa), 1)
            for t in range(n + 1):
                yield ya + round(t * (yb - ya) / n), xa + round(t * (xb - xa) / n)

    H, W = img.shape[:2]
    for width, name in ((unit + 2, "ink"), (unit, "yellow")):
        lo = -(width // 2) + 1
        for y, x in pts():
            img[max(y + lo, 0):min(y + lo + width, H), max(x + lo, 0):min(x + lo + width, W)] = colour(name)


CANDIDATE_COLOURS = {"1": (60, 200, 80), "<1": (230, 70, 60), "0": (120, 120, 120), "?": (200, 200, 200)}


def draw_home_candidates(img: np.ndarray, cands: dict) -> None:
    """Outline each candidate home cell of a proto-map by its recorded Pr_max: green = 1
    (guaranteed), red = below 1, grey = starts captured, light grey = not evaluated; a numeric
    value (MaxSat maps) shades from red (0) to green (1)."""
    t = tile_size()
    for (r, c), pr in cands.items():
        if pr in CANDIDATE_COLOURS:
            rgb = CANDIDATE_COLOURS[pr]
        else:
            x = float(pr)
            rgb = tuple(int(a + x * (b - a)) for a, b in zip(CANDIDATE_COLOURS["<1"], CANDIDATE_COLOURS["1"]))
        y0, x0 = r * t, c * t
        for k in range(2):  # a 2-pixel frame
            img[y0 + k, x0:x0 + t, :3] = rgb
            img[y0 + t - 1 - k, x0:x0 + t, :3] = rgb
            img[y0:y0 + t, x0 + k, :3] = rgb
            img[y0:y0 + t, x0 + t - 1 - k, :3] = rgb


def draw_ships(img: np.ndarray, ship=None, enemies=(), heading=(0, 1)) -> None:
    """Enemies face east; the ship faces `heading` (a unit (dr, dc) move)."""
    for e in enemies:
        _put(img, "enemy", e)
    if ship is not None:
        _put(img, np.rot90(sprites()["ship"], _SHIP_TURNS.get(tuple(heading), 0)), ship)


def heading_of(cells: list) -> tuple[int, int]:
    """Direction of the last move in a list of cells (east if the ship hasn't moved)."""
    for a, b in zip(reversed(cells[:-1]), reversed(cells[1:])):
        if a != b:
            return (b[0] - a[0], b[1] - a[1])
    return (0, 1)


# ---------------------------------------------------------------- composites
MINE_FOUND, MINE_MISSED = (80, 235, 255), (70, 105, 115)
ENEMY_FOUND, ENEMY_MISSED = (255, 190, 70), (125, 90, 45)


def draw_scan(img: np.ndarray, scan: dict, mines, enemies) -> np.ndarray:
    """Outline the cells a radar scan covered, and each real threat among them: bright if the scan
    found it, dim if it was missed. `scan` is a replay's scan entry (cells, mine_hits, enemy_hits)."""
    out = Image.fromarray(img)
    draw, T = ImageDraw.Draw(out), tile_size()

    def box(cell, inset, colour_, width):
        r, c = cell
        draw.rectangle((c * T + inset, r * T + inset, (c + 1) * T - 1 - inset, (r + 1) * T - 1 - inset),
                       outline=colour_, width=width)

    cells = {tuple(c) for c in scan["cells"]}
    for c in cells:
        box(c, 1, (90, 180, 255), 1)
    for threats, hits, found, missed in ((mines, "mine_hits", MINE_FOUND, MINE_MISSED),
                                         (enemies, "enemy_hits", ENEMY_FOUND, ENEMY_MISSED)):
        seen = {tuple(c) for c in scan[hits]}
        for c in cells & set(threats):
            box(c, 4, found if c in seen else missed, 3)
    return np.asarray(out)


def mission_frame(world, ship=None, enemies=None, path=None, legs=None) -> np.ndarray:
    """One frame: map, capture zones for `enemies`, patrol cells, path so far, ships."""
    enemies = tuple(world.enemy_starts) if enemies is None else tuple(enemies)
    img = base_map(world)
    draw_capture_zones(img, world, enemies)
    draw_patrols(img, world)
    if path:
        draw_path(img, path, legs)
    draw_features(img, world)
    draw_ships(img, ship, enemies, heading_of(path) if path else (0, 1))
    return img


def trajectory_cells(trajectory) -> tuple[list, list[int]]:
    """Cells and mission-leg numbers of a simulate.rollout trajectory."""
    cells, legs, leg, prev_q = [], [], 0, None
    for st in trajectory:
        q = st[2]
        if q is not None and prev_q is not None and q != prev_q:
            leg += 1
        prev_q = q if q is not None else prev_q
        cells.append(st[0])
        legs.append(leg)
    return cells, legs


def fuel_map(world, fuel_safety: dict) -> np.ndarray:
    """Min fuel to avoid stranding per cell (Win(G ¬e)) as coloured tiles with pixel digits.
    Land keeps its sprite; cells with no safe fuel level show an X. One colour per rough move."""
    T = tile_size()
    step, cap = world.cfg.rough_cost, world.cfg.max_fuel
    n = cap // step
    light, dark = np.array([206, 238, 255.]), np.array([18, 52, 170.])
    ramp = [(light + (i / n) * (dark - light)).round() for i in range(n + 1)]
    img = _canvas(world)
    for r in range(world.H):
        for c in range(world.W):
            p = (r, c)
            if p in world.land:
                _put(img, "land", p)
                continue
            f = fuel_safety.get(p)
            i = n if f is None else min(-(-f // step), n)
            img[r * T:(r + 1) * T, c * T:(c + 1) * T] = ramp[i]
            _put(img, text("X" if f is None else str(f), "white" if i > n / 2 else "ink"), p)
    draw_shores(img, world, world.land)
    return img


LEGEND = [("home", "land", "shore", "jetty", "home"), ("fuel", "land", "shore", "jetty", "fuel"),
          ("pickup", "land", "shore", "jetty", "pickup"),
          ("drop-off", "land", "shore", "jetty", "dropoff"),
          ("mine", "water", "mine"), ("ship", "water", "ship"),
          ("enemy", "water", "enemy"), ("capture zone", "water", "capture"),
          ("patrol cell", "water", "patrol")]


def _legend(cell_px: int, font) -> Image.Image:
    scale = max(cell_px // tile_size(), 1)
    cell, gap = tile_size() * scale, 10
    widths = [cell + gap + int(font.getlength(lbl)) + 3 * gap for lbl, *_ in LEGEND]
    out = Image.new("RGB", (sum(widths), cell), colour("white"))
    draw = ImageDraw.Draw(out)
    x = 0
    for (label, *layers), w in zip(LEGEND, widths):
        out.paste(Image.fromarray(upscale(_tile(*layers), scale)), (x, 0))
        draw.text((x + cell + gap, cell / 2), label, fill=colour("ink"), font=font, anchor="lm")
        x += w
    return out


def mission_figure(world, trajectory, fuel_safety: dict, path, title: str = "",
                   cell_px: int = 64) -> None:
    """The run script's picture: an example mission next to the fuel map, with a legend.

    `cell_px` is the on-screen size of a cell; it is rounded to a whole multiple of the sprite size."""
    scale = max(cell_px // tile_size(), 1)
    cells, legs = trajectory_cells(trajectory)
    last = trajectory[-2] if trajectory[-1][1] is None and len(trajectory) > 1 else trajectory[-1]
    left = upscale(mission_frame(world, ship=cells[-1], enemies=last[3], path=cells, legs=legs), scale)
    right = upscale(fuel_map(world, fuel_safety), scale)
    font, small = ImageFont.load_default(size=18), ImageFont.load_default(size=15)
    legend = _legend(2 * tile_size(), small)
    pad, head = 24, 64
    W = max(left.shape[1] + right.shape[1] + 3 * pad, legend.width + 2 * pad)
    H = head + left.shape[0] + 2 * pad + legend.height + (40 if title else 0)
    fig = Image.new("RGB", (W, H), colour("white"))
    draw = ImageDraw.Draw(fig)
    y = pad
    if title:
        draw.text((W / 2, y), title, fill=colour("ink"), font=ImageFont.load_default(size=22), anchor="mt")
        y += 40
    captions = [(f"Example mission: {len(cells) - 1} steps",
                 "yellow path, legs offset; ship at its final cell"),
                ("Fuel needed to avoid stranding, Win(G not e)",
                 f"minimum fuel per cell (tank {world.cfg.max_fuel}); X = never safe")]
    for i, (img, (cap, sub)) in enumerate(zip((left, right), captions)):
        x = pad + i * (left.shape[1] + pad)
        draw.text((x, y), cap, fill=colour("ink"), font=font)
        draw.text((x, y + 24), sub, fill=colour("slate"), font=small)
        fig.paste(Image.fromarray(img), (x, y + head - 8))
    fig.paste(legend, (pad, y + head - 8 + left.shape[0] + pad))
    fig.save(path)


GRID_PAD, GRID_CAPTION = 16, 28  # pixels between maps, and caption height under each map


def map_grid(maps: list, path, cols: int = 3, cell_px: int = 32) -> None:
    """A contact sheet of maps: `maps` is a list of (world, caption), drawn row by row with patrol
    zones, `cols` per row, each cell `cell_px` pixels (a whole multiple of the sprite size)."""
    scale = max(cell_px // tile_size(), 1)
    imgs = [upscale(mission_frame(w), scale) for w, _ in maps]
    h = max(i.shape[0] for i in imgs)
    w = max(i.shape[1] for i in imgs)
    rows = -(-len(imgs) // cols)
    fig = Image.new("RGB", (cols * (w + GRID_PAD) + GRID_PAD, rows * (h + GRID_CAPTION + GRID_PAD) + GRID_PAD),
                    colour("white"))
    draw = ImageDraw.Draw(fig)
    font = ImageFont.load_default(size=15)
    for k, (img, (_, caption)) in enumerate(zip(imgs, maps)):
        x = GRID_PAD + (k % cols) * (w + GRID_PAD)
        y = GRID_PAD + (k // cols) * (h + GRID_CAPTION + GRID_PAD)
        fig.paste(Image.fromarray(img), (x, y))
        draw.text((x, y + h + 6), caption, fill=colour("ink"), font=font)
    fig.save(path)


def sprite_sheet(path, cell_px: int = 128) -> None:
    """Every sprite on its tile background, labelled, for review."""
    scale = max(cell_px // tile_size(), 1)
    items = [("water", "water"), ("land", "land"), ("shore", "land", "shore"),
             ("shore corner", "land", "shore_corner")] + [
        (label, *layers) for label, *layers in LEGEND]
    items = [(lbl, *ls, badge("A")) if ls[-1] in ("pickup", "dropoff") else (lbl, *ls)
             for lbl, *ls in items]
    pad, label_h = 4, 22
    cell = tile_size() * scale
    sheet = Image.new("RGB", (len(items) * (cell + 2 * pad), cell + 2 * pad + label_h), colour("white"))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for i, (label, *layers) in enumerate(items):
        x = i * (cell + 2 * pad) + pad
        sheet.paste(Image.fromarray(upscale(_tile(*layers), scale)), (x, pad))
        draw.text((x + cell / 2, cell + 2 * pad + 2), label, fill=colour("ink"), font=font, anchor="mt")
    sheet.save(path)


def save_gif(frames: list[np.ndarray], path, scale: int = 4, ms: int = 120) -> None:
    """Animated GIF of native-resolution frames."""
    imgs = [Image.fromarray(upscale(f, scale)) for f in frames]
    imgs[0].save(Path(path), save_all=True, append_images=imgs[1:], duration=ms, loop=0,
                 optimize=False, disposal=1)


def main(argv=None, prog=None) -> None:
    """Draw a map file as pixel art (no mission): `formalship render MAP --out PNG`."""
    import argparse

    from .world import Config, World, map_home_candidates, map_patrols

    ap = argparse.ArgumentParser(prog=prog, description=main.__doc__)
    ap.add_argument("map", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patrol", action="store_true", help="show the map's patrol lines")
    ap.add_argument("--open-ports", action="store_true", help="allow pass-through ports")
    ap.add_argument("--cell-px", type=int, default=64, help="on-screen cell size (whole multiple of the sprite size)")
    args = ap.parse_args(argv)
    text_ = args.map.read_text()
    cands = map_home_candidates(text_)
    # A proto-map (no home): place home at the first guaranteed candidate and mark every
    # candidate by its recorded Pr_max.
    homes = [min(cands, key=lambda h: (cands[h] != "1", h))] if cands else []
    world = World(Config(text_, patrols=map_patrols(text_) if args.patrol else {},
                         dead_end_ports=not args.open_ports, homes=homes))
    img = mission_frame(world)
    if cands:
        draw_home_candidates(img, cands)
    save_png(img, args.out, scale=max(args.cell_px // tile_size(), 1))
    print(f"wrote {args.out}")

