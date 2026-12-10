"""Load the pixel-art assets in `assets/` (see `assets/README.md`).

    sprites()      {name: (T, T, 4) uint8 RGBA} for every assets/sprites/*.png
    tile_size()    T, the common sprite size
    colour(name)   an RGB triple from assets/palette.gpl
    text(s, ink)   a (T, T, 4) overlay with s centred in the 3x5 font (scaled up for large tiles)
    badge(s)       the pennant sprite with letter s stamped on its flag
"""
from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS = Path(__file__).with_name("assets")
PENNANT_LETTER_AT = (2, 6)  # (row, col) of the letter's top-left on the pennant's flag


@cache
def _palette_rows() -> list[tuple[tuple[int, int, int], str, str]]:
    """(rgb, name, ascii character) for each colour line of palette.gpl: `R G B<TAB>name char`."""
    rows = []
    for line in (ASSETS / "palette.gpl").read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 5 and parts[0].isdigit():
            rows.append((tuple(int(v) for v in parts[:3]), parts[3], parts[4]))
    return rows


def palette() -> dict[str, tuple[int, int, int]]:
    """{colour name: rgb}."""
    return {name: rgb for rgb, name, _ in _palette_rows()}


def palette_chars() -> dict[str, str]:
    """{ascii character: colour name}, for ASCII sprites (see spritetool.py)."""
    return {ch: name for _, name, ch in _palette_rows()}


def colour(name: str) -> tuple[int, int, int]:
    return palette()[name]


def _load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


@cache
def sprites() -> dict[str, np.ndarray]:
    out = {p.stem: _load(p) for p in sorted((ASSETS / "sprites").glob("*.png"))}
    sizes = {a.shape[:2] for a in out.values()}
    assert len(sizes) == 1 and next(iter(sizes))[0] == next(iter(sizes))[1], \
        f"all sprites must share one square size, got {sizes}"
    return out


def tile_size() -> int:
    return next(iter(sprites().values())).shape[0]


@cache
def font() -> dict[str, np.ndarray]:
    """{character: (5, 3) bool mask}."""
    strip = _load(ASSETS / "font_3x5.png")[..., 3] > 0
    order = (ASSETS / "font_3x5.txt").read_text().strip()
    return {ch: strip[:, 4 * i:4 * i + 3] for i, ch in enumerate(order)}


def _stamp(out: np.ndarray, s: str, y0: int, x0: int, rgb, k: int = 1) -> None:
    """Write s in the 3x5 font at (y0, x0), each font pixel k x k."""
    for i, ch in enumerate(s.upper()):
        mask = font()[ch].repeat(k, axis=0).repeat(k, axis=1)
        x = x0 + 4 * k * i
        out[y0:y0 + 5 * k, x:x + 3 * k][mask] = (*rgb, 255)


def text(s: str, ink: str = "white") -> np.ndarray:
    T = tile_size()
    k = max(T // 16, 1)
    out = np.zeros((T, T, 4), dtype=np.uint8)
    width = k * (4 * len(s) - 1)
    _stamp(out, s, (T - 5 * k) // 2, (T - width) // 2, colour(ink), k)
    return out


def badge(s: str) -> np.ndarray:
    out = sprites()["pennant"].copy()
    _stamp(out, s, *PENNANT_LETTER_AT, colour("white"))
    return out
