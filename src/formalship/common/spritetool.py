"""Convert sprites between PNG and ASCII art, so sprites can be drawn or edited as text.

    uv run formalship sprite keys                  # the character for each palette colour
    uv run formalship sprite dump enemy            # print a sprite as ASCII art
    uv run formalship sprite write enemy < art.txt # ASCII art on stdin -> assets/sprites/enemy.png
    uv run formalship sprite write enemy art.txt   # same, from a file
    uv run formalship sprite sheet --out out/s.png # every sprite in one labelled image

ASCII format: one line per pixel row, one character per pixel. Each palette colour has a
character (the last column of assets/palette.gpl); "." is transparent. Blank lines and lines
starting with // are ignored. Every row must be as wide as there are rows (square sprites).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .sprites import ASSETS, palette, palette_chars

TRANSPARENT = "."


def from_ascii(text: str) -> np.ndarray:
    """ASCII art -> (n, n, 4) uint8 RGBA. Raises ValueError naming the bad row or character."""
    rows = [ln.rstrip("\n") for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("//")]
    if not rows:
        raise ValueError("no pixel rows")
    n = len(rows)
    chars, pal = palette_chars(), palette()
    out = np.zeros((n, n, 4), dtype=np.uint8)
    for r, row in enumerate(rows):
        if len(row) != n:
            raise ValueError(f"row {r + 1} has {len(row)} pixels; a {n}-row sprite needs {n}")
        for c, ch in enumerate(row):
            if ch == TRANSPARENT:
                continue
            if ch not in chars:
                raise ValueError(f"row {r + 1}, column {c + 1}: '{ch}' is not a palette character "
                                 f"(see `formalship sprite keys`)")
            out[r, c] = (*pal[chars[ch]], 255)
    return out


def to_ascii(rgba: np.ndarray) -> str:
    """(n, n, 4) RGBA -> ASCII art. Every opaque pixel must be a palette colour."""
    by_rgb = {pal: ch for ch, name in palette_chars().items() for pal in [palette()[name]]}
    lines = []
    for r, row in enumerate(rgba):
        line = []
        for c, px in enumerate(row):
            if px[3] == 0:
                line.append(TRANSPARENT)
            elif tuple(px[:3]) in by_rgb:
                line.append(by_rgb[tuple(px[:3])])
            else:
                raise ValueError(f"pixel ({r}, {c}) colour {tuple(px[:3])} is not in palette.gpl")
        lines.append("".join(line))
    return "\n".join(lines) + "\n"


def keys() -> str:
    return "\n".join(f"{ch}  {name}" for ch, name in palette_chars().items()) + f"\n{TRANSPARENT}  transparent\n"


def main(argv=None, prog=None) -> None:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keys", help="list palette characters")
    d = sub.add_parser("dump", help="print a sprite as ASCII art")
    d.add_argument("name")
    w = sub.add_parser("write", help="write ASCII art (stdin or a file) to a sprite PNG")
    w.add_argument("name")
    w.add_argument("file", nargs="?", type=Path)
    s = sub.add_parser("sheet", help="draw every sprite in one labelled image")
    s.add_argument("--out", type=Path, default=Path("out/sprite_sheet.png"))
    ap.add_argument("--dir", type=Path, default=ASSETS / "sprites", help="sprite directory")
    args = ap.parse_args(argv)

    if args.cmd == "keys":
        sys.stdout.write(keys())
    elif args.cmd == "dump":
        sys.stdout.write(to_ascii(np.asarray(Image.open(args.dir / f"{args.name}.png").convert("RGBA"))))
    elif args.cmd == "sheet":
        from .render import sprite_sheet
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sprite_sheet(args.out)
        print(f"wrote {args.out}")
    else:
        text = args.file.read_text() if args.file else sys.stdin.read()
        try:
            rgba = from_ascii(text)
        except ValueError as e:
            ap.exit(1, f"error: {e}\n")
        path = args.dir / f"{args.name}.png"
        Image.fromarray(rgba, "RGBA").save(path)
        print(f"wrote {path} ({rgba.shape[0]}x{rgba.shape[1]})")


if __name__ == "__main__":
    main()
