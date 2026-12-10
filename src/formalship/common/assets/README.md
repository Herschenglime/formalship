# Pixel-art assets

Edit these in any pixel-art editor (Aseprite, LibreSprite, Piskel, GIMP), or as ASCII art with the
sprite tool. `uv run pytest` checks them after an edit.

```bash
uv run formalship sprite keys                   # character for each palette colour
uv run formalship sprite dump enemy > enemy.txt # sprite -> ASCII art
uv run formalship sprite write enemy < enemy.txt # ASCII art -> sprites/enemy.png
```

In ASCII art each character is one pixel: a palette colour's character, or `.` for transparent.
Lines starting with `//` are comments.

- `palette.gpl`: the palette, in GIMP format (Aseprite and others import it). Each line is
  `R G B<TAB>name char`: the renderer looks colours up by name, and `char` stands for the colour
  in ASCII art. Every opaque pixel of every sprite must be one of these colours.
- `sprites/*.png`: one RGBA PNG per sprite, all the same square size (the tile size). The file name
  is the sprite name the renderer uses. Fully transparent pixels let the tile underneath show.
  - Tiles, opaque: `water`, `land`.
  - `shore`: the beach strip for land with water to the south; the renderer rotates it onto every
    side of a land or port cell that touches water. `shore_corner`: the sand corner for water to
    the south-east only (diagonal), rotated likewise. `shore_round`: a rounded convex corner for
    land with water to the south, the east and the south-east, rotated likewise; it cuts the
    square corner of the two strips into a quarter circle of sand with water outside.
  - `jetty`: planks for a port whose water entrance is to the south; rotated to face each port's
    entrance. A port cell is `land` + shores + `jetty` + its icon.
  - Port icons: `home` (lighthouse), `fuel` (storage tank), `pickup` (containers and crane),
    `dropoff` (warehouse). Draw them in the upper part of the tile; the renderer nudges them away
    from the water.
  - `pennant`: the flag on pickups and drop-offs; the letter is stamped at row 2, column 6
    (`PENNANT_LETTER_AT` in `sprites.py`).
  - Water overlays: `mine`, `ship` and `enemy` (both drawn heading east; the ship is rotated to its
    heading), `capture` (capture-zone hatching), `patrol` (patrol-cell border).
- `font_3x5.png` + `font_3x5.txt`: a strip of 3x5 white glyphs, 1 px apart, in the order given in the
  text file. Used for the letter badges and the digits on the fuel map.
