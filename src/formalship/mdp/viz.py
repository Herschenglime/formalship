"""ASCII rendering for the terminal. Images are drawn by render.py with the sprites in sprites.py."""
from __future__ import annotations

import numpy as np

from ..common.world import ACTIONS

ARROW = {"N": "^", "S": "v", "E": ">", "W": "<", "WAIT": "o"}


def ascii_map(world) -> str:
    return "\n".join(" ".join(row) for row in world.grid)


def ascii_policy(mdp, action_idx, attr, q, enemies=None) -> str:
    """Policy arrows for one slice of the product state (fixed cargo status and enemies).
    Fuel varies by cell, so each cell shows the action at the highest fuel level that is
    reachable there. 'x' = outside Attr(F), ' ' = never reached. `attr` is the (n,) Attr(F) mask."""
    w = mdp.world
    enemies = tuple(w.enemy_starts) if enemies is None else enemies
    lines = []
    for r in range(w.H):
        row = []
        for c in range(w.W):
            ch = w.grid[r][c]
            if ch in "#ME":
                row.append(ch)
                continue
            sym = " "
            for f in range(w.cfg.max_fuel, -1, -1):
                st = ((r, c), f, q, enemies)
                if st in mdp.index:
                    s = mdp.index[st]
                    sym = ARROW[ACTIONS[action_idx[s]]] if attr[s] else "x"
                    break
            row.append(sym)
        lines.append(" ".join(row))
    return "\n".join(lines)
