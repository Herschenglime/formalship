"""Grid world: map parsing, vessel and enemy dynamics, and the mission rules.

Both planners use this file, so it is the one to touch when you change the physics (enemy
movement, the rough-sea model, refuelling) or what counts as success or failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product as cartesian

ACTIONS = ["N", "S", "E", "W", "WAIT"]
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}

Cell = tuple[int, int]


def _map_lines(text: str) -> list[str]:
    """Non-empty, non-comment lines. Comments start with "//" ("#" is land, so a row may begin with it)."""
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("//")]


def map_patrols(text: str) -> dict[int, list[Cell]]:
    """Patrol lines of a map file, e.g. `patrol 1: 6,3 6,4 6,5` = enemy 1 (reading order of
    'E') patrols those cells. Used when patrols are switched on (`--patrol`)."""
    out = {}
    for ln in _map_lines(text):
        if ln.startswith("patrol"):
            head, cells = ln[len("patrol"):].split(":")
            out[int(head)] = [tuple(int(v) for v in rc.split(",")) for rc in cells.split()]
    return out


def map_home_candidates(text: str) -> dict[Cell, str]:
    """`home-candidate r,c pr=...` lines of a proto-map (written by `formalship mapgen`):
    candidate home cell -> the recorded Pr_max text (e.g. "1", "<1", "0.8312")."""
    out = {}
    for ln in _map_lines(text):
        if ln.startswith("home-candidate"):
            cell, pr = ln.split()[1:3]
            out[tuple(int(v) for v in cell.split(","))] = pr.removeprefix("pr").removeprefix("=")
    return out


def _directive(line: str) -> bool:
    return line.startswith("patrol") or line.startswith("home-candidate")


@dataclass
class Config:
    """All tunable parameters and their defaults."""
    map_text: str
    max_fuel: int = 18
    calm_cost: int = 2
    rough_cost: int = 3
    idle_cost: int = 1
    p_rough: float = 0.2
    capture_radius: int = 1          # Chebyshev radius: 1 = the 8 surrounding cells
    cargo_capacity: int = 1          # max deliveries carried at once
    refuel_symbols: str = "HF"       # which port symbols refuel the vessel
    # Ports (H, F, pickups, drop-offs) must be dead ends: exactly one non-land neighbour, and
    # that neighbour is open water. The ship can enter a port only on purpose and never sails
    # through one. False allows the old pass-through ports (maps/open_ports_10x10.txt).
    dead_end_ports: bool = True
    # enemy index (reading order of 'E' on the map) -> list of patrol cells.
    # An enemy with no entry is stationary (its patrol region is its start cell).
    patrols: dict[int, list[Cell]] = field(default_factory=dict)
    # Place home on a proto-map (a map with no 'H'): each listed land cell becomes a home port.
    # One cell gives a playable map. Several give the union used by the map generator's pruning
    # solve: every listed cell refuels and counts as home for "done"; the first is the start.
    homes: list[Cell] = field(default_factory=list)


class World:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        rows = [ln.split() for ln in _map_lines(cfg.map_text) if not _directive(ln)]
        bad = sorted({ch for r in rows for ch in r if len(ch) != 1})
        assert not bad, f"map symbols must be single characters (comments start with //): {bad}"
        self.H, self.W = len(rows), len(rows[0])
        assert all(len(r) == self.W for r in rows), "map rows must have equal length"
        if cfg.homes:
            assert not any("H" in r for r in rows), "map already has a home 'H'; homes= is for proto-maps"
            rows = [list(r) for r in rows]
            for r, c in cfg.homes:
                assert rows[r][c] == "#", f"a placed home must be land (a coastal cell), not '{rows[r][c]}' at {(r, c)}"
                rows[r][c] = "H"

        self.grid = rows
        self.land: set[Cell] = set()
        self.mines: set[Cell] = set()
        self.refuel: set[Cell] = set()
        self.home: Cell | None = None
        pickups: dict[str, Cell] = {}
        dropoffs: dict[str, Cell] = {}
        self.enemy_starts: list[Cell] = []

        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                p = (r, c)
                if ch == "#":
                    self.land.add(p)
                elif ch == "M":
                    self.mines.add(p)
                elif ch == "E":
                    self.enemy_starts.append(p)
                elif ch == "H":
                    assert self.home is None or cfg.homes, "map needs exactly one home port 'H'"
                    self.home = p
                elif ch.islower():
                    pickups[ch] = p
                elif ch.isupper() and ch not in "HFME":
                    dropoffs[ch.lower()] = p
                if ch in cfg.refuel_symbols:
                    self.refuel.add(p)
        assert self.home is not None, "map needs a home port 'H'"
        self.home = tuple(cfg.homes[0]) if cfg.homes else self.home
        self.homes: set[Cell] = {tuple(h) for h in cfg.homes} or {self.home}
        assert set(pickups) == set(dropoffs), "every pickup 'a' needs a drop-off 'A'"
        # Home carries no delivery. One symbol per cell already guarantees it;
        # the check stays in case the map format ever allows several roles per cell.
        assert self.home not in {*pickups.values(), *dropoffs.values()}, \
            "home port must not be a pickup or drop-off"
        self.ports: set[Cell] = {*self.homes, *self.refuel, *pickups.values(), *dropoffs.values()}
        if cfg.dead_end_ports:
            self._check_dead_end_ports()
        keys = sorted(pickups)
        self.task_names = keys
        self.pickups = [pickups[k] for k in keys]
        self.dropoffs = [dropoffs[k] for k in keys]
        self.K = len(keys)

        # Enemy patrol regions and their (uniform) move tables
        self.patrol_regions: list[set[Cell]] = []
        self.enemy_moves: list[dict[Cell, list[Cell]]] = []
        for i, start in enumerate(self.enemy_starts):
            region = set(map(tuple, cfg.patrols.get(i, [start])))
            region.add(start)
            bad = sorted(c for c in region if not self.passable(c) or c in self.ports or c in self.mines)
            assert not bad, f"enemy {i} patrol cells must be open water, not land, ports or mines: {bad}"
            self.patrol_regions.append(region)
            table = {}
            for cell in region:
                nxt = [cell] + [(cell[0] + dr, cell[1] + dc) for dr, dc in MOVES.values()
                                if (cell[0] + dr, cell[1] + dc) in region]
                table[cell] = nxt
            self.enemy_moves.append(table)

    def _check_dead_end_ports(self):
        for p in sorted(self.ports):
            nbrs = [(p[0] + dr, p[1] + dc) for dr, dc in MOVES.values()]
            open_nbrs = [q for q in nbrs if self.passable(q)]
            sym = self.grid[p[0]][p[1]]
            assert len(open_nbrs) == 1, (
                f"port '{sym}' at {p} must be a dead end with exactly one non-land neighbour, "
                f"has {len(open_nbrs)}: {open_nbrs} (set dead_end_ports=False for open-port maps)")
            q = open_nbrs[0]
            assert q not in self.ports and q not in self.mines, (
                f"port '{sym}' at {p} must be entered from open water, not from "
                f"'{self.grid[q[0]][q[1]]}' at {q}")

    def entrance(self, port: Cell) -> Cell:
        """The single water cell a dead-end port is entered from."""
        (q,) = [(port[0] + dr, port[1] + dc) for dr, dc in MOVES.values()
                if self.passable((port[0] + dr, port[1] + dc))]
        return q

    # ------------------------------------------------------------------ helpers
    def in_bounds(self, p: Cell) -> bool:
        return 0 <= p[0] < self.H and 0 <= p[1] < self.W

    def passable(self, p: Cell) -> bool:
        return self.in_bounds(p) and p not in self.land

    def captured(self, pos: Cell, enemies: tuple[Cell, ...]) -> bool:
        R = self.cfg.capture_radius
        return any(max(abs(pos[0] - e[0]), abs(pos[1] - e[1])) <= R for e in enemies)

    def stranded(self, pos: Cell, fuel: int) -> bool:
        """Proposition e: not at a refuel port and can't afford even a calm move."""
        return pos not in self.refuel and fuel < self.cfg.calm_cost

    # ------------------------------------------------------------------ mission rules
    def next_cargo(self, cargo: tuple[int, ...], pos: Cell) -> tuple[int, ...]:
        """Cargo status after arriving at `pos`. One entry per delivery: 0 = not picked up,
        1 = carrying, 2 = delivered."""
        return tuple(1 if c == 0 and pos == pickup else 2 if c == 1 and pos == dropoff else c
                     for c, pickup, dropoff in zip(cargo, self.pickups, self.dropoffs))

    def overloaded(self, cargo: tuple[int, ...]) -> bool:
        return cargo.count(1) > self.cfg.cargo_capacity

    def mission_done(self, cargo: tuple[int, ...], pos: Cell) -> bool:
        return all(c == 2 for c in cargo) and pos in self.homes

    def outcome(self, pos: Cell, fuel: int, cargo: tuple[int, ...], enemies, mines=None) -> str | None:
        """How the mission ends in this state ("mine", "captured", "overloaded", "stranded" or
        "success"), or None if it goes on. `mines` defaults to the map's."""
        if pos in (self.mines if mines is None else mines):
            return "mine"
        if self.captured(pos, enemies):
            return "captured"
        if self.overloaded(cargo):
            return "overloaded"
        if self.stranded(pos, fuel):
            return "stranded"
        return "success" if self.mission_done(cargo, pos) else None

    # ------------------------------------------------------------------ dynamics
    def vessel_outcomes(self, pos: Cell, fuel: int, action: str):
        """Distribution over (pos', fuel', fuel_spent). None if the action is unavailable.

        Assumption (configurable by editing here): if the drawn sea state costs more
        fuel than the vessel has, the move does not happen; the vessel stays put
        and burns the idle cost instead.
        """
        cfg = self.cfg
        if action == "WAIT":
            spent = min(cfg.idle_cost, fuel)
            f2 = cfg.max_fuel if pos in self.refuel else fuel - spent
            return [(1.0, pos, f2, spent)]

        dr, dc = MOVES[action]
        target = (pos[0] + dr, pos[1] + dc)
        if not self.passable(target):
            return None
        out: dict[tuple, float] = {}
        for p, cost in ((1 - cfg.p_rough, cfg.calm_cost), (cfg.p_rough, cfg.rough_cost)):
            if p <= 0:
                continue
            if fuel >= cost:
                p2, spent = target, cost
            else:
                p2, spent = pos, min(cfg.idle_cost, fuel)
            f2 = cfg.max_fuel if p2 in self.refuel else fuel - spent
            key = (p2, f2, spent)
            out[key] = out.get(key, 0.0) + p
        return [(p, *k) for k, p in out.items()]

    def enemy_outcomes(self, enemies: tuple[Cell, ...]):
        """[(prob, positions)]: each enemy independently stays or moves to a neighbouring cell of
        its patrol region, all equally likely. Without a patrol it stays at its start cell."""
        options = [self.enemy_moves[i][e] for i, e in enumerate(enemies)]
        p = 1.0
        for o in options:
            p /= len(o)
        return [(p, combo) for combo in cartesian(*options)]
