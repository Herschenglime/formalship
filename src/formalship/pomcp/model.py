"""The partially observable problem: what the ship knows, what is hidden, and what a step does.

The hidden part (mines and enemies) is passed around as a `Threats` value. The simulator passes
the real threats and the planner passes the ones it imagines, so both use the same `step`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..common.world import MOVES, Cell, World

SCAN = "SCAN"
ACTIONS = (*MOVES, "WAIT", SCAN)


@dataclass(frozen=True)
class RadarConfig:
    enabled: bool = True
    detection_prob: float = 0.85
    false_positive_prob: float = 0.0
    scan_cost: int = 1
    radius: int = 2          # a scan covers the square this many cells out: 2 = 5x5

    def __post_init__(self):
        if not 0 <= self.detection_prob <= 1:
            raise ValueError("detection probability must be in [0, 1]")
        if not 0 <= self.false_positive_prob <= 1:
            raise ValueError("false-positive probability must be in [0, 1]")
        if self.scan_cost < 0 or self.radius < 0:
            raise ValueError("scan cost and radius cannot be negative")


@dataclass(frozen=True)
class Threats:
    """One possible answer to "where is everything right now?"."""
    mines: frozenset[Cell]
    enemies: tuple[Cell, ...]         # enemies that stay still, anywhere on the map
    patrols: tuple[Cell, ...] = ()    # one position per patrolling enemy, inside its patrol area


Route = dict[Cell, list[Cell]]        # a patrol area: the cells an enemy can be in after each cell


@dataclass(frozen=True)
class Observation:
    """What a scan reports."""
    cells: frozenset[Cell]
    mine_hits: frozenset[Cell]
    enemy_hits: frozenset[Cell]


@dataclass(frozen=True)
class PublicState:
    """Everything the ship knows for certain."""
    position: Cell
    fuel: int
    cargo: tuple[int, ...]
    scans: frozenset[tuple[Cell, int]] = frozenset()   # (cell, n) for the n-th scan made from it
    known_mines: frozenset[Cell] = frozenset()         # found by a radar without false positives
    known_enemies: frozenset[Cell] = frozenset()       # still enemies only: a patrol moves on

    def scans_here(self) -> int:
        n = 0
        while (self.position, n) in self.scans:
            n += 1
        return n


def public_world(world: World) -> World:
    """The same map without its mines and enemies: all the planner is given."""
    grid = "\n".join(" ".join("." if ch in "ME" else ch for ch in row) for row in world.grid)
    return World(replace(world.cfg, map_text=grid, patrols={}, homes=[]))


def patrol_routes(world: World) -> tuple[Route, ...]:
    """The patrol areas of the enemies that move. The ship knows the areas, not the positions."""
    routes = tuple(world.enemy_moves[i] for i in sorted(world.cfg.patrols))
    if sum(map(len, routes)) != len({c for route in routes for c in route}):
        raise ValueError("patrol areas must not overlap: a radar report could not be matched to an enemy")
    return routes


def still_enemies(world: World) -> tuple[Cell, ...]:
    return tuple(e for i, e in enumerate(world.enemy_starts) if i not in world.cfg.patrols)


def threat_cells(world: World, routes: tuple[Route, ...] = ()) -> list[Cell]:
    """Where a mine or a still enemy can be: any water cell that is not a port or a patrol area."""
    taken = world.ports.union(*routes)
    return [(r, c) for r in range(world.H) for c in range(world.W)
            if world.passable((r, c)) and (r, c) not in taken]


def scan_cells(world: World, position: Cell, radius: int) -> frozenset[Cell]:
    r, c = position
    return frozenset((i, j) for i in range(r - radius, r + radius + 1)
                     for j in range(c - radius, c + radius + 1) if world.in_bounds((i, j)))


def scan(world: World, position: Cell, threats: Threats, radar: RadarConfig, rng) -> Observation:
    """Each threat in range shows up with the detection probability, and each cell without one
    with the false-positive probability, independently."""
    cells = scan_cells(world, position, radar.radius)

    def hits(present):
        return frozenset(c for c in sorted(cells) if rng.random() < (
            radar.detection_prob if c in present else radar.false_positive_prob))

    return Observation(cells, hits(threats.mines), hits(threats.enemies + threats.patrols))


def step(world: World, state: PublicState, threats: Threats, action: str, radar: RadarConfig, rng,
         routes: tuple[Route, ...] = ()):
    """One step with the given hidden threats: (next state, observation or None, fuel spent,
    outcome, next threats). The outcome is None while the mission goes on (see World.outcome).

    The patrols move at the same time as the ship, as in the fully observable model. A scan takes a
    step too, and reports where the enemies are after it."""
    if routes:
        threats = Threats(threats.mines, threats.enemies, tuple(
            route[e][int(rng.random() * len(route[e]))] for route, e in zip(routes, threats.patrols)))
    if action == SCAN:
        obs = scan(world, state.position, threats, radar, rng)
        mines, enemies = state.known_mines, state.known_enemies
        if radar.false_positive_prob == 0:
            mines = mines | obs.mine_hits
            enemies = enemies | {c for c in obs.enemy_hits if not any(c in route for route in routes)}
        spent = radar.scan_cost
        fuel = world.cfg.max_fuel if state.position in world.refuel else state.fuel - spent   # as when waiting
        nxt = PublicState(state.position, fuel, state.cargo,
                          state.scans | {(state.position, state.scans_here())}, mines, enemies)
    else:
        obs, u = None, rng.random()
        for prob, pos, fuel, spent in world.vessel_outcomes(state.position, state.fuel, action):
            u -= prob
            if u < 0:
                break
        nxt = PublicState(pos, fuel, world.next_cargo(state.cargo, pos),
                          state.scans, state.known_mines, state.known_enemies)
    outcome = world.outcome(nxt.position, nxt.fuel, nxt.cargo, threats.enemies + threats.patrols, threats.mines)
    return nxt, obs, spent, outcome, threats
