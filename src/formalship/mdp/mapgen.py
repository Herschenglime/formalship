"""Map generator: `formalship mapgen`.

Rejection sampling. Each attempt builds a candidate step by step, runs cheap checks after each
step and the solver last; a failed attempt moves on to the next sub-seed [seed, attempt]:

1. many small islands (island_size cells, island_gap apart, off the map edge), each grown as a
   rounded, slightly elliptical blob with no one-cell inlets; the water must stay connected;
2. port sites: land cells with exactly one water neighbour (their entrance);
3. roles: K pickup/drop-off pairs at least `min_pair_distance` moves apart, then fuel ports added
   greedily until the range rule holds (see `range_rule_ok`);
4. mines on open water, never on an entrance, keeping the water connected and the range rule;
5. one patrol zone per enemy: a connected region of `zone_size` water cells grown from a cell on
   the delivery route, out of capture range of every port;
6. cheap checks: the map loads, and every port entrance is reachable from every other;
7. home chosen after solving . The layout without home is the proto-map. One
   pruning solve over the union of all candidate homes (every candidate refuels and counts as
   home), then exact solves for the candidates that survive it. With min_pr = 1 a candidate
   wins if its start is in Attr(F_h); with min_pr < 1 it wins if min_pr <= Pr_max < 1 (a MaxSat
   instance), and candidates may then lie beyond the rough-sea range of fuel.

Outputs: the instance (a normal map file with home placed) and the proto-map (no home, one
`home-candidate r,c pr=...` line per candidate: pr=1, pr<1, a value, or pr=? if not evaluated).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .factored import FactoredProductMDP
from ..common.world import MOVES, Config, World

VERSION = 2
Cell = tuple[int, int]
INF = 10**9
FILTERS = {
    "patrol-matters": "the expected min-fuel cost from the start is higher with patrols than with "
                      "the enemies held at their start cells (and both are guaranteed)",
    "detour": "the expected min-fuel cost is at least detour_factor x the expected fuel of the "
              "shortest delivery tour (refuelling, waiting or threats force a longer route)",
    "attr-share": "|Attr(F)| is at most max_attr_share of the non-bad states",
}


@dataclass(frozen=True)
class Params:
    """Generator parameters. zone_size is small because two 3x3 patrol zones are
    too slow to solve inside the rejection loop."""
    H: int = 16
    W: int = 16
    deliveries: int = 2
    enemies: int = 2
    zone_size: int = 4
    mines: int = 4
    land_fraction: float = 0.2
    island_size: tuple[int, int] = (5, 12)   # cells per island: many small islands
    island_gap: int = 2                      # water cells between islands (Chebyshev)
    fuel_budget: int = 6
    max_fuel: int | None = None      # None: scale with the map, see `fuel`
    calm_cost: int = 2
    rough_cost: int = 3
    p_rough: float = 0.2
    capture_radius: int = 1
    min_pr: float = 1.0
    min_pair_distance: int = 6
    all_homes: bool = False          # evaluate every candidate home, not just until one wins
    max_attempts: int = 500
    # Optional "interesting" filters, checked on the chosen instance; see FILTERS.
    filters: tuple[str, ...] = ()
    max_attr_share: float = 0.5      # attr-share: |Attr(F)| <= this share of the non-bad states
    detour_factor: float = 1.1       # detour: expected min-fuel >= this x the shortest tour's

    @property
    def fuel(self) -> int:
        """Tank size. Scaled with the map so the range rule gives similar maps at every size:
        rough_cost * ceil(0.6 * side), i.e. 18 on 10x10 and 30 on 16x16."""
        if self.max_fuel is not None:
            return self.max_fuel
        return self.rough_cost * math.ceil(0.6 * max(self.H, self.W))

    @property
    def R(self) -> int:
        """Guaranteed range: moves between refuels when every move is rough."""
        return self.fuel // self.rough_cost

    def config(self, text: str, **kw) -> Config:
        return Config(text, max_fuel=self.fuel, calm_cost=self.calm_cost, rough_cost=self.rough_cost,
                      p_rough=self.p_rough, capture_radius=self.capture_radius, **kw)


@dataclass
class Generated:
    seed: int
    attempt: int
    home: Cell
    instance: str
    proto: str
    name: str
    stats: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)   # reason -> number of failed attempts


# ----------------------------------------------------------------------- grid helpers
def _nbrs(cell: Cell, H: int, W: int):
    for dr, dc in MOVES.values():
        r, c = cell[0] + dr, cell[1] + dc
        if 0 <= r < H and 0 <= c < W:
            yield (r, c)


def mask(cells, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    for r, c in cells:
        m[r, c] = True
    return m


def land_of(world: World) -> np.ndarray:
    """Land mask of a loaded map, counting every port as land (ports are coastal land cells)."""
    m = np.array([[ch == "#" for ch in row] for row in world.grid])
    for p in world.ports:
        m[p] = True
    return m


def _bfs(land: np.ndarray, blocked, start: Cell) -> np.ndarray:
    """Moves from `start` to every water cell, avoiding `blocked`; INF where unreachable."""
    H, W = land.shape
    D = np.full((H, W), INF)
    if land[start] or start in blocked:
        return D
    D[start] = 0
    q = deque([start])
    while q:
        u = q.popleft()
        for v in _nbrs(u, H, W):
            if not land[v] and v not in blocked and D[v] == INF:
                D[v] = D[u] + 1
                q.append(v)
    return D


def _path(land, blocked, a: Cell, b: Cell) -> list[Cell]:
    """A shortest water path from a to b (inclusive), or [] if none."""
    D = _bfs(land, blocked, b)
    if D[a] == INF:
        return []
    H, W = land.shape
    path = [a]
    while path[-1] != b:
        path.append(min(_nbrs(path[-1], H, W), key=lambda v: D[v]))
    return path


def water_connected(land: np.ndarray, blocked=()) -> bool:
    """Is all water (minus `blocked`) one 4-connected region?"""
    blocked = set(blocked)
    water = [tuple(map(int, rc)) for rc in zip(*np.nonzero(~land)) if tuple(map(int, rc)) not in blocked]
    if not water:
        return False
    return int((_bfs(land, blocked, water[0]) < INF).sum()) == len(water)


def port_sites(land: np.ndarray) -> dict[Cell, Cell]:
    """Coastal land cells that can be dead-end ports: exactly one water neighbour (the entrance);
    the others are land or the map edge. Site -> entrance."""
    H, W = land.shape
    out = {}
    for r, c in zip(*np.nonzero(land)):
        cell = (int(r), int(c))
        water = [v for v in _nbrs(cell, H, W) if not land[v]]
        if len(water) == 1:
            out[cell] = water[0]
    return out


# ----------------------------------------------------------------------- range rule
class _Dist:
    """Port-to-port move counts: water moves between entrances + 1 out + 1 in."""

    def __init__(self, land, blocked):
        self.land, self.blocked, self.cache = land, set(blocked), {}

    def water(self, a: Cell, b: Cell) -> int:
        if a not in self.cache:
            self.cache[a] = _bfs(self.land, self.blocked, a)
        return int(self.cache[a][b])

    def ports(self, ea: Cell, eb: Cell) -> int:
        d = self.water(ea, eb)
        return d + 2 if d < INF else INF


def range_rule_ok(land, mines, cargo: dict[Cell, Cell], refuel: dict[Cell, Cell], R: int) -> bool:
    """The range rule, with d = port-to-port moves (in and out counted) avoiding mines:
    - every cargo port p has refuel ports f1, f2 with d(f1, p) + d(p, f2) <= R, i.e.
      2 * min_f d(f, p) <= R;
    - the refuel ports are connected by legs with d <= R.
    `cargo` and `refuel` map port cells to their entrances."""
    if not refuel:
        return False
    dist = _Dist(land, mines)
    fuel = list(refuel.values())
    for e in cargo.values():
        if 2 * min(dist.ports(f, e) for f in fuel) > R:
            return False
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j in range(len(fuel)):
            if j not in seen and dist.ports(fuel[i], fuel[j]) <= R:
                seen.add(j)
                stack.append(j)
    return len(seen) == len(fuel)


# ----------------------------------------------------------------------- step 1: land
def _island(rng, p: Params, land: np.ndarray, n: int):
    """Cells of one new island of n cells, or None if it does not fit.

    The island grows from a random centre, always adding the frontier cell with the smallest
    score: its distance from the centre in a randomly stretched and rotated frame (an ellipse),
    plus a little noise, minus a bonus for each side it shares with the island. That gives
    compact, rounded blobs instead of the square or armed shapes of plain random growth. Inlets
    (water with land on 3 or 4 sides) are then filled; an island that fills its bounding box (a
    rectangle) or has more than one spur (a one-cell arm) is rejected. The island keeps
    more than island_gap cells (Chebyshev) from every other island and stays off the map edge."""
    H, W = land.shape
    g = p.island_gap
    pad = np.pad(land, g)
    near = np.zeros_like(land)
    for dr in range(2 * g + 1):
        for dc in range(2 * g + 1):
            near |= pad[dr:dr + H, dc:dc + W]
    free = ~near
    free[0, :] = free[-1, :] = free[:, 0] = free[:, -1] = False
    cells = np.argwhere(free)
    if not len(cells):
        return None
    cr, cc = cells[int(rng.integers(len(cells)))]
    theta = rng.uniform(0, np.pi)
    stretch = rng.uniform(1.0, 1.4)
    rr, cc_ = np.mgrid[0:H, 0:W]
    u = (rr - cr) * np.cos(theta) + (cc_ - cc) * np.sin(theta)
    v = -(rr - cr) * np.sin(theta) + (cc_ - cc) * np.cos(theta)
    score = np.hypot(u, v * stretch) + rng.normal(0, 0.25, size=(H, W))
    isl = {(int(cr), int(cc))}

    def touching(x):
        return sum(w in isl for w in _nbrs(x, H, W))

    while len(isl) < n:
        frontier = {v_ for u_ in isl for v_ in _nbrs(u_, H, W) if free[v_] and v_ not in isl}
        if not frontier:
            return None
        # Prefer cells that already touch the island on several sides: compact, no thin arms.
        isl.add(min(frontier, key=lambda x: score[x] - 0.8 * touching(x)))
    while True:  # fill inlets
        inlets = {v_ for u_ in isl for v_ in _nbrs(u_, H, W) if v_ not in isl
                  and sum(w in isl for w in _nbrs(v_, H, W)) >= 3}
        if not inlets:
            break
        if not all(free[v_] for v_ in inlets):
            return None
        isl |= inlets
    rows, cols = zip(*isl)
    if len(isl) >= 6 and len(isl) == (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1):
        return None  # a rectangle
    if len(isl) >= 6 and sum(touching(x) == 1 for x in isl) > 1:
        return None  # thin arms
    if not p.island_size[0] <= len(isl) <= p.island_size[1]:
        return None
    return isl


def grow_land(rng, p: Params) -> np.ndarray:
    """Many small islands (island_size cells each, island_gap water cells apart, none touching the
    map edge), added one by one until the land fraction is reached or no more fit."""
    H, W = p.H, p.W
    land = np.zeros((H, W), bool)
    target = round(p.land_fraction * H * W)
    lo, hi = p.island_size
    misses = 0
    while target - land.sum() >= lo / 2 and misses < 200:
        n = int(rng.integers(lo, hi + 1))
        n = max(lo, min(n, int(target - land.sum())))
        isl = _island(rng, p, land, n)
        if isl is None:
            misses += 1
            continue
        for c in isl:
            land[c] = True
    return land


# ----------------------------------------------------------------------- one attempt
def _cheb(a: Cell, b: Cell) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _choice(rng, items):
    items = list(items)
    return items[int(rng.integers(len(items)))] if items else None


def _attempt(p: Params, rng):
    """One candidate layout (steps 1-6) as a dict, or a string giving the reason it failed."""
    assert p.deliveries <= 4, "drop-off letters A-D only (E, F, H, M are reserved)"
    H, W = p.H, p.W
    land = grow_land(rng, p)
    if not water_connected(land):
        return "water split"
    sites = port_sites(land)
    used: dict[Cell, str] = {}

    def free(s):
        return s not in used and not any(v in used for v in _nbrs(s, H, W))

    dist = _Dist(land, ())

    def fuelable(s):
        """Some other free site could refuel s within the range rule (2 d <= R)."""
        return any(t != s and free(t) and t not in _nbrs(s, H, W) and 2 * dist.ports(sites[t], sites[s]) <= p.R
                   for t in sites)

    # --- cargo, only at sites that a fuel port can cover
    for i in range(p.deliveries):
        a = _choice(rng, [s for s in sites if free(s) and fuelable(s)])
        if a is None:
            return "no site for a pickup"
        used[a] = "abcd"[i]
        far = [s for s in sites if free(s) and fuelable(s)
               and p.min_pair_distance <= dist.ports(sites[a], sites[s]) < INF]
        b = _choice(rng, far)
        if b is None:
            return "no site far enough for a drop-off"
        used[b] = "ABCD"[i]
    cargo = {s: sites[s] for s in used}
    # --- fuel: cover every cargo port, then connect the refuel ports
    fuel: dict[Cell, Cell] = {}
    for s, e in sorted(cargo.items(), key=lambda kv: rng.random()):
        if fuel and 2 * min(dist.ports(f, e) for f in fuel.values()) <= p.R:
            continue
        opts = [t for t in sites if free(t)]
        if not opts:
            return "no site for fuel"
        best = min(dist.ports(sites[t], e) for t in opts)
        if 2 * best > p.R:
            return "cargo port out of fuel range"
        t = _choice(rng, [t for t in opts if dist.ports(sites[t], e) == best])
        used[t], fuel[t] = "F", sites[t]
    while True:
        ents = list(fuel.values())
        comp, stack = {0}, [0]
        while stack:
            i = stack.pop()
            for j in range(len(ents)):
                if j not in comp and dist.ports(ents[i], ents[j]) <= p.R:
                    comp.add(j)
                    stack.append(j)
        if len(comp) == len(ents):
            break
        inside = [ents[i] for i in comp]
        outside = [ents[j] for j in range(len(ents)) if j not in comp]
        opts = [t for t in sites if free(t) and min(dist.ports(sites[t], e) for e in inside) <= p.R]
        if not opts:
            return "fuel ports cannot be connected"
        gap = {t: min(dist.ports(sites[t], e) for e in outside) for t in opts}
        t = _choice(rng, [t for t in opts if gap[t] == min(gap.values())])
        used[t], fuel[t] = "F", sites[t]
    if len(fuel) > p.fuel_budget:
        return "fuel budget exceeded"
    # --- mines: open water, never an entrance of any site
    entrances = set(sites.values())
    mines: set[Cell] = set()
    water = [(int(r), int(c)) for r, c in zip(*np.nonzero(~land)) if (int(r), int(c)) not in entrances]
    for _ in range(p.mines):
        for _try in range(20):
            m = _choice(rng, [w for w in water if w not in mines])
            if m is not None and water_connected(land, mines | {m}):
                mines.add(m)
                break
        else:
            return "mines would split the water"
    if not range_rule_ok(land, mines, cargo, fuel, p.R):
        return "range rule broken by mines"
    # --- patrol zones across the delivery route
    ports = set(used)
    order = [s for i in range(p.deliveries) for s in (next(k for k, v in used.items() if v == "abcd"[i]),
                                                      next(k for k, v in used.items() if v == "ABCD"[i]))]
    route = []
    for x, y in zip(order, order[1:]):
        route += _path(land, mines, sites[x], sites[y])
    # Zone cells stay out of capture range of every port, and one move further from every used
    # entrance: an enemy that can reach capture range of an entrance in one move leaves no safe
    # moment to pass, and the map would fail the almost-sure check anyway.
    allowed = {w for w in water if w not in mines
               and all(_cheb(w, s) > p.capture_radius for s in ports)
               and all(_cheb(w, sites[s]) > p.capture_radius + 1 for s in used)}
    zones: list[list[Cell]] = []
    for _ in range(p.enemies):
        taken = {z for zone in zones for z in zone}
        centres = [c for c in dict.fromkeys(route) if c in allowed
                   and all(_cheb(c, z) > 2 for z in taken)] or [c for c in allowed if c not in taken]
        zone = None
        for _try in range(10):
            c = _choice(rng, centres)
            if c is None:
                return "no zone centre"
            grown = [c]
            while len(grown) < p.zone_size:
                fr = [v for u in grown for v in _nbrs(u, H, W) if v in allowed and v not in taken and v not in grown]
                if not fr:
                    break
                grown.append(_choice(rng, fr))
            if len(grown) == p.zone_size:
                zone = grown
                break
        if zone is None:
            return "zone cannot grow"
        zones.append(zone)
    starts = [_choice(rng, z) for z in zones]
    # --- cheap checks: every entrance reachable from every other, around stationary threats
    threat = {w for z in zones if len(z) == 1 for w in water if _cheb(w, z[0]) <= p.capture_radius}
    ents = [sites[s] for s in used]
    D0 = _bfs(land, mines | threat, ents[0])
    if any(D0[e] == INF for e in ents):
        return "entrances unreachable"
    return dict(land=land, sites=sites, used=used, fuel=fuel, mines=mines, zones=zones, starts=starts)


# ----------------------------------------------------------------------- text
def _rows(lay, home: Cell | None) -> list[str]:
    H, W = lay["land"].shape
    g = [["#" if lay["land"][r, c] else "." for c in range(W)] for r in range(H)]
    for (r, c), sym in lay["used"].items():
        g[r][c] = sym
    for r, c in lay["mines"]:
        g[r][c] = "M"
    for r, c in lay["starts"]:
        g[r][c] = "E"
    if home is not None:
        g[home[0]][home[1]] = "H"
    return [" ".join(row) for row in g]


def _patrol_lines(lay) -> list[str]:
    """Enemies are numbered in reading order of 'E' on the map."""
    order = sorted(range(len(lay["starts"])), key=lambda i: lay["starts"][i])
    return [f"patrol {k}: " + " ".join(f"{r},{c}" for r, c in sorted(lay["zones"][i]))
            for k, i in enumerate(order)]


def _patrols(lay) -> dict[int, list[Cell]]:
    order = sorted(range(len(lay["starts"])), key=lambda i: lay["starts"][i])
    return {k: sorted(lay["zones"][i]) for k, i in enumerate(order)}


def _header(p: Params, seed, attempt, what: str, stats: dict) -> list[str]:
    params = {k: v for k, v in asdict(p).items() if k not in ("all_homes", "max_attempts")}
    params["max_fuel"] = p.fuel
    params["island_size"] = f"{p.island_size[0]}-{p.island_size[1]}"
    params["filters"] = ",".join(p.filters) or "none"
    lines = [f"// {what}, generated by `formalship mapgen` v{VERSION}, seed {seed}, attempt {attempt}",
             "// params: " + " ".join(f"{k}={v}" for k, v in params.items()),
             f"// load with: --max-fuel {p.fuel} --patrol"]
    if stats:
        lines.append("// solver: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    return lines


# ----------------------------------------------------------------------- step 7: choose home
def _solve(world):
    from . import solvers
    fa = FactoredProductMDP(world)
    at = solvers.almost_sure_attractor(fa, fa.goal_mask())
    return fa, at


def _choose_home(p: Params, lay, rng):
    """(home, pr per candidate, stats), or a string giving the reason no home qualifies."""
    from . import solvers
    proto_rows = _rows(lay, None)
    proto_text = "\n".join(proto_rows + _patrol_lines(lay))
    patrols = _patrols(lay)
    sites, used, fuel = lay["sites"], lay["used"], lay["fuel"]
    H, W = lay["land"].shape
    dist = _Dist(lay["land"], lay["mines"])
    reach = p.R if p.min_pr >= 1.0 else p.fuel // p.calm_cost
    cands = [s for s in sites if s not in used and not any(v in used for v in _nbrs(s, H, W))
             and sites[s] not in lay["mines"]
             and min(dist.ports(sites[s], f) for f in fuel.values()) <= reach]
    if not cands:
        return "no candidate home in range"
    pr = {h: "?" for h in cands}
    # Pruning solve over the union of all candidates.
    try:
        union = World(p.config(proto_text, homes=sorted(cands), dead_end_ports=False, patrols=patrols))
        fa_u = FactoredProductMDP(union, all_starts=True)
    except AssertionError:
        return "map rejected by the loader"
    at_u = solvers.almost_sure_attractor(fa_u, fa_u.goal_mask())
    for h in cands:
        if h not in fa_u.starts:
            pr[h] = "0"                       # starts within capture range
        elif not at_u.attr[fa_u.starts[h]]:
            pr[h] = "<1"                      # pruned: cannot be almost-sure
    order = sorted(cands, key=lambda h: rng.random())
    chosen, stats, solved = None, {}, None
    for h in order:
        if pr[h] == "0" or (p.min_pr >= 1.0 and pr[h] == "<1"):
            continue
        try:  # the loader's own checks (dead-end ports, patrol cells): step 6
            world = World(p.config(proto_text, homes=[h], patrols=patrols))
        except AssertionError:
            return "map rejected by the loader"
        fa, at = _solve(world)
        if at.attr[fa.s0]:
            value, pr[h] = 1.0, "1"
        elif p.min_pr >= 1.0:
            value, pr[h] = 0.0, "<1"
        else:
            value = float(solvers.maxsat(fa, at.attr).pr_max[fa.s0])
            pr[h] = f"{value:.4f}"
        wins = value >= 1.0 if p.min_pr >= 1.0 else p.min_pr <= value < 1.0
        if wins and chosen is None:
            chosen, solved = h, (world, fa, at)
            stats = {"home": f"{h[0]},{h[1]}", "grid states": f"{fa.n:,}",
                     "|Attr(F)|": f"{int(at.attr.sum()):,}", "Pr_max(s0)": pr[h]}
            if not p.all_homes:
                break
    if chosen is None:
        return "no home meets min_pr"
    return chosen, pr, stats, solved


# ----------------------------------------------------------------------- step 8: filters
def shortest_tour_fuel(world: World) -> float:
    """Expected fuel of the shortest delivery tour, ignoring refuelling and enemies: home, then
    each pickup followed by its drop-off (best order of the deliveries), then home, in
    port-to-port moves avoiding mines, times the expected cost of one move."""
    from itertools import permutations
    land = land_of(world)
    dist = _Dist(land, world.mines)
    e = world.entrance
    best = INF
    for order in permutations(range(world.K)):
        stops = [world.home] + [x for i in order for x in (world.pickups[i], world.dropoffs[i])] + [world.home]
        best = min(best, sum(dist.ports(e(a), e(b)) for a, b in zip(stops, stops[1:])))
    cfg = world.cfg
    return best * ((1 - cfg.p_rough) * cfg.calm_cost + cfg.p_rough * cfg.rough_cost)


def _failed_filter(p: Params, lay, world, fa, at) -> str | None:
    """Name of the first filter the chosen instance fails, or None."""
    from . import solvers
    if not p.filters:
        return None
    F = fa.goal_mask()
    fuel = None
    if {"patrol-matters", "detour"} & set(p.filters):
        if not at.attr[fa.s0]:
            return next(f for f in p.filters if f in ("patrol-matters", "detour"))
        fuel = solvers.min_fuel_policy(fa, at.safe, F)[0][fa.s0]
    for name in p.filters:
        if name == "attr-share" and at.attr.sum() > p.max_attr_share * fa.not_bad_mask().sum():
            return name
        if name == "detour" and fuel < p.detour_factor * shortest_tour_fuel(world):
            return name
        if name == "patrol-matters":
            still = World(replace(world.cfg, patrols={}))
            fa0, at0 = _solve(still)
            if not at0.attr[fa0.s0]:
                return name
            fuel0 = solvers.min_fuel_policy(fa0, at0.safe, fa0.goal_mask())[0][fa0.s0]
            if not fuel > fuel0 + 1e-6:
                return name
    return None


# ----------------------------------------------------------------------- public API
def generate(p: Params, seed: int) -> Generated:
    """One map for `seed`: the same seed and parameters always give the same map."""
    from collections import Counter
    unknown = set(p.filters) - set(FILTERS)
    if unknown:
        raise ValueError(f"unknown filter(s) {sorted(unknown)}; choose from {sorted(FILTERS)}")
    why = Counter()
    for attempt in range(p.max_attempts):
        rng = np.random.default_rng([seed, attempt])
        lay = _attempt(p, rng)
        if isinstance(lay, str):
            why[lay] += 1
            continue
        res = _choose_home(p, lay, rng)
        if isinstance(res, str):
            why[res] += 1
            continue
        home, pr, stats, solved = res
        bad = _failed_filter(p, lay, *solved)
        if bad:
            why[f"filter {bad}"] += 1
            continue
        name = f"k{p.deliveries}_e{p.enemies}_s{seed:04d}"
        inst = _header(p, seed, attempt, "instance", stats) + _rows(lay, home) + _patrol_lines(lay)
        proto = (_header(p, seed, attempt, "proto-map (no home; see home-candidate lines)", {})
                 + _rows(lay, None) + _patrol_lines(lay)
                 + [f"home-candidate {r},{c} pr={pr[(r, c)]}" for r, c in sorted(pr)])
        return Generated(seed, attempt, home, "\n".join(inst) + "\n", "\n".join(proto) + "\n", name, stats,
                         dict(why.most_common()))
    raise RuntimeError(f"no map found for seed {seed} in {p.max_attempts} attempts: {dict(why.most_common())}")


def main(argv=None, prog=None) -> None:
    """Generate maps: `formalship mapgen --seed 7 [--count N]` writes each map to
    out/maps/ and its proto-map (the same layout with every candidate home) to out/proto/."""
    import argparse

    d = Params()
    ap = argparse.ArgumentParser(prog=prog, description=main.__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=1, help="maps for seeds seed, seed+1, ...")
    ap.add_argument("--size", type=int, default=d.H, help="grid is size x size")
    ap.add_argument("--deliveries", type=int, default=d.deliveries)
    ap.add_argument("--enemies", type=int, default=d.enemies)
    ap.add_argument("--zone-size", type=int, default=d.zone_size, help="water cells per patrol zone")
    ap.add_argument("--mines", type=int, default=d.mines)
    ap.add_argument("--land-fraction", type=float, default=d.land_fraction)
    ap.add_argument("--island-size", type=int, nargs=2, default=list(d.island_size), metavar=("MIN", "MAX"),
                    help="cells per island")
    ap.add_argument("--island-gap", type=int, default=d.island_gap, help="water cells between islands")
    ap.add_argument("--max-fuel", type=int, default=None, help="default scales with the map")
    ap.add_argument("--min-pr", type=float, default=d.min_pr,
                    help="1 = guaranteed maps; below 1 = MaxSat maps with min_pr <= Pr_max < 1")
    ap.add_argument("--all-homes", action="store_true", help="evaluate every candidate home")
    ap.add_argument("--filter", action="append", default=[], choices=sorted(FILTERS),
                    help="keep only maps that pass this check (repeatable): "
                         + "; ".join(f"{k}: {v}" for k, v in FILTERS.items()))
    ap.add_argument("--max-attr-share", type=float, default=d.max_attr_share)
    ap.add_argument("--out", type=Path, default=Path("out/maps"))
    ap.add_argument("--proto-out", type=Path, default=Path("out/proto"))
    ap.add_argument("--preview", action="store_true", help="also write a PNG of each instance")
    ap.add_argument("--grid", type=Path, default=None,
                    help="also draw every generated map into one PNG (a contact sheet)")
    ap.add_argument("--grid-cols", type=int, default=3)
    a = ap.parse_args(argv)
    p = Params(H=a.size, W=a.size, deliveries=a.deliveries, enemies=a.enemies, zone_size=a.zone_size,
               mines=a.mines, land_fraction=a.land_fraction, island_size=tuple(a.island_size),
               island_gap=a.island_gap, max_fuel=a.max_fuel, min_pr=a.min_pr,
               all_homes=a.all_homes, filters=tuple(a.filter), max_attr_share=a.max_attr_share)
    a.out.mkdir(parents=True, exist_ok=True)
    a.proto_out.mkdir(parents=True, exist_ok=True)
    sheet = []
    for seed in range(a.seed, a.seed + a.count):
        g = generate(p, seed)
        inst = a.out / f"{g.name}_home_{g.home[0]}_{g.home[1]}.txt"
        inst.write_text(g.instance)
        (a.proto_out / f"{g.name}.txt").write_text(g.proto)
        print(f"{inst}  (attempt {g.attempt}; " + ", ".join(f"{k} {v}" for k, v in g.stats.items()) + ")")
        if a.grid:
            from ..common.world import map_patrols
            w = World(p.config(g.instance, patrols=map_patrols(g.instance)))
            sheet.append((w, f"seed {seed}: home {g.home[0]},{g.home[1]}, |Attr(F)| {g.stats['|Attr(F)|']}"))
        if a.preview:
            from ..common.render import mission_frame, save_png, tile_size
            from ..common.world import map_patrols
            w = World(p.config(g.instance, patrols=map_patrols(g.instance)))
            save_png(mission_frame(w), inst.with_suffix(".png"), scale=max(64 // tile_size(), 1))
    if a.grid:
        from ..common.render import map_grid
        a.grid.parent.mkdir(parents=True, exist_ok=True)
        map_grid(sheet, a.grid, cols=a.grid_cols)
        print(f"wrote {a.grid}")
