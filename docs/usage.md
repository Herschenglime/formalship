# Usage

Every command has `--help`. Output goes to `out/` unless you say otherwise, and git ignores it.

- [Solve a map](#solve-a-map) · [Plan with hidden threats](#plan-with-hidden-threats) ·
  [One hidden patrol](#solve-the-problem-with-one-hidden-patrol) ·
  [Watch a mission](#watch-a-mission) · [Reproduce the results](#reproduce-the-results)
- [Map files](#map-files) · [Generate maps](#generate-maps) · [Compare policies over many maps](#compare-policies-over-many-maps)
- [Sprites](#sprites)

## Solve a map

```bash
uv run formalship mdp --patrol
```

| Option | Default | Meaning |
|---|---|---|
| `--map` | `maps/default_10x10.txt` | Map file |
| `--patrol` | off | Enemies move along the map's `patrol` lines. Otherwise they stay still |
| `--max-fuel` | 18 | Tank size |
| `--p-rough` | 0.2 | Chance that a move is rough: 3 fuel instead of 2. Waiting costs 1 |
| `--capacity` | 1 | Cargo loads the ship can carry at once |
| `--tau` | 0.5 | Softmax temperature. Keep it below 0.62 ([why](methods.md#2-softmax-a-temperature-limit)) |
| `--factored` | off | Much faster on large maps, with the same results ([how](methods.md#5-factored-product-mdp)) |
| `--episodes`, `--max-steps` | 1000, 300 | Simulated missions per policy, and the step limit of each |
| `--plot` | `out/mission.png` | Picture of one mission, next to the least safe fuel in every cell |
| `--record PATH` | | Save one mission to watch later |
| `--open-ports` | off | Allow ports that can be sailed through, as on `maps/open_ports_10x10.txt` |

The output gives the size of the product MDP, Win(G ¬bad), Attr(F), the best possible success
probability from the start (`Pr_max`), a map of the chosen actions, and simulated results:

| Policy | What it does |
|---|---|
| Switching: min-fuel | **The main policy.** Least expected fuel while success stays certain. MaxSat where it cannot be |
| Switching: softmax | The same, with a softmax instead of a minimum |
| Switching: APre witness | The first move found that keeps the guarantee and makes progress, without comparing fuel. "Guarantee only" in the figures |
| Greedy nearest-task | Goes straight to the next task and ignores fuel |
| Greedy + refuel heuristic | The same, but refuels based on the *average* fuel cost |

In the action maps, `^ v < >` are moves, `o` is waiting, `x` is outside Attr(F), and a blank cell is
never reached.

## Plan with hidden threats

```bash
uv run formalship pomcp
```

The ship does not see mines or enemies and has to scan for them. Enemies stay still unless you add
`--patrol`. To see patrols that cross the ship's routes, use the map made for it:

```bash
uv run formalship pomcp --patrol --map maps/radar_patrol_10x10.txt
```

| Option | Default | Meaning |
|---|---|---|
| `--map`, `--max-fuel` | `maps/pomcp_10x10.txt`, 18 | Map file and tank size |
| `--episodes`, `--max-steps`, `--seed` | 20, 400, 0 | Number of missions, step limit, first seed |
| `--simulations`, `--particles`, `--horizon` | 400, 400, 30 | Search effort per step. Lower is faster and worse |
| `--radar-detection` | 0.85 | Chance that a scan finds a threat in range |
| `--radar-false-positive` | 0 | Chance that a scan reports a threat in an empty cell. The planner copes badly with this |
| `--radar-cost`, `--radar-radius` | 1, 2 | Fuel per scan, and its reach. 2 covers a 5×5 square |
| `--scans-per-cell` | 3 | How often the ship may scan from one cell |
| `--no-radar-enabled` | | Take the radar away |
| `--patrol` | off | Enemies move along the map's `patrol` lines. The ship knows the patrol areas, not the positions |
| `--no-guidance` | off | Search without domain knowledge, for comparison |
| `--still-known` | off | The ship knows the mines and still enemies, so only patrols are hidden |
| `--reveal` | off | Tell the planner where everything is, for comparison |
| `--record PATH` | | Save the first mission to watch later |

## Solve the problem with one hidden patrol

```bash
uv run formalship belief
```

The ship knows the mines, the still enemies and the patrol area, but not where in it the patrol is. The
whole problem is solved before sailing, in about 20 seconds ([how](methods.md#8-one-hidden-patrol-solving-the-belief-mdp)).

| Option | Default | Meaning |
|---|---|---|
| `--map` | `maps/one_patrol_10x10.txt` | A map with exactly one `patrol` line |
| `--discount` | 0.99 | How much the value of finishing shrinks per step. Higher is more patient |
| `--resolution` | 8 | Beliefs are stored in steps of 1/8. Finer is slower and more accurate |
| `--radar-detection`, `--radar-cost`, `--radar-radius`, `--no-radar-enabled` | | The radar, as above |
| `--episodes`, `--record PATH` | 1000 | Missions to simulate, and a file to save the first one to |

Compare the last two values it prints: if the simulated value is close to the highest possible, the
policy is close to optimal.

## Watch a mission

```bash
uv run formalship mdp --patrol --record out/mission.json
uv run formalship watch out/mission.json
uv run formalship watch out/mission.json --gif out/mission.gif
```

Space plays and pauses, the left and right arrows step, Home and End jump, `+` and `-` change the
speed, and Escape quits. Radar missions show the real threats, which the planner cannot see.

## Reproduce the results

```bash
uv run formalship experiments     # run the missions, save the numbers to results/data/
uv run formalship figures         # draw every figure from those numbers
```

The POMCP experiments take most of the time, about 45 minutes on 24 cores. Name an experiment to run
only that one, or use `--missions 10` for a quick look.

## Map files

```
H # . # F # . # a #
. . . . . . . . . F
# . # . . M . . . #
b . F # . . . M . .

patrol 0: 5,3 5,4
```

| Symbol | Meaning |
|---|---|
| `.` `#` | Water, land |
| `H` | Home: the ship starts and finishes here, and can refuel |
| `F` | Fuel port |
| `M` | Mine |
| `E` | Enemy ship. Being in any of the 8 cells around it means capture |
| `a`, `b`, … | Cargo pickups |
| `A`, `B`, … | The matching drop-offs |

- Cells are (row, column), counted from 0 at the top left.
- Separate symbols with spaces. Lines starting with `//` are comments.
- Every port needs exactly one open neighbour, and it must be water. A ship can then only enter a port
  on purpose.
- `patrol 1: 6,3 6,4 6,5` lets enemy 1 move between those cells. Enemies are numbered from 0 in reading
  order. Each step, an enemy stays or moves to a neighbouring patrol cell, all equally likely.

**For a guaranteed mission,** every leg must be possible when all moves are rough. With an 18-unit tank
that is at most 6 moves between refuel ports.

## Generate maps

```bash
uv run formalship mapgen --seed 7 --preview      # one 16x16 map, about 10 s
uv run formalship mapgen --seed 0 --count 20     # seeds 0 to 19
uv run formalship mapgen --seed 1 --min-pr 0.7   # a map where success cannot be guaranteed
```

Every map is solved before it is kept, so success can be guaranteed unless you set `--min-pr`. The same
seed and options always give the same map. Each run writes the map to `out/maps/`, and the same layout
with every possible home to `out/proto/`. The comments at the top of a map give the options to solve it
with. The maps in `maps/generated/` were made this way and use a 30-unit tank:

```bash
uv run formalship mdp --map maps/generated/k2_e2_s0001_home_10_1.txt --max-fuel 30 --patrol --factored
```

Useful options: `--size`, `--deliveries`, `--enemies`, `--mines`, `--land-fraction`, `--zone-size`
(patrol cells per enemy), `--grid PNG` (all maps in one picture), and `--filter`, which keeps only maps
where `patrol-matters`, where threats or fuel force a `detour`, or where few states are safe
(`attr-share`).

## Compare policies over many maps

```bash
uv run formalship sweep --seeds 5 --enemies 1 2 --episodes 200
```

This writes one row per map and policy to `out/sweep.csv`: success, steps, fuel, solving time, and how
often the ship came within one move of an enemy's range.

## Sprites

The pictures are 32×32 pixel art, stored as PNGs in `src/formalship/common/assets/`.

```bash
uv run formalship render maps/default_10x10.txt --patrol --out out/map.png
uv run formalship sprite sheet                       # every sprite in one picture
uv run formalship sprite dump enemy > enemy.txt      # edit a sprite as text ...
uv run formalship sprite write enemy enemy.txt       # ... and save it
```
