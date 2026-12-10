# FormalShip

![One mission planned with a faulty radar. Redder water is more likely to hide a mine or an enemy ship. Faint ones are there but have not been found yet.](results/figures/dark/mission_radar.gif)

A ship with a small fuel tank has to collect cargo, deliver it and get home, past mines and enemy
ships. Rough seas make the fuel cost of every move uncertain. FormalShip plans these missions in two
settings:

- **Everything is visible.** The planner computes whether success can be *guaranteed*, and finds the
  cheapest plan that keeps the guarantee. If there is no guarantee, it finds the plan most likely to
  succeed.
- **The threats are hidden.** The ship has an unreliable radar and has to decide when scanning is worth
  the fuel. There are no guarantees here, only good odds.

This was the final project for EEL 5934, *Formal Methods in Robotics & AI*, at the University of Florida
(Fall 2026). The results and analysis are in the **[final report](docs/report.pdf)** (8 pages) and the
**[slides](docs/slides.pdf)**. The [PowerPoint version](docs/slides.pptx) also plays a recorded mission.

## Quick start

You need [uv](https://docs.astral.sh/uv/), which installs Python and everything else.

```bash
uv run formalship mdp --patrol                      # solve the default map and compare policies
uv run formalship belief                            # plan around one hidden patrol
uv run formalship pomcp --record out/radar.json     # plan with threats hidden anywhere
uv run formalship watch out/radar.json              # play back the first mission
uv run pytest                                       # run the tests
```

## Choosing a planner

| Command | What the ship cannot see | How it plans | Guarantee |
|---|---|---|---|
| `mdp` | Nothing is hidden | Solves the whole mission before sailing | Yes, if the map and tank allow it. Otherwise it maximizes the chance of success |
| `belief` | Where one enemy is in its patrol area | Solves for every belief before sailing | No |
| `pomcp` | Mines and enemies, anywhere in open water | Simulates hundreds of missions before each step | No |

All three print the share of simulated missions that succeed, and can save a mission to watch later with
`--record`. Tank size, sea conditions, the radar and the search effort are all options.

## Your own maps

Maps are text files, with one symbol per cell. These are the first rows of one:

```
H # . # F # . # a #
. . . . . . . . . F
# . # . . M . . . #
```

Pass one to a planner with `--map`, or generate one:

```bash
uv run formalship mapgen --seed 7 --preview
```

Generated maps are made so that `mdp` can guarantee success. The comments at the top of each one give the
options to use, such as a larger tank.

[docs/usage.md](docs/usage.md) explains the map format and every command and option.

## Finding your way around

| Path | Contents |
|---|---|
| `src/formalship/common/` | The world's rules, map files, pictures, recorded missions |
| `src/formalship/mdp/` | Planning with visible threats, the heuristics we compare against, the map generator |
| `src/formalship/belief_mdp/` | Planning around one hidden patrol |
| `src/formalship/pomcp/` | Planning with threats hidden anywhere |
| `src/formalship/evaluation/` | The experiments and figures behind the report |
| `maps/`, `tests/` | Maps and tests |
| `results/` | Saved numbers and figures. [Reproduce them](docs/usage.md#reproduce-the-results) |
| `docs/` | Report, slides, [usage](docs/usage.md) and [methods](docs/methods.md) |

The solvers are our own code and follow the course's lectures. [docs/methods.md](docs/methods.md) explains
how they work, and where and why we went beyond the lectures.

## Limitations

- The guarantee only covers the model: a known map, known patrol areas, and at most 3 fuel per move.
- `mdp` solves 16×16 maps with two small patrols in seconds (add `--factored`). Each extra patrol
  multiplies the number of states.
- `belief` handles exactly one small patrol.
- `pomcp` does badly against moving enemies. It also assumes that every radar report is real, so false
  alarms (`--radar-false-positive`) hurt it.

## Contributors

Alexander Calvo, Paul Grau Jr. and Ryan McCloskey.

## AI tools
AI tools were used in the implementation of this project. Per member, they are listed below.
- Paul: Claude - Design checking, implementation, figure generation
- Alex: ChatGPT - Implementation, report formatting
- Ryan: Claude - Implementation, figure generation

## License

[GPL-3.0-or-later](LICENSE)
