"""Draw every figure from the saved results, without running any missions.

    uv run formalship figures                  # everything
    uv run formalship figures tank routes      # only these

Each figure is saved twice: results/figures/light/ for the report and README, results/figures/dark/
for slides. The animations are only made in the dark version.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from PIL import Image, ImageDraw, ImageFont

from ..common import recording, render
from ..common.sprites import sprites, tile_size
from ..pomcp.model import still_enemies
from .experiments import DATA, DEFAULT_MAP, ONE_PATROL_MAP, REPO, load_map

FIGURES = REPO / "results" / "figures"


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    muted: str
    grid: str
    completed: str    # also our planner
    stranded: str
    captured: str
    other: str        # any other way to fail; also the refuel heuristic


LIGHT = Theme("light", "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894", "#9a9a9a")
DARK = Theme("dark", "#212121", "#efefef", "#a8a8a8", "#3a3a3a", "#338ced", "#e76624", "#00a888", "#808080")


def _style(t: Theme) -> dict:
    return {
        "font.size": 8, "figure.dpi": 400, "savefig.facecolor": t.surface, "figure.facecolor": t.surface,
        "axes.facecolor": t.surface, "axes.edgecolor": t.grid, "axes.labelcolor": t.muted, "text.color": t.ink,
        "axes.titlesize": 8, "axes.titlecolor": t.ink, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": t.grid, "grid.linewidth": 0.5, "axes.axisbelow": True, "xtick.color": t.muted,
        "ytick.color": t.muted, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.linewidth": 0.5, "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
    }


def _share(summary: dict, outcome: str) -> float:
    """Percentage of missions that ended this way."""
    return 100 * summary["outcomes"].get(outcome, 0) / summary.get("missions", summary.get("episodes"))


def _save(fig, path: Path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ------------------------------------------------------------------ charts
def tank(data: Path, t: Theme, out: Path):
    """Missions completed against tank size: predicted, simulated, and the refuel heuristic."""
    rows = json.loads((data / "tank.json").read_text())
    x = [r["tank"] for r in rows]
    first_sure = next(r["tank"] for r in rows if r["guaranteed"])
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.axvspan(first_sure - 0.5, x[-1] + 0.5, color=t.completed, alpha=0.1, lw=0)
    ax.plot(x, [100 * r["predicted"] for r in rows], color=t.completed, label="Our planner, predicted")
    ax.plot(x, [_share(r["planner"], "success") for r in rows], "o", color=t.completed, mec=t.surface, mew=0.8,
            label="Our planner, simulated")
    ax.plot(x, [_share(r["heuristic"], "success") for r in rows], "-o", color=t.other, mec=t.surface, mew=0.8,
            label="Refuel heuristic, simulated")
    ax.text((first_sure + x[-1]) / 2, 107, "success guaranteed", ha="center", color=t.muted, fontsize=7)
    ax.text((x[0] + first_sure - 1) / 2, 107, "best effort (MaxSat)", ha="center", color=t.muted, fontsize=7)
    ax.set(xlabel="Fuel tank size", ylabel="Missions completed (%)", ylim=(-4, 116), xlim=(x[0] - 0.5, x[-1] + 0.5),
           xticks=x[::3], yticks=range(0, 101, 25))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7, columnspacing=1)
    _save(fig, out)


def _outcome_bars(ax, t: Theme, rows: list[tuple[str, dict]]):
    """One bar per row, split by how the missions ended."""
    kinds = (("Completed", t.completed, ("success",)), ("Stranded", t.stranded, ("stranded",)),
             ("Captured", t.captured, ("captured",)), ("Hit a mine or ran out of time", t.other, ("mine", "timeout")))
    used = []
    for i, (_, summary) in enumerate(rows):
        left = 0.0
        for label, colour, outcomes in kinds:
            v = sum(_share(summary, o) for o in outcomes)
            if not v:
                continue
            if (label, colour) not in used:
                used.append((label, colour))
            ax.barh(i, v, left=left, height=0.58, color=colour, edgecolor=t.surface, linewidth=1)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7,
                        color="#ffffff" if colour == t.completed else "#191919")
            left += v
    ax.set(yticks=range(len(rows)), yticklabels=[name for name, _ in rows], xlim=(0, 100), xticks=[])
    ax.invert_yaxis()
    ax.grid(False)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    order = [k[:2] for k in kinds if k[:2] in used]
    ax.legend([Patch(color=c) for _, c in order], [name for name, _ in order], ncol=len(order), fontsize=7,
              loc="lower center", bbox_to_anchor=(0.4, 1.0), handlelength=1, columnspacing=1)


def policies(data: Path, t: Theme, out: Path):
    """How missions end under each fully observable policy."""
    rows = json.loads((data / "policies.json").read_text())
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    names = {"Greedy + refuel": "Refuel heuristic", "Greedy nearest": "Nearest task first",
             "APre witness": "Guarantee only"}     # as in docs/usage.md
    _outcome_bars(ax, t, [(names.get(r["policy"], r["policy"]), r) for r in rows])
    _save(fig, out)


def _rows(path: Path) -> dict:
    return {r["label"]: r for r in json.loads(path.read_text())}


def one_patrol(data: Path, t: Theme, out: Path):
    """One hidden patrol: the belief MDP, POMCP, and what full visibility would give."""
    rows = _rows(data / "one_patrol.json")
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    _outcome_bars(ax, t, [("Belief MDP, no radar", rows["belief MDP, no radar"]),
                          ("Belief MDP, radar", rows["belief MDP, radar"]),
                          ("POMCP, no radar", rows["POMCP, no radar"]), ("POMCP, radar", rows["POMCP, radar"]),
                          ("MDP, patrol visible", rows["MDP, patrol visible"])])
    for y in (1.5, 3.5):
        ax.axhline(y, color=t.grid, lw=0.8)
    _save(fig, out)


def radar(data: Path, t: Theme, out: Path):
    """POMCP with mines and enemies hidden: still enemies on the fixed map and on random layouts, and
    two patrols."""
    still, moving = _rows(data / "radar.json"), _rows(data / "patrols.json")
    layouts = json.loads((data / "layouts.json").read_text())
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    _outcome_bars(ax, t, [
        ("Still enemies, no radar", still["no radar"]), ("Still enemies, radar", still["radar"]),
        ("Still enemies, told", still["told every threat"]), ("Random layouts, radar", layouts["radar"]),
        ("Two patrols, no radar", moving["no radar"]), ("Two patrols, radar", moving["radar"]),
        ("Two patrols, told", moving["told every threat"])])
    ax.axhline(3.5, color=t.grid, lw=0.8)
    _save(fig, out)


def _sensing(d: dict, t: Theme, out: Path):
    """Missions completed and scans made, as scans cost more fuel or detect less. The result without a
    radar is one line across both columns, because a ship that never scans is not affected by either."""
    none = _share(d["no_radar"], "success")
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.3), sharey="row")
    for col, (key, title, label) in enumerate((("scan_cost", "Costlier scans", "Fuel per scan"),
                                               ("detection_prob", "More reliable scans", "Chance of detection"))):
        percent = key == "detection_prob"
        x = [100 * r["value"] if percent else r["value"] for r in d[key]]
        ticks = x if not percent else [25, 50, 75, 100] if min(x) < 50 else [50, 75, 100]
        for ax, y in zip(axes[:, col], ([_share(r, "success") for r in d[key]], [r["mean_scans"] for r in d[key]])):
            ax.plot(x, y, "-o", color=t.completed, mec=t.surface, mew=0.8)
            ax.set_xlabel(label)
            ax.set_xticks(ticks, [f"{v}%" if percent else f"{v}" for v in ticks])
        axes[0, col].set_title(title, color=t.ink, fontsize=8)
    axes[0, 0].set(ylim=(-4, 108), yticks=range(0, 101, 25), ylabel="Completed (%)")
    most = max(r["mean_scans"] for key in ("scan_cost", "detection_prob") for r in d[key])
    axes[1, 0].set(ylim=(0, 1.1 * most or 1), ylabel="Scans per mission")
    fig.align_ylabels()
    fig.tight_layout(w_pad=1.2, h_pad=0.8, rect=(0, 0, 0.87, 1))
    left, right = axes[0, 0].get_position().x0, axes[0, 1].get_position().x1
    across = blended_transform_factory(fig.transFigure, axes[0, 0].transData)
    fig.add_artist(Line2D([left, right + 0.01], [none, none], transform=across, color=t.muted, lw=0.9))
    fig.text(right + 0.02, none, f"No radar:\n{none:.0f}%", transform=across, color=t.muted, fontsize=7, va="center")
    _save(fig, out)


def tradeoff(data: Path, t: Theme, out: Path):
    """The sensing tradeoff for the belief MDP, with one hidden patrol."""
    _sensing(json.loads((data / "tradeoff.json").read_text()), t, out)


def scanning(data: Path, t: Theme, out: Path):
    """The sensing tradeoff for POMCP, with still enemies and mines hidden."""
    _sensing(json.loads((data / "scanning.json").read_text()), t, out)


# ------------------------------------------------------------------ maps
SCALE = 3                                  # screen pixels per sprite pixel
THREAT = (200, 20, 60)
GHOST = 0.5                                # opacity of a threat the planner has not found


def _font(size):
    return ImageFont.load_default(size=size)


def _panels(images: list[Image.Image], captions: list[tuple[str, str]], t: Theme, out: Path):
    """Pictures side by side, each under a title and a line of explanation."""
    gap, head = 36, 104
    sheet = Image.new("RGB", (sum(i.width for i in images) + gap * (len(images) - 1), images[0].height + head), t.surface)
    draw, x = ImageDraw.Draw(sheet), 0
    for img, (title, note) in zip(images, captions):
        draw.text((x, 2), title, fill=t.ink, font=_font(42))
        draw.text((x, 56), note, fill=t.muted, font=_font(32))
        sheet.paste(img, (x, head))
        x += img.width + gap
    sheet.save(out)


def generated(data: Path, t: Theme, out: Path):
    """The generated 16x16 maps, with the share of missions our planner completes on each."""
    rows = {r["map"]: r for r in reversed(json.loads((data / "unsafe.json").read_text()))}     # the smaller tank
    images, captions = [], []
    for i, path in enumerate(sorted((REPO / "maps" / "generated").glob("*.txt"))):
        world, row = load_map(path), rows[f"Map {i + 1}"]
        img = render.base_map(world)
        render.draw_patrols(img, world)
        render.draw_features(img, world)
        render.draw_ships(img, None, tuple(world.enemy_starts))
        images.append(Image.fromarray(render.upscale(img, 2)))
        captions.append((row["map"], f"{_share(row['planner'], 'success'):.0f}% completed, tank {row['tank']}"))
    _panels(images, captions, t, out)


def routes(data: Path, t: Theme, out: Path):
    """Where missions sail and where they end. A wider line means more missions used it."""
    d, world, T = json.loads((data / "routes.json").read_text()), load_map(DEFAULT_MAP), tile_size()
    images, captions = [], []
    for key, title in (("planner", "Our planner"), ("heuristic", "Refuel heuristic")):
        img = render.base_map(world)
        render.draw_capture_zones(img, world, tuple(world.enemy_starts))
        render.draw_patrols(img, world)
        pic = Image.fromarray(img)
        draw = ImageDraw.Draw(pic)

        def centre(r, c):
            return c * T + T // 2, r * T + T // 2
        for colour, extra in (((20, 24, 46), 2), ((250, 250, 244), 0)):   # a dark edge, then the line
            for r1, c1, r2, c2, share in d[key]["legs"]:
                w = round(1 + 5 * share) + extra
                (y1, y2), (x1, x2) = sorted((r1, r2)), sorted((c1, c2))
                (xa, ya), (xb, yb) = centre(y1, x1), centre(y2, x2)
                draw.rectangle((xa - w // 2, ya - w // 2, xb - w // 2 + w - 1, yb - w // 2 + w - 1), fill=colour)
        img = np.array(pic)
        render.draw_features(img, world)
        render.draw_ships(img, None, tuple(world.enemy_starts))
        pic = Image.fromarray(render.upscale(img, SCALE))
        draw = ImageDraw.Draw(pic)
        for outcome, r, c, n in sorted(d[key]["ends"], key=lambda e: -e[3]):
            share = 100 * n / d[key]["missions"]
            rad = 10 + 11 * share ** 0.5
            x, y = (v * SCALE for v in centre(r, c))
            draw.ellipse((x - rad, y - rad, x + rad, y + rad), outline="#ffffff", width=3,
                         fill={"stranded": t.stranded, "captured": t.captured}.get(outcome, t.other))
            if share >= 2:
                draw.text((x, y), f"{share:.0f}%", fill="#191919", font=_font(26), anchor="mm")
        images.append(pic)
        captions.append((f"{title}: {_share(d[key], 'success'):.0f}% completed",
                         "Wider line: more missions sail there" if key == "planner"
                         else "Circles: where missions end"))
    _panels(images, captions, t, out)
    sheet = Image.open(out)      # a key for the circle colours, right of the last note
    draw, x = ImageDraw.Draw(sheet), images[0].width + 36 + 470
    for label, colour in (("stranded", t.stranded), ("captured", t.captured)):
        draw.ellipse((x, 64, x + 24, 88), fill=colour)
        draw.text((x + 34, 56), label, fill=t.muted, font=_font(32))
        x += 215
    sheet.save(out)


def belief_map(world, state, belief: dict, found: set, scan=None, path=None) -> np.ndarray:
    """The map as the radar planner pictures it. Redder cells are more likely to hold a mine or an
    enemy. The real threats are drawn faintly until the radar has found them."""
    pos, _, _, enemies = state
    T = tile_size()
    img = render.base_map(world)
    chance: dict = {}
    for r, c, p in belief["mines"] + belief["enemies"]:
        chance[r, c] = min(1.0, chance.get((r, c), 0) + p)
    for (r, c), p in chance.items():
        a = 0.8 * p ** 0.4
        cell = img[r * T:(r + 1) * T, c * T:(c + 1) * T]
        cell[:] = (cell * (1 - a) + np.array(THREAT) * a).astype(np.uint8)
    if path:
        render.draw_path(img, path)
    plain = img.copy()
    render.draw_features(img, world)
    for r, c in world.mines:             # drawn again below, faintly if not found
        img[r * T:(r + 1) * T, c * T:(c + 1) * T] = plain[r * T:(r + 1) * T, c * T:(c + 1) * T]
    for name, cells in (("mine", world.mines), ("enemy", enemies)):
        for r, c in cells:
            sprite = sprites()[name]
            a = sprite[..., 3:] / 255 * (1 if (r, c) in found else GHOST)
            cell = img[r * T:(r + 1) * T, c * T:(c + 1) * T]
            cell[:] = (cell * (1 - a) + sprite[..., :3] * a).astype(np.uint8)
    if scan:
        rs, cs = zip(*scan["cells"])
        pic = Image.fromarray(img)
        ImageDraw.Draw(pic).rectangle((min(cs) * T, min(rs) * T, (max(cs) + 1) * T - 1, (max(rs) + 1) * T - 1),
                                      outline=(255, 255, 255), width=2)
        img = np.array(pic)
    render.draw_ships(img, pos, (), render.heading_of(path) if path else (0, 1))
    return img


def _radar_mission(path: Path):
    """The recorded radar mission: its world, the replay, how many still threats there are, and
    (state, belief, seen, still threats found, scan) for every step. A still threat stays seen once
    found. A patrol is seen only in the step that detects it, because it moves on."""
    payload = recording.load_recording(path)
    run, states, world = payload["run"], recording.replay_states(payload), recording.make_world(payload)
    still = set(world.mines) | set(still_enemies(world))
    start = run["initial_belief"]
    found = still & {(r, c) for r, c, p in start["mines"] + start["enemies"] if p == 1}     # known from the start
    moments = [(states[0], start, found, len(found), None)]
    for state, step in zip(states[1:], run["transitions"]):
        scan = step["scan"]
        hits = {tuple(c) for c in scan["mine_hits"] + scan["enemy_hits"]} if scan else set()
        found = found | (hits & still)
        moments.append((state, step["belief"], found | hits, len(found), scan))
    return world, payload, len(still), moments


def _belief_panels(path: Path, t: Theme, out: Path):
    """The belief at three moments of one mission: the start, the first scan that detects an enemy,
    and the last."""
    world, _, _, moments = _radar_mission(path)
    detections = [i for i, m in enumerate(moments) if m[4] and m[4]["enemy_hits"]]
    middle, last = (detections[0], detections[-1]) if detections else (len(moments) // 2, len(moments) - 1)
    notes = ("Redder: a mine or enemy is more likely", "Faint: not detected. Box: area scanned",
             "Solid: detected by the radar")
    images, captions = [], []
    for title, i, note in zip(("Start", f"Step {middle}", f"Step {last}"), (0, middle, last), notes):
        state, b, seen, _, scan = moments[i]
        images.append(Image.fromarray(render.upscale(belief_map(world, state, b, seen, scan), SCALE)))
        captions.append((title, note))
    _panels(images, captions, t, out)


def belief(data: Path, t: Theme, out: Path):
    """POMCP's belief, with still enemies and mines hidden."""
    _belief_panels(data / "mission_radar.json", t, out)


def belief_patrol(data: Path, t: Theme, out: Path):
    """The belief MDP's belief, with one patrol hidden."""
    _belief_panels(data / "mission_belief.json", t, out)


def scan_map(data: Path, t: Theme, out: Path):
    """Where the belief MDP's policy chose to scan."""
    row, world, T = _rows(data / "one_patrol.json")["belief MDP, radar"], load_map(ONE_PATROL_MAP), tile_size()
    img = render.base_map(world)
    render.draw_patrols(img, world)
    render.draw_features(img, world)
    render.draw_ships(img, None, tuple(world.enemy_starts))
    pic = Image.fromarray(render.upscale(img, SCALE))
    draw = ImageDraw.Draw(pic)
    total = sum(n for *_, n in row["scanned_from"])
    for r, c, n in sorted(row["scanned_from"], key=lambda e: -e[2]):
        share = 100 * n / total
        x, y, rad = (c + 0.5) * T * SCALE, (r + 0.5) * T * SCALE, 10 + 5 * share ** 0.5
        draw.ellipse((x - rad, y - rad, x + rad, y + rad), fill=t.completed, outline="#ffffff", width=3)
        if share >= 3:
            draw.text((x, y), f"{share:.0f}%", fill="#ffffff", font=_font(24), anchor="mm")
    _panels([pic], [("Where the ship scans", "Share of all scans. Dashed: patrol area")], t, out)


# ------------------------------------------------------------------ animations
def _animate(frames, lines, t: Theme, out: Path, ms: int):
    """A GIF of `frames` with the matching lines of text beside each one."""
    sheets = []
    for img, text in zip(frames, lines):
        pic = Image.fromarray(render.upscale(img, 2))
        sheet = Image.new("RGB", (pic.width + 250, pic.height), t.surface)
        sheet.paste(pic, (0, 0))
        draw, y = ImageDraw.Draw(sheet), 8
        for i, line in enumerate(text):
            draw.text((pic.width + 18, y), line, fill=t.ink if i < 1 else t.muted, font=_font(24 if i < 1 else 19))
            y += 40 if i < 1 else 29
        sheets.append(sheet.quantize(128, dither=Image.Dither.NONE))
    sheets[0].save(out, save_all=True, append_images=sheets[1:], duration=[ms] * (len(sheets) - 1) + [3000], loop=0)


CARGO = ("waiting", "on board", "delivered")


def _status(world, i, state, outcome) -> list[str]:
    _, fuel, cargo, _ = state
    end = {"success": "Mission complete", None: f"Step {i}"}.get(outcome, f"Mission over: {outcome}")
    return [end, f"Fuel: {fuel} of {world.cfg.max_fuel}"] + [f"Cargo {'AB'[k] if k < 2 else k + 1}: {CARGO[c]}"
                                                            for k, c in enumerate(cargo)]


def mission_mdp(data: Path, t: Theme, out: Path):
    """One fully observable mission."""
    payload = recording.load_recording(data / "mission_mdp.json")
    world, states = recording.make_world(payload), recording.replay_states(payload)
    frames, lines = [], []
    for i, s in enumerate(states):
        path = [q[0] for q in states[:i + 1]]
        frames.append(render.mission_frame(world, s[0], s[3], path))
        lines.append(_status(world, i, s, payload["run"]["outcome"] if i == len(states) - 1 else None))
    _animate(frames, lines, t, out, ms=220)


def mission_radar(data: Path, t: Theme, out: Path):
    """One POMCP mission, with the belief updating."""
    _animate_belief(data / "mission_radar.json", t, out)


def mission_belief(data: Path, t: Theme, out: Path):
    """One belief MDP mission, with the belief updating."""
    _animate_belief(data / "mission_belief.json", t, out)


def _animate_belief(path: Path, t: Theme, out: Path):
    world, payload, total, moments = _radar_mission(path)
    frames, lines = [], []
    for i, (state, b, seen, found, scan) in enumerate(moments):
        frames.append(belief_map(world, state, b, seen, scan, [m[0][0] for m in moments[:i + 1]]))
        hidden = [] if moments[0][3] == total else [f"Still threats found: {found} of {total}"]
        lines.append(_status(world, i, state, payload["run"]["outcome"] if i == len(moments) - 1 else None)
                     + hidden + ["Scanning" if scan else ""])
    _animate(frames, lines, t, out, ms=160)


CHARTS = {f.__name__: f for f in (tank, policies, routes, generated, one_patrol, tradeoff, scan_map, belief_patrol,
                                radar, scanning, belief)}
ANIMATIONS = {f.__name__: f for f in (mission_mdp, mission_belief, mission_radar)}


def main(argv=None, prog=None) -> None:
    names = (*CHARTS, *ANIMATIONS)
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="NAME", help=f"any of: {', '.join(names)} (default: all)")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=FIGURES)
    args = ap.parse_args(argv)
    if unknown := set(args.names) - set(names):
        ap.error(f"unknown figure: {', '.join(sorted(unknown))}")
    for theme in (LIGHT, DARK):
        (args.out / theme.name).mkdir(parents=True, exist_ok=True)
    for name in args.names or names:
        for theme in (LIGHT, DARK) if name in CHARTS else (DARK,):
            path = args.out / theme.name / f"{name}{'.png' if name in CHARTS else '.gif'}"
            with plt.rc_context(_style(theme)):
                (CHARTS | ANIMATIONS)[name](args.data, theme, path)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
