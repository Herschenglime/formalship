"""Play back a recorded mission in a window, or save it as an animated GIF.

    uv run formalship watch out/mission.json
    uv run formalship watch out/mission.json --gif out/mission.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import recording, render

BACKGROUND, TEXT, MUTED = (22, 27, 36), (235, 239, 245), (170, 182, 200)
ACCENT, DIVIDER, GOOD, BAD = (90, 160, 235), (65, 75, 92), (130, 235, 160), (255, 145, 125)
STEP_MS = 650            # time per step at speed 1
MARGIN, GAP, CONTROLS_H = 18, 26, 86
HELP = "Space: play/pause   |   Left/Right: step   |   Home/End: jump   |   +/-: speed   |   Esc: quit"


# ------------------------------------------------------------------ content (no window needed)
def frames(payload) -> list:
    """One picture per recorded state, with the path so far and, for a scan, what it found."""
    world, states = recording.make_world(payload), recording.replay_states(payload)
    scans = [None] + [t.get("scan") for t in payload["run"]["transitions"]]
    path, out = [], []
    for (pos, _, _, enemies), scan in zip(states, scans):
        path.append(pos)
        img = render.mission_frame(world, ship=pos, enemies=enemies, path=path)
        out.append(render.draw_scan(img, scan, world.mines, enemies) if scan else img)
    return out


def info(payload, states, i) -> list[str]:
    """The text beside the picture for frame `i`."""
    run, (pos, fuel, cargo, _) = payload["run"], states[i]
    lines = [f"Planner: {payload['planner']}", f"Step: {i} / {run['steps']}", f"Position: {pos}",
             f"Fuel: {fuel} / {payload['world']['max_fuel']}",
             "Cargo: " + ", ".join(("waiting", "on board", "delivered")[c] for c in cargo)]
    if i:
        t = run["transitions"][i - 1]
        lines += [f"Action: {t['action']}", f"Fuel spent: {t['fuel_spent']}"]
        if t.get("scan"):
            lines += [f"Radar found: {len(t['scan']['mine_hits'])} mines, {len(t['scan']['enemy_hits'])} enemies"]
    if payload["radar"]:
        lines += ["", "The map shows the real threats.", "The planner cannot see them.",
                  "Bright box: found by the scan", "Dim box: missed by the scan"]
    return lines


def status(payload, states, i, playing) -> tuple[str, tuple]:
    if i == len(states) - 1:
        outcome = payload["run"]["outcome"]
        return f"Mission: {outcome}", GOOD if outcome == "success" else BAD
    return ("Playing", ACCENT) if playing else ("Paused", TEXT)


# ------------------------------------------------------------------ window
class Player:
    def __init__(self, payload, title: str):
        import pygame
        self.pg, self.payload = pygame, payload
        self.states = recording.replay_states(payload)
        self.images = [pygame.image.frombuffer(f.tobytes(), (f.shape[1], f.shape[0]), "RGB") for f in frames(payload)]
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((1100, 700), pygame.RESIZABLE)
        self.i, self.speed, self.playing, self.elapsed = 0, 1, False, 0

    def jump(self, i):
        self.i, self.playing = min(max(i, 0), len(self.states) - 1), False

    def key(self, key) -> bool:
        """Handle a key press. Returns False to quit."""
        pg = self.pg
        if key == pg.K_ESCAPE:
            return False
        if key == pg.K_SPACE:
            self.playing, self.elapsed = not self.playing, 0
        elif key in (pg.K_RIGHT, pg.K_LEFT):
            self.jump(self.i + (1 if key == pg.K_RIGHT else -1))
        elif key in (pg.K_HOME, pg.K_END):
            self.jump(0 if key == pg.K_HOME else len(self.states) - 1)
        elif key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
            self.speed = min(self.speed * 2, 16)
        elif key in (pg.K_MINUS, pg.K_KP_MINUS):
            self.speed = max(self.speed // 2, 1)
        return True

    def advance(self, ms):
        """Move on by `ms` of playing time."""
        if not self.playing:
            return
        self.elapsed += ms
        while self.elapsed >= STEP_MS / self.speed and self.i < len(self.states) - 1:
            self.elapsed -= STEP_MS / self.speed
            self.i += 1
        self.playing = self.i < len(self.states) - 1

    def write(self, text, x, y, size, colour=TEXT):
        self.screen.blit(self.pg.font.Font(None, size).render(text, True, colour), (x, y))

    def draw(self):
        pg, image = self.pg, self.images[self.i]
        w, h = self.screen.get_size()
        panel = max(245, min(370, int(w * 0.27)))
        bottom = h - CONTROLS_H
        scale = min(max(100, w - 2 * MARGIN - panel - GAP) / image.get_width(),
                    max(100, bottom - 2 * MARGIN) / image.get_height())
        map_w, map_h = int(image.get_width() * scale), int(image.get_height() * scale)
        x, y = max(MARGIN, (w - map_w - GAP - panel) // 2), max(MARGIN, (bottom - map_h) // 2)
        self.screen.fill(BACKGROUND)
        self.screen.blit(pg.transform.scale(image, (map_w, map_h)), (x, y))

        size = max(17, min(23, h // 30))
        x += map_w + GAP
        for line in info(self.payload, self.states, self.i):
            self.write(line, x, y, size)
            y += size + 6
        label, colour = status(self.payload, self.states, self.i, self.playing)
        self.write(label, x, y + 10, size + 10, colour)

        pg.draw.line(self.screen, DIVIDER, (MARGIN, bottom), (w - MARGIN, bottom))
        bar = w - 2 * MARGIN
        pg.draw.rect(self.screen, DIVIDER, (MARGIN, bottom + 14, bar, 6), border_radius=3)
        done = self.i / max(len(self.states) - 1, 1)
        pg.draw.rect(self.screen, ACCENT, (MARGIN, bottom + 14, int(bar * done), 6), border_radius=3)
        self.write(f"Speed: {self.speed}x", w - MARGIN - 90, bottom + 27, 21, MUTED)
        self.write(HELP, MARGIN, bottom + 53, 21 if w >= 900 else 16)
        pg.display.flip()

    def run(self):
        pg, clock, alive = self.pg, self.pg.time.Clock(), True
        while alive:
            self.advance(clock.tick(60))
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and not self.key(event.key)):
                    alive = False
            self.draw()
        pg.quit()


def main(argv=None, prog=None):
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", type=Path, help="a file saved with `formalship mdp --record` or `formalship pomcp --record`")
    ap.add_argument("--gif", type=Path, default=None, help="save an animated GIF instead of opening a window")
    ap.add_argument("--ms", type=int, default=200, help="milliseconds per step in the GIF")
    args = ap.parse_args(argv)
    try:
        payload = recording.load_recording(args.replay)
    except ValueError as e:
        ap.error(str(e))
    if args.gif:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        render.save_gif(frames(payload), args.gif, scale=2, ms=args.ms)
        print(f"wrote {args.gif}")
    else:
        Player(payload, f"Mission replay: {args.replay.name}").run()


if __name__ == "__main__":
    main()
