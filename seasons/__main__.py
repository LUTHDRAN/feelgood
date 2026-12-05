"""A pixel-art valley that drifts through the four seasons.  Run: python -m seasons"""
import argparse
import sys
import time

from .inks import SEASONS
from .scene import World
from .term import Screen, colour_depth
from .year import almanac

_MAX_COLS, _MAX_ROWS = 260, 78      # past this a full repaint outruns most terminals; centre instead
_BAR = 24
_TINT = {"summer": "126;200;80", "autumn": "240;150;50", "winter": "150;180;240", "spring": "245;160;200"}
_RIGHT, _LEFT = b"\x1b[C", b"\x1b[D"


def _args(argv):
    ap = argparse.ArgumentParser(prog="seasons", description=__doc__.split("  ")[0])
    ap.add_argument("--year", type=float, default=60, metavar="SEC", help="seconds for a full year (default 60)")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--start", choices=SEASONS, default="summer")
    ap.add_argument("--colors", choices=("auto", "24", "256"), default="auto", help="colour depth (default: detect)")
    ap.add_argument("--size", metavar="COLSxROWS", help="draw at this size instead of filling the terminal")
    ap.add_argument("--seed", type=int, default=7, help="a different seed grows a different tree")
    ap.add_argument("--no-hud", action="store_true", help="hide the status line")
    ap.add_argument("--frames", type=int, default=0, metavar="N", help="stop after N frames and report timing")
    args = ap.parse_args(argv)
    if args.size:
        try:
            args.size = tuple(int(v) for v in args.size.lower().split("x"))
            assert len(args.size) == 2 and min(args.size) > 0
        except (ValueError, AssertionError):
            ap.error("--size wants COLSxROWS, e.g. 120x40")
    return args


def _layout(size, hud):
    """Picture size in cells and where its top-left corner goes, leaving a line for the status bar."""
    cols, lines = size
    room = lines - (1 if hud else 0)
    w, rows = max(24, min(cols, _MAX_COLS)), max(8, min(room, _MAX_ROWS))
    return w, rows, max(1, (room - rows) // 2 + 1), max(1, (cols - w) // 2 + 1), lines, cols


def _status(alm, world, fps, speed, paused, width):
    done = int(alm.p / 4 * _BAR)
    leaves, flakes = world.counts
    parts = ((f"1;38;2;{_TINT[alm.season]}", f" {alm.season:<7}"), (f"38;2;{_TINT[alm.season]}", "━" * done),
             ("2", "─" * (_BAR - done)), ("0", f"  leaves {leaves:<3} flakes {flakes:<3} {fps:4.1f} fps   "),
             ("2", f"{'paused · ' if paused else ''}space pause · 1-4 season · ←/→ speed {speed:g}x · h hud · q quit"))
    out, room = [], width
    for sgr, text in parts:
        text = text[:max(0, room)]
        room -= len(text)
        out.append(f"\x1b[0;{sgr}m{text}")
    return "".join(out) + "\x1b[0m"


def main(argv=None):
    args = _args(argv)
    year, fps_cap = max(4.0, args.year), max(1.0, args.fps)
    # Summer opens a little way in: the canopy is fully green and the first turning leaves lie ahead.
    phase = SEASONS.index(args.start) + (0.3 if args.start == "summer" else 0.5)
    speed, paused, hud = 1.0, False, not args.no_hud
    world = shape = None
    clock, frames, sent, fps, label = 0.0, 0, 0, 0.0, None
    began = last = due = tick = time.monotonic()
    ticked = 0
    try:
        with Screen(colour_depth(args.colors)) as screen:
            while not args.frames or frames < args.frames:
                typed = screen.keys(due - time.monotonic())
                if typed in (b"q", b"Q", b"\x1b"):
                    break
                if typed == b" ":
                    paused = not paused
                elif typed in (b"h", b"H"):
                    hud = not hud
                elif typed in (_RIGHT, _LEFT, b"+", b"=", b"-"):
                    speed = min(16.0, speed * 2) if typed in (_RIGHT, b"+", b"=") else max(0.25, speed / 2)
                elif typed in (b"1", b"2", b"3", b"4") and world:
                    phase = int(typed) - 1 + 0.5
                    world.drift.live[:] = False

                now = time.monotonic()
                dt, last = min(now - last, 0.1), now
                layout = _layout(args.size or screen.size(), hud)
                fresh = layout != shape
                if fresh:
                    shape = layout
                    world = World(layout[0], 2 * layout[1], args.seed)
                    screen.reset()
                    label = None
                _, _, top, left, lines, cols = shape
                if not paused:
                    clock += dt
                    phase = (phase + dt * speed * 4 / year) % 4
                alm = almanac(phase)
                if fresh or not paused or typed:
                    sent += screen.draw(world.frame(clock, 0.0 if paused else dt, alm), top, left)
                frames += 1
                if now - tick >= 0.5:
                    fps, tick, ticked = (frames - ticked) / (now - tick), now, frames
                if hud:
                    text = _status(alm, world, fps, speed, paused, cols)
                    if text != label:
                        screen.status(text, lines)
                        label = text
                due = max(due + 1 / fps_cap, now)
    except KeyboardInterrupt:
        pass
    if args.frames:
        took = time.monotonic() - began
        print(f"{frames} frames in {took:.2f}s = {frames / took:.1f} fps, {sent / frames / 1024:.0f} KB/frame",
              file=sys.stderr)


if __name__ == "__main__":
    main()
