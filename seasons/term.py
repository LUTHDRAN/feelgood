"""Terminal output: two pixels per character cell, redrawing only the cells that changed."""
import os
import select
import shutil
import sys
import time

import numpy as np

_DIGITS = np.array([list(b"%03d" % i) for i in range(256)], np.uint8)
# One fixed-width record per cell (upper pixel as foreground of a half block, lower as background),
# so a whole frame can be filled in with array writes instead of string formatting.
_CELL = {
    24: (b"\x1b[38;2;000;000;000;48;2;000;000;000m\xe2\x96\x80", (7, 11, 15, 24, 28, 32)),
    8: (b"\x1b[38;5;000;48;5;000m\xe2\x96\x80", (7, 16)),
}
_CUBE = np.array([0 if v < 48 else 1 if v < 115 else (v - 35) // 40 for v in range(256)], np.int16)
_SYNC, _DONE = b"\x1b[?2026h", b"\x1b[0m\x1b[?2026l"


def colour_depth(choice="auto"):
    if choice != "auto":
        return 24 if choice == "24" else 8
    return 24 if os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit") else 8


def _xterm256(px, row):
    """Nearest 6x6x6 cube index, with a checkerboard nudge to soften the banding."""
    nudge = ((np.arange(px.shape[1])[None, :] + row) % 2 * 18 - 9)[..., None]
    c = _CUBE[np.clip(px.astype(np.int16) + nudge, 0, 255)]
    return 16 + 36 * c[..., 0] + 6 * c[..., 1] + c[..., 2]


class Screen:
    def __init__(self, depth=24):
        self.out, self.depth = sys.stdout.buffer, depth
        self.keyboard = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.saved = self.prev = None

    def __enter__(self):
        if self.keyboard is not None:
            import termios
            import tty
            self.saved = termios.tcgetattr(self.keyboard)
            tty.setcbreak(self.keyboard)
        self.out.write(b"\x1b[?1049h\x1b[?25l\x1b[2J")
        self.out.flush()
        return self

    def __exit__(self, *exc):
        self.out.write(b"\x1b[0m\x1b[?25h\x1b[?1049l")
        self.out.flush()
        if self.saved is not None:
            import termios
            termios.tcsetattr(self.keyboard, termios.TCSADRAIN, self.saved)

    @staticmethod
    def size():
        return shutil.get_terminal_size((100, 32))

    def keys(self, wait):
        """Block up to `wait` seconds; return whatever was typed (this doubles as the frame timer)."""
        if self.keyboard is None:
            time.sleep(max(0.0, wait))
            return b""
        ready, _, _ = select.select([self.keyboard], [], [], max(0.0, wait))
        return os.read(self.keyboard, 64) if ready else b""

    def reset(self):
        self.prev = None

    def draw(self, rgb, row=1, col=1):
        """Paint an (even height, width, 3) image with its top-left cell at (row, col); returns bytes sent."""
        top, bot = rgb[0::2], rgb[1::2]
        rows, w = top.shape[:2]
        if self.depth == 24:
            vals = [top[..., 0], top[..., 1], top[..., 2], bot[..., 0], bot[..., 1], bot[..., 2]]
        else:
            lines = np.arange(rows)[:, None]
            vals = [_xterm256(top, lines), _xterm256(bot, lines)]
        blank, slots = _CELL[self.depth]
        n = len(blank)
        cells = np.empty((rows, w + 1, n), np.uint8)
        cells[:] = np.frombuffer(blank, np.uint8)
        for v, at in zip(vals, slots):
            cells[:, :w, at:at + 3] = _DIGITS[v]

        now = np.stack(vals, -1)
        parts = [_SYNC]
        changed = np.zeros((rows, w + 1), np.int8)      # spare column keeps runs from spanning rows
        if self.prev is None or self.prev.shape != now.shape:
            parts.append(b"\x1b[0m\x1b[2J")
            changed[:, :w] = 1
        else:
            changed[:, :w] = (now != self.prev).any(-1)
        self.prev = now
        edges = np.diff(changed.ravel(), prepend=0)
        raw = memoryview(cells.tobytes())
        for a, b in zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()):
            y, x = divmod(a, w + 1)
            parts.append(b"\x1b[%d;%dH" % (y + row, x + col))
            parts.append(raw[a * n:b * n])
        parts.append(_DONE)
        data = b"".join(parts)
        self.out.write(data)
        self.out.flush()
        return len(data)

    def status(self, text, row):
        self.out.write(b"\x1b[%d;1H\x1b[0m\x1b[2K" % row + text.encode())
        self.out.flush()
