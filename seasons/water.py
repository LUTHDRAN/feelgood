"""The river: a ribbon that widens toward the viewer, shimmers, and freezes from its banks in."""
import numpy as np

from .calc import fbm, hash2, smooth, steps, vnoise
from .inks import ID, K, T, at


class River:
    def __init__(self, g, bank):
        """Carve the bed below the meadow's crest line `bank`; nearer layers may still cover it."""
        x0 = 0.56 * g.A
        y0 = float(np.interp(x0, g.x, bank)) + 0.004
        s = np.clip((g.Y - y0) / (1 - y0), 0, 1)
        mid = x0 + 0.19 * g.A * s ** 1.4 + 0.075 * np.sin(s * 6.0 + 0.5) * (0.25 + s)
        self._across = (g.X - mid) / (0.004 + 0.105 * s ** 1.5 + 0.5 / g.h)
        self._along = s + 0 * g.X
        g.put((np.abs(self._across) < 1) & (g.Y > y0), "water", 0.5)

    def settle(self, g):
        """Keep the pixels still showing water once the whole static scene is painted."""
        self.pos = pos = np.flatnonzero(g.idx // (K * T) == ID["water"])
        self.ys, self.xs = np.divmod(pos, g.w)
        s, c = self._along.flat[pos], np.abs(self._across.flat[pos])
        bank = 0.3 * smooth(0.55, 1.0, c)
        self.depth = 0.4 + 0.3 * (1 - s) - bank
        self.dither = g.B.flat[pos] * 0.7
        grain = fbm(self.xs * 0.09, self.ys * 0.22, 71, 3)
        self.freeze = np.clip(1 - c + 0.5 * (grain - 0.5), 0, 0.999)
        frost = np.clip((c * 0.8 + grain - 0.4) * K, 0, K - 1).astype(int)
        self.ice = (ID["ice"] * K + (K - 1 - frost)) * T + steps(0.2 + 1.0 * grain - bank, T, self.dither)

    def paint(self, idx, t, alm):
        flow = vnoise(self.xs * 0.21, self.ys * 0.9 - t * 3.2, 5)
        level = steps(self.depth + 0.6 * (flow - 0.5), T, self.dither)
        glint = (hash2(self.xs, self.ys, int(t * 7)) > 0.985) & (flow > 0.45)
        level[glint] = T - 1
        out = at("water") + level
        frozen = self.freeze < alm.ice
        out[frozen] = self.ice[frozen]
        idx.flat[self.pos] = out
