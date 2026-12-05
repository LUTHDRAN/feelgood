"""The sky: a dithered gradient lit by a wandering sun, drifting clouds, stars and a moon."""
import numpy as np

from .calc import F, glow, steps
from .inks import T, at

_CLOUD = at("cloud")


def _cumulus(g, rows, span, rng):
    """Scrolling cloud sheet: puffs of overlapping discs cut off flat at each cloud's base.

    Returns (body, lift, rank): how deep inside a cloud each pixel is, how high up its puff,
    and its cloud's rank, so thinner cover can drop the high-ranked clouds first.
    """
    h, Y = g.h, g.Y[:rows]
    body, lift, rank = np.full((rows, span), -1, F), np.zeros((rows, span), F), np.ones((rows, span), F)
    count = max(6, round(span / h * 4))
    for c in range(count):
        cx, base, wide = (c + rng.uniform(0.1, 0.9)) * span / count / h, rng.uniform(0.09, 0.35), rng.uniform(0.15, 0.33)
        order = (c * 7 % count + 0.5) / count
        for _ in range(int(wide * 34)):
            off = rng.uniform(-1, 1)
            r = wide * rng.uniform(0.24, 0.44) * (1 - 0.55 * off * off)
            px, py = cx + off * wide * 0.8, base - r * 0.35
            cols = np.arange(int((px - r) * h) - 1, int((px + r) * h) + 2)
            e = np.where(Y > base, -1, 1 - np.hypot(((cols + 0.5) / h - px)[None, :], Y - py) / r)
            cols %= span
            win = e > body[:, cols]
            body[:, cols] = np.where(win, e, body[:, cols])
            lift[:, cols] = np.where(win, (py - Y) / r, lift[:, cols])
            rank[:, cols] = np.where(win, order, rank[:, cols])
    return body, lift, rank


class Sky:
    def __init__(self, g, rng):
        gaps = np.flatnonzero(~g.solid.all(1))
        self.rows = n = int(gaps.max()) + 1 if gaps.size else 1
        self.Y, self.dither, self.open = g.Y[:n], g.B[:n], ~g.solid[:n]
        self.height = 0.74 * np.clip(self.Y / 0.56, 0, 1) ** 1.2
        self.span = 3 * g.w
        self.body, self.lift, self.rank = _cumulus(g, n, self.span, rng)
        self.cols = np.arange(g.w)

        count = g.w * n // 90
        self.stars = rng.integers(0, max(1, int(n * 0.8)), count), rng.integers(0, g.w, count)
        self.twinkle = rng.uniform(0, 6.28, count), rng.uniform(1.5, 4, count), rng.uniform(.35, 1, count)
        mx, my, mr = 0.615 * g.A, 0.15, 0.036
        disc = (g.X - mx) ** 2 + (g.Y - my) ** 2 < mr ** 2
        bite = (g.X - mx + 0.45 * mr) ** 2 + (g.Y - my + 0.25 * mr) ** 2 < (0.85 * mr) ** 2
        self.moon = np.nonzero(disc & ~bite)

    def paint(self, g, idx, t, alm):
        sx, sy = alm.sun[0] * g.A, alm.sun[1]
        d2 = (g.X - sx) ** 2 + (self.Y - sy) ** 2
        # Capped below the top tone so the sun's own disc stays the brightest thing in the sky.
        halo = np.minimum(self.height + 0.22 * np.exp(-d2 / 0.07) + 0.3 * np.exp(-d2 / 0.006), 0.86)
        sky = steps(halo, T, self.dither)
        sky[d2 < 0.0016] = T - 1
        cols = (self.cols + int(t * g.h * 0.012)) % self.span
        thin = np.maximum(0, 4 * (self.rank[:, cols] - alm.cloud))
        cloud = _CLOUD + steps(0.42 + 0.5 * self.lift[:, cols], T, self.dither * 0.5)
        np.copyto(idx[:self.rows], np.where(self.body[:, cols] > 0.06 + thin, cloud, sky), where=self.open)

    def lights(self, g, rgb, idx, lut, t, alm):
        """Stars, moon and the sun's bloom, laid over the coloured frame."""
        if alm.night > 0.01:
            phase, rate, mag = self.twinkle
            ys, xs = self.stars
            self._glint(rgb, idx, ys, xs, alm.night * mag * (0.6 + 0.4 * np.sin(phase + t * rate)), (255, 244, 214))
            self._glint(rgb, idx, *self.moon, alm.night, (250, 240, 205))
        if alm.night < 0.99:
            # Bloom spills onto clouds and land only; the bare sky already carries its own halo.
            glow(rgb, alm.sun[0] * g.w, alm.sun[1] * g.h, 0.36 * g.h, lut[T - 1], 0.22 * (1 - alm.night), idx >= T)

    @staticmethod
    def _glint(rgb, idx, ys, xs, strength, col):
        a = np.broadcast_to(strength, ys.shape) * (idx[ys, xs] < T)     # only where bare sky shows
        under = rgb[ys, xs]
        rgb[ys, xs] = under + (np.array(col) - under) * a[:, None]
