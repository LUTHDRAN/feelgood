"""Static terrain: far range, forest ridge, three grassy rises, a cottage and some pines."""
from types import SimpleNamespace

import numpy as np

from .calc import F, bayer, fbm, hash2, smooth, steps
from .inks import ID, K, T
from .water import River

TREE_X = 0.265      # where the big tree stands, as a share of the width


class Grid:
    """Canvas of palette indices in height-normalised units: y runs 0..1 down, x runs 0..aspect."""

    def __init__(self, w, h):
        self.w, self.h, self.A = w, h, w / h
        self.px, self.py = np.arange(w)[None, :], np.arange(h)[:, None]
        self.x = (np.arange(w, dtype=F) + F(0.5)) / F(h)
        self.X, self.Y = self.x[None, :], ((np.arange(h, dtype=F) + F(0.5)) / F(h))[:, None]
        self.B = bayer(h, w)
        self.idx = np.zeros((h, w), np.int32)
        self.solid = np.zeros((h, w), bool)
        self.cohort = np.zeros((h, w), np.int32)

    def put(self, mask, ink, tone, k=0, dither=0.6):
        v = (ID[ink] * K + k) * T + steps(tone, T, self.B * dither)
        self.idx[mask] = np.broadcast_to(v, mask.shape)[mask]
        self.solid |= mask

    def rect(self, x0, y0, x1, y1):
        """Pixel-snapped box that never collapses below one pixel."""
        c0, r0 = (max(0, int(round(float(v) * self.h))) for v in (x0, y0))
        c1, r1 = (int(round(float(v) * self.h)) for v in (x1, y1))
        m = np.zeros((self.h, self.w), bool)
        m[r0:max(r0 + 1, r1), c0:max(c0 + 1, c1)] = True
        return m


def _range(g):
    X, Y = g.X, g.Y
    # A peak roughly every 0.4 of the height, each a tent; the range is whichever tent is tallest.
    i = np.arange(-1, int(g.A / 0.4) + 2)[:, None]
    tents = (0.2 + 0.17 * hash2(i, 2, 9)
             + np.abs(g.x[None, :] - (i + 0.5 + 0.7 * (hash2(i, 1, 9) - 0.5)) * 0.4) * (0.5 + 0.35 * hash2(i, 3, 9)))
    crest = np.minimum(tents.min(0), 0.47) + 0.07 * (fbm(g.x * 6, 0.0, 5, 4) - 0.5)
    depth = Y - crest[None, :]
    slope = np.gradient(crest) * g.h
    # Each face keeps the lighting of the stretch of ridge above it, skewed so shadows run diagonally.
    cols = np.clip(g.px + (depth * g.h * 0.55).astype(int), 0, g.w - 1)
    tone = 0.14 + 0.62 * smooth(-0.25, 0.25, slope[cols]) + 0.26 * (fbm(X * 12, Y * 12, 2, 3) - 0.5) + 0.5 * depth
    # Snow order: caps hang deeper from higher crests, so only real peaks stay white in summer.
    cap = np.maximum(0.42 - crest, 0)[None, :] * 0.5 + 1e-3
    height = 0.2 * depth / cap + 0.12 * (fbm(X * 10, Y * 10, 4, 3) - 0.5)
    g.put(depth > 0, "mtn", tone, steps(np.clip(height, 0, 1), K))


def _forest(g):
    teeth = (1 - np.abs((g.px[0] % 4) / 2 - 1)) * (1.2 + 2.2 * hash2(g.px[0] // 4, 0, 3)) / g.h
    ridge = 0.555 - 0.09 * fbm(g.x * 1.1 + 2.0, 0.0, 8, 3) - teeth
    d = g.Y - ridge[None, :]
    tone = 0.66 - 2.4 * d + 0.5 * (fbm(g.X * 45, g.Y * 14, 6, 2) - 0.5)
    g.put(d > 0, "forest", tone, steps(fbm(g.X * 5, g.Y * 9, 7, 2), K))


def _rise(g, ink, top, seed, fall, shade=None):
    """A grassy slope below the line `top`, bright at its crest and patchy with light."""
    tufts = top - 1.7 * hash2(g.px[0], 0, seed) / g.h
    d = g.Y - tufts[None, :]
    tone = (0.84 - fall * d + 0.5 * (fbm(g.X * 4, g.Y * 9, seed, 3) - 0.5)
            + 0.14 * (hash2(g.px, g.py, seed) - 0.5))
    if shade:
        tone = tone - 0.3 * np.exp(-((g.X - shade[0]) / 0.30) ** 2 - ((g.Y - shade[1]) / 0.05) ** 2)
    k = steps(np.clip(fbm(g.X * 3.1, g.Y * 7, seed + 1, 3) * 2 - 0.5, 0, 1), K)
    m = d > 0
    g.put(m, ink, np.clip(tone, 0.06, 1), k)
    g.cohort[m] = k[m]


def _cottage(g, cx, by):
    r = g.rect
    g.put(r(cx + .016, by - .104, cx + .03, by - .06), "wall", 0.15, dither=0)
    g.put(r(cx - .046, by - .046, cx + .046, by), "wall", 0.85, dither=0)
    g.put(r(cx - .046, by - .046, cx - .014, by), "wall", 0.5, dither=0)
    f = (g.Y - (by - .088)) / .042
    g.put((f >= 0) & (f < 1) & (np.abs(g.X - cx) < .034 + .024 * f), "roof", 0.95 - 0.6 * f, dither=0.3)
    g.put(r(cx - .008, by - .028, cx + .006, by), "bark", 0.3, dither=0)
    g.put(r(cx + .016, by - .034, cx + .036, by - .014), "glass", 0.9, dither=0)
    return SimpleNamespace(chimney=(cx + .023, by - .108), window=(cx + .026, by - .024))


def _pine(g, cx, base, ht):
    d = (base - g.Y) / ht
    tier = (d * 3.2) % 1
    half = ht * 0.34 * (1 - d) * (1 - 0.35 * tier) + 0.5 / g.h
    off = (g.X - cx) / half
    tone = 0.62 + 0.3 * off - 0.3 * tier
    g.put(g.rect(cx - 0.4 / g.h, base - 0.14 * ht, cx + 0.6 / g.h, base), "bark", 0.3)
    g.put((d > 0.1) & (d < 1) & (np.abs(off) < 1), "pine", tone, steps(np.clip(0.9 - tone, 0, 1), K))


def build(g):
    """Paint the terrain back to front and return the lines and anchors other layers hang on."""
    A, x = g.A, g.x
    _range(g)
    _forest(g)
    far = 0.60 - 0.03 * np.sin(x * 2.3 + 0.4) - 0.03 * (fbm(x * 1.5, 0.0, 31, 2) - 0.5)
    mid = 0.69 + 0.035 * np.sin(x * 1.6 + 2.2) + 0.012 * np.sin(x * 4.7)
    near = 0.775 + 0.30 * smooth(0.28 * A, 0.78 * A, x) + 0.008 * np.sin(x * 9)

    def at(line, fx):
        return float(np.interp(fx * A, x, line))

    _rise(g, "hill", far, 41, 1.7)
    home = _cottage(g, 0.765 * A, at(far, 0.765) + 0.012)
    for fx, ht in ((0.545, .085), (0.61, .06), (0.90, .10), (0.975, .07)):
        _pine(g, fx * A, at(far, fx) + 0.01, ht)
    _rise(g, "meadow", mid, 43, 1.15)
    river = River(g, mid)
    _rise(g, "front", near, 47, 0.9, shade=(TREE_X * A - 0.10, at(near, TREE_X) + 0.05))
    return SimpleNamespace(far=far, mid=mid, near=near, at=at, home=home, river=river)
