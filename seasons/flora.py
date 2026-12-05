"""Trees: a recursive skeleton, its bark, the canopy that hangs on it, and dots in the grass."""
import numpy as np

from .calc import F, fbm, hash2, seg, steps, vnoise
from .inks import ID, K, T
from .land import TREE_X

_LEAVES = np.array([ID["leaf_a"], ID["leaf_b"], ID["leaf_c"]])


def _grow(rng, out, x, y, a, ln, r, d):
    x1, y1 = x + np.sin(a) * ln, y - np.cos(a) * ln
    out.append((x, y, x1, y1, r, d))
    for side in (-1, 1) if d else ():
        b = float(np.clip(a + side * rng.uniform(0.22, 0.6), -1.7, 1.7))
        _grow(rng, out, x1, y1, b, ln * rng.uniform(0.68, 0.86), r * 0.68, d - 1)


def _box(g, xa, ya, xb, yb, pad):
    def span(a, b):
        return slice(max(0, int((min(a, b) - pad) * g.h)), max(0, int((max(a, b) + pad) * g.h) + 2))

    return span(ya, yb), span(xa, xb)


def plant(g, rng, x, y, size, depth):
    """Paint one tree's bark; return its canopy as (pixel, tone, ink base, fall order)."""
    limbs = []
    _grow(rng, limbs, x, y, rng.uniform(-0.1, 0.1), 0.2 * size, 0.03 * size, depth)
    shape = (g.h, g.w)
    bark, body = np.full(shape, -1, F), np.full(shape, -1, F)
    lit, clump = np.zeros(shape, F), np.zeros(shape, np.int32)
    thin = 0.55 / g.h
    for i, (x0, y0, x1, y1, r, d) in enumerate(limbs):
        ys, xs = _box(g, x0, y0, x1, y1, max(r, thin) * 2)
        X, Y = g.X[:, xs], g.Y[ys]
        dist, u = seg(X, Y, x0, y0, x1, y1)
        rr = np.maximum(r * (1 - 0.28 * u), thin)
        if d == depth:
            rr = rr * (1 + 0.8 * (1 - u) ** 4)
        m = dist < rr
        side = ((X - x0 - u * (x1 - x0)) - (Y - y0 - u * (y1 - y0))) * 0.7 / rr
        sub = bark[ys, xs]
        sub[m] = np.maximum(sub[m], (0.46 + 0.34 * side)[m])
        if d <= 3:
            rb = size * rng.uniform(0.05, 0.085) * (1 + 0.12 * d)
            ys, xs = _box(g, x1, y1, x1, y1, rb)
            X, Y = g.X[:, xs], g.Y[ys]
            e = 1 - np.hypot(X - x1, Y - y1) / rb
            m = e > body[ys, xs]
            body[ys, xs][m], clump[ys, xs][m] = e[m], i
            lit[ys, xs][m] = (((X - x1) * 0.6 - (Y - y1) * 0.8) / rb)[m]

    m = bark >= 0
    tone = bark + 0.24 * (vnoise(g.X * 70, g.Y * 22, 3) - 0.5)
    g.put(m, "bark", tone)
    # Snow rests where a limb is thick enough to have a top: air above, wood below.
    g.put(m & ~np.roll(m, 1, 0) & np.roll(m, -1, 0), "bough", tone + 0.12)

    f = 20 / size ** 0.5
    body += 0.55 * (fbm(g.X * f, g.Y * f, 17, 3) - 0.5)
    pos = np.flatnonzero(body > 0.1)
    who = clump.flat[pos]
    yy, xx = np.divmod(pos, g.w)
    px, py = g.x[xx], g.Y[yy, 0]
    crown = ((px - x) - 1.3 * (py - (y - 0.45 * size))) / (0.5 * size)
    tone = 0.5 + 0.34 * lit.flat[pos] + 0.3 * (fbm(px * 55, py * 55, 19, 2) - 0.5) + 0.14 * crown
    kind = np.searchsorted([0.4, 0.75], hash2(who, 0, 5))
    k = np.clip((hash2(who, 1, 5) * K + hash2(pos, 0, 9) * 3 - 1).astype(int), 0, K - 1)
    fall = 0.55 * hash2(pos, 0, 2) + 0.45 * hash2(who, 2, 5)
    # Ranked so the canopy-fullness curve maps straight onto the share of leaves still hanging.
    fall = (np.argsort(np.argsort(fall)) / max(len(pos), 1)).astype(F)
    return pos, steps(tone, T, g.B.flat[pos] * 0.5), (_LEAVES[kind] * K + k) * T, fall


def grove(g, rng, geo):
    """The big tree on the near rise and a few small ones on the far hill; big tree's pixels first."""
    big = plant(g, rng, TREE_X * g.A, geo.at(geo.near, TREE_X) + 0.02, 1.0, 7)
    small = [plant(g, rng, fx * g.A, geo.at(geo.far, fx) + 0.012, 0.27, 4) for fx in (0.50, 0.665, 0.855)]
    return tuple(np.concatenate(c) for c in zip(big, *small)), len(big[0])


def dots(g):
    """Sparse grass pixels that can turn into (flowers, leaf litter): each as (pixel, order, index)."""
    turf = np.isin(g.idx // (K * T), (ID["hill"], ID["meadow"], ID["front"]))
    under_tree = np.exp(-((g.X - TREE_X * g.A) / 0.3) ** 2)
    out = []
    for ink, chance, seed in (("flower", 0.013, 62), ("litter", 0.015 + 0.2 * under_tree, 64)):
        pos = np.flatnonzero(turf & (hash2(g.px, g.py, seed) < chance))
        v = (ID[ink] * K + g.cohort.flat[pos]) * T + (hash2(pos, 0, seed) * T).astype(int)
        out.append((pos, hash2(pos, 1, seed), v))
    return out
