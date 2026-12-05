"""Numeric helpers shared by every layer."""
import numpy as np

F = np.float32


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hash2(ix, iy, seed=0):
    """Repeatable 0..1 noise on an integer lattice."""
    h = np.asarray(ix, np.int64) * 374761393 + np.asarray(iy, np.int64) * 668265263 + seed * 362437
    h &= 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF).astype(F) / F(65536)


def vnoise(x, y, seed=0):
    x, y = np.asarray(x, F), np.asarray(y, F)
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    xi, yi = xi.astype(np.int64), yi.astype(np.int64)
    a, b = hash2(xi, yi, seed), hash2(xi + 1, yi, seed)
    c, d = hash2(xi, yi + 1, seed), hash2(xi + 1, yi + 1, seed)
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(x, y, seed=0, octaves=4):
    x, y = np.asarray(x, F), np.asarray(y, F)
    out, amp, total = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * vnoise(x * 2 ** o, y * 2 ** o, seed + 31 * o)
        total += amp
        amp *= 0.5
    return out / total


def bayer(h, w):
    """Ordered-dither thresholds in -0.5..0.5, tiled over an h x w canvas."""
    m = np.zeros((1, 1))
    for _ in range(3):
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return np.tile((m + 0.5) / 64 - 0.5, (h // 8 + 1, w // 8 + 1))[:h, :w].astype(F)


def steps(tone, n, dither=0.0):
    """Quantise a 0..1 tone to n levels; `dither` is a threshold field in -0.5..0.5."""
    return np.clip(tone * (n - 1) + 0.5 + dither, 0, n - 1).astype(np.int32)


def key(p, points):
    """Keyframe curve that wraps around the four-season year."""
    xs, ys = zip(*points)
    return float(np.interp(p % 4, xs, ys, period=4))


def seg(X, Y, ax, ay, bx, by):
    """Distance to segment a-b, and how far along it (0..1) the nearest point lies."""
    dx, dy = bx - ax, by - ay
    u = np.clip(((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.hypot(X - ax - u * dx, Y - ay - u * dy), u


def glow(rgb, cx, cy, r, col, gain, mask=None):
    """Add a soft round light of pixel radius r to an RGB frame, optionally only where mask is set."""
    h, w = rgb.shape[:2]
    ys = slice(min(h, max(0, int(cy - r))), min(h, max(0, int(cy + r) + 1)))
    xs = slice(min(w, max(0, int(cx - r))), min(w, max(0, int(cx + r) + 1)))
    yy, xx = np.mgrid[ys, xs]
    a = np.clip(1 - ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r), 0, 1) ** 2 * gain
    if mask is not None:
        a = a * mask[ys, xs]
    box = rgb[ys, xs]
    box[:] = np.minimum(box + a[..., None] * np.asarray(col, F), 255)


def plot(rgb, xs, ys, col, alpha=1.0):
    """Stamp points onto an RGB frame, dropping any that fall outside it."""
    xi, yi = np.floor(np.atleast_1d(xs)).astype(int), np.floor(np.atleast_1d(ys)).astype(int)
    ok = (xi >= 0) & (xi < rgb.shape[1]) & (yi >= 0) & (yi < rgb.shape[0])
    col = np.broadcast_to(np.asarray(col, F), xi.shape + (3,))[ok]
    under = rgb[yi[ok], xi[ok]]
    rgb[yi[ok], xi[ok]] = under + (col - under) * np.broadcast_to(np.asarray(alpha, F), xi.shape)[ok, None]
