"""Small seasonal visitors: a kite, geese, butterflies and a snowman."""
import numpy as np

from .calc import plot, smooth
from .inks import T, at

_MOTHS = ((0.62, 0.74, (255, 226, 90)), (0.86, 0.80, (255, 255, 255)), (0.50, 0.88, (255, 150, 70)))


def kite(g, rgb, t, out, hand):
    """A child on the far hill lets a kite out as summer arrives and reels it in as it ends."""
    if out <= 0:
        return
    hx, hy = hand
    plot(rgb, [hx, hx, hx], [hy, hy + 1, hy + 2], [(238, 200, 160), (60, 90, 200), (60, 90, 200)])
    e = smooth(0, 1, out)
    kx = hx + ((0.585 + 0.03 * np.sin(t * 0.55)) * g.w - hx) * e
    ky = hy + ((0.15 + 0.025 * np.sin(t * 0.8 + 1)) * g.h - hy) * e
    u = np.linspace(0, 1, g.h)
    plot(rgb, hx + (kx - hx) * u, hy + (ky - hy) * u + 0.07 * g.h * e * np.sin(np.pi * u), (240, 240, 230), 0.4)
    s = max(2, round(0.022 * g.h))
    dy, dx = np.mgrid[-s:s + 1, -s:s + 1]
    m = np.abs(dx) + np.abs(dy) <= s
    plot(rgb, kx + dx[m], ky + dy[m], np.where((dx[m] < 0)[:, None], (236, 72, 56), (176, 40, 44)))
    i = np.arange(1, 7)
    plot(rgb, kx - i * 0.9 + 1.2 * np.sin(t * 5 + i * 0.9), ky + s + i * 1.4,
         np.where((i % 2 == 0)[:, None], (255, 214, 64), (236, 72, 56)))


def geese(g, rgb, t, u, way):
    """A V of birds crossing the sky; u is 0..1 progress, way is -1 leftward or +1 rightward."""
    if not 0 < u < 1:
        return
    lead = (0.5 + way * (1.3 * u - 0.65)) * g.w
    i = np.arange(-3, 4)
    bx = lead - way * np.abs(i) * max(4, 0.035 * g.h)
    by = (0.13 + 0.03 * np.sin(u * 9)) * g.h + i * max(2, 0.018 * g.h)
    wing = np.round(np.sin(t * 9 + i * 1.3))
    for dx, dy in ((0, 0 * wing), (-1, -wing), (1, -wing)):
        plot(rgb, bx + dx, by + dy, (26, 24, 40))


def moths(g, rgb, t, out):
    for i, (fx, fy, col) in enumerate(_MOTHS):
        if out <= i / len(_MOTHS):
            continue
        x = (fx * g.A + 0.07 * np.sin(t * 0.5 + i * 2.1) + 0.02 * np.sin(t * 2.3 + i)) * g.h
        y = (fy + 0.03 * np.sin(t * 0.8 + i) + 0.012 * np.sin(t * 3.1 + i * 4)) * g.h
        lift = int(t * 7 + i) % 2
        plot(rgb, [x, x - 1, x + 1], [y, y - lift, y - lift], col)


def snowman(g, rgb, lut, built, x, y):
    """Three snowballs stacked one at a time as snow settles, shrinking again in the thaw."""
    if built <= 0.02:
        return
    snow, coal = at("snow"), (26, 24, 40)
    lit, mid, dark, edge = lut[snow + T - 1], lut[snow + T - 5], lut[snow + 3], lut[snow + 1]
    balls, cy = [], y
    for i, (share, least) in enumerate(((0.046, 3.4), (0.034, 2.6), (0.025, 1.9))):
        grown = float(np.clip(built * 3 - i, 0, 1))
        if grown < 0.4:
            return
        r = max(share * g.h, least) * grown      # never so small that the balls stop reading as round
        cy -= r
        n = int(r + 2)
        dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
        rim = dx * dx + dy * dy <= (r + 1) ** 2 + 0.3
        plot(rgb, x + dx[rim], cy + dy[rim], edge)
        m = dx * dx + dy * dy <= r * r + 0.3
        side = ((dx - dy)[m] / r)[:, None]
        plot(rgb, x + dx[m], cy + dy[m], np.where(side > -0.1, lit, np.where(side < -0.8, dark, mid)))
        balls.append((cy, r))
        cy -= r * 0.7
    (_, _), (by, br), (hy, hr) = balls
    reach, brim = np.arange(1, 4), np.arange(-1, 2) * max(1, round(hr * 0.6))
    for s in (-1, 1):
        plot(rgb, x + s * (br + reach), by - reach * 0.7, (70, 48, 34))
    plot(rgb, [x, x, x - 1, x + 1], [by - 1, by + 1, hy - 1, hy - 1], coal)
    plot(rgb, [x + 1, x + 2], [hy, hy], (255, 140, 40))
    span = np.arange(brim[0] - 1, brim[-1] + 2)
    plot(rgb, x + span, np.full(span.size, hy + hr), (214, 52, 60))
    plot(rgb, x + span, np.full(span.size, hy - hr + 0.5), coal)
    for up in (1, 2):
        plot(rgb, x + span[1:-1], np.full(span.size - 2, hy - hr + 0.5 - up), coal)
