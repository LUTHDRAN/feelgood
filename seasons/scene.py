"""The world: builds every layer for one canvas size and composes a frame for any moment."""
import numpy as np

from . import flora, inks, land, props
from .drift import LEAF, SNOW, Drift
from .calc import fbm, glow, smooth
from .inks import ID, K, T
from .sky import Sky

_PALETTE_HZ = 12    # season colours drift slowly; refreshing them less often keeps redraws sparse


class World:
    def __init__(self, w, h, seed=7):
        self.g = g = land.Grid(w, h)
        rng = np.random.default_rng(seed)
        self.geo = geo = land.build(g)
        self.canopy, self.big = flora.grove(g, rng, geo)
        geo.river.settle(g)
        self.dots = flora.dots(g)
        self.sky = Sky(g, rng)

        turf = np.isin(g.idx // (K * T), (ID["hill"], ID["meadow"], ID["front"])) & (g.idx % T < T - 1)
        self.turf = np.flatnonzero(turf)
        ty, tx = np.divmod(self.turf, w)
        self.gust = tx * 0.19 + ty * 0.5 + 5 * fbm(tx * 0.03, ty * 0.08, 81, 2)
        cy, cx = np.divmod(self.canopy[0], w)
        self.rustle = cx * 0.33 + cy * 0.21 + 6 * fbm(cx * 0.06, cy * 0.06, 83, 2)

        floor = np.where(geo.near < 0.97, geo.near, geo.mid + 0.12) * h
        self.drift = Drift(g, rng, floor, geo.home.chimney)
        self.hand = (0.705 * w, geo.at(geo.far, 0.705) * h - 3)
        self.snowman = (0.46 * w, (geo.at(geo.near, 0.46) + 0.02) * h)
        self.lut, self.lut_at = None, -1.0

    @property
    def counts(self):
        return self.drift.count[LEAF], self.drift.count[SNOW]

    def frame(self, t, dt, alm):
        """RGB image (h, w, 3) at animation time t for the calendar moment `alm`."""
        g = self.g
        if self.lut is None or abs(t - self.lut_at) >= 1 / _PALETTE_HZ:
            self.lut, self.lut_at = inks.lut(alm.p, alm.snow), t
        idx = g.idx.copy()
        self.sky.paint(g, idx, t, alm)

        gust = np.sin(self.gust - t * (1.2 + 2.2 * alm.wind)) > 0.93
        idx.flat[self.turf[gust]] += 1
        self.geo.river.paint(idx, t, alm)
        for (pos, order, v), amount in zip(self.dots, (alm.bloom, alm.litter)):
            show = order < amount
            idx.flat[pos[show]] = v[show]

        pos, tone, base, fall = self.canopy
        hanging = fall < alm.leaf
        stir = np.sin(self.rustle + t * (1.5 + 2 * alm.wind)) > 0.86
        idx.flat[pos[hanging]] = (base + np.minimum(tone + stir, T - 1))[hanging]

        rgb = self.lut[idx]
        self.sky.lights(g, rgb, idx, self.lut, t, alm)
        wx, wy = self.geo.home.window
        glow(rgb, wx * g.h, wy * g.h, 0.07 * g.h, (255, 180, 80), 0.45 * alm.night)
        props.geese(g, rgb, t, alm.south, -1)
        props.geese(g, rgb, t, alm.north, 1)
        props.kite(g, rgb, t, alm.kite, self.hand)
        props.snowman(g, rgb, self.lut, smooth(0.5, 0.95, alm.snow), *self.snowman)
        props.moths(g, rgb, t, alm.moths)
        self.drift.step(rgb, self.lut, self.canopy, np.flatnonzero(hanging[:self.big]), t, dt, alm)
        return rgb
