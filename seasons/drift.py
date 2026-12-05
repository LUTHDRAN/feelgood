"""Things that fall or rise: shed leaves and petals, snow, and chimney smoke."""
import numpy as np

from .calc import F, plot
from .inks import T, at

LEAF, SNOW, SMOKE = 0, 1, 2
_ROOM = 900
_SMOKE_LIFE = 4.5


class Drift:
    def __init__(self, g, rng, floor, chimney):
        self.g, self.rng, self.floor, self.chimney = g, rng, floor, chimney
        self.live = np.zeros(_ROOM, bool)
        self.kind = np.zeros(_ROOM, np.int8)
        self.col = np.zeros((_ROOM, 3), np.uint8)
        self.x, self.y, self.vy, self.sway, self.rate, self.phase, self.stop, self.age = np.zeros((8, _ROOM), F)
        self.count = {LEAF: 0, SNOW: 0}

    def _add(self, kind, x, y, vy, sway, col, stop):
        slot = np.flatnonzero(~self.live)[:len(x)]
        n = len(slot)
        self.live[slot], self.kind[slot], self.sway[slot], self.age[slot] = True, kind, sway, 0
        self.x[slot], self.y[slot], self.vy[slot], self.stop[slot] = x[:n], y[:n], vy[:n], stop[:n]
        self.col[slot] = col[:n] if np.ndim(col) == 2 else col
        self.rate[slot], self.phase[slot] = self.rng.uniform(1.5, 4, n), self.rng.uniform(0, 6.28, n)

    def step(self, rgb, lut, canopy, hanging, t, dt, alm):
        """Spawn, move and draw. `hanging` indexes the big tree's canopy pixels still in leaf."""
        g, rng, h = self.g, self.rng, self.g.h
        pos, tone, base, _ = canopy
        n = rng.poisson((alm.shed * 40 + alm.petal * 12) * dt)
        if n and hanging.size:
            pick = rng.choice(hanging, n)
            ys, xs = np.divmod(pos[pick], g.w)
            speed = rng.uniform(.09, .17, n) * h * (0.6 if alm.petal > alm.shed else 1)
            self._add(LEAF, xs.astype(F), ys.astype(F), speed, 0.09 * h, lut[base[pick] + tone[pick]],
                      self.floor[xs] + rng.uniform(0, 0.1, n) * h)
        n = rng.poisson(alm.flakes * g.w * 0.55 * dt)
        if n:
            near = rng.random(n)
            self._add(SNOW, rng.uniform(-0.2, 1.05, n) * g.w, np.full(n, -1.0), (0.12 + 0.2 * near) * h,
                      0.03 * h, lut[at("snow") + T - 1 - (4 * (1 - near)).astype(int)], np.full(n, h + 1.0))
        n = rng.poisson(alm.smoke * 7 * dt)
        if n:
            cx, cy = self.chimney
            self._add(SMOKE, cx * h + rng.uniform(-.5, .5, n), np.full(n, cy * h),
                      -rng.uniform(.03, .055, n) * h, 0.012 * h, lut[at("snow") + T - 3], np.full(n, h + 1.0))

        live, smoke = self.live, self.kind == SMOKE
        gust = alm.wind * h * (0.045 + 0.03 * np.sin(t * 0.37))
        self.x += (gust * np.where(smoke, 0.5, 1) + self.sway * np.cos(self.phase + t * self.rate)) * dt
        self.y += self.vy * dt
        self.age += dt
        live &= (self.y < self.stop) & (self.x > -0.25 * g.w) & (self.x < g.w + 4)
        live &= self.age < np.where(smoke, _SMOKE_LIFE, 99)

        hard = live & ~smoke
        plot(rgb, self.x[hard], self.y[hard], self.col[hard])
        # A tumbling leaf shows its broad side half the time.
        flat = hard & (self.kind == LEAF) & (np.sin(self.phase + t * self.rate * 1.7) > 0.1)
        plot(rgb, self.x[flat] + 1, self.y[flat], self.col[flat])
        puff = live & smoke
        fade = 0.6 * (1 - self.age[puff] / _SMOKE_LIFE)
        plot(rgb, self.x[puff], self.y[puff], self.col[puff], fade)
        plot(rgb, self.x[puff] + 1, self.y[puff], self.col[puff], fade * (self.age[puff] > 1.2))
        self.count = {LEAF: int((hard & (self.kind == LEAF)).sum()), SNOW: int((hard & (self.kind == SNOW)).sum())}
