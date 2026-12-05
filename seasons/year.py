"""The calendar: what the valley is doing at year phase p.

p runs 0..4 and wraps: 0-1 summer, 1-2 autumn, 2-3 winter, 3-4 spring.
"""
from types import SimpleNamespace

import numpy as np

from .calc import key
from .inks import SEASONS, weights

_CURVES = {
    "leaf":   ((0, 1), (1.45, 1), (2.05, 0), (3.02, 0), (3.35, .85), (3.9, 1)),   # canopy fullness
    "shed":   ((1.05, 0), (1.45, .35), (1.85, 1), (2.08, 0)),                     # leaves coming down
    "petal":  ((0.15, 0), (3.3, 0), (3.5, .7), (3.85, 1)),
    "litter": ((1.3, 0), (2.0, 1), (3.0, 1), (3.3, 0)),                           # leaves on the grass
    "bloom":  ((0.9, 1), (1.3, 0), (3.05, 0), (3.4, 1)),                          # meadow flowers
    "flakes": ((1.75, 0), (1.95, 1), (2.85, 1), (3.02, 0)),                       # snow in the air
    "snow":   ((1.88, 0), (2.22, 1), (3.0, 1), (3.3, 0)),                         # snow on the ground
    "ice":    ((2.0, 0), (2.3, 1), (3.05, 1), (3.25, 0)),
    "night":  ((1.9, 0), (2.3, 1), (2.85, 1), (3.1, 0)),
    "smoke":  ((1.6, 0), (1.95, 1), (3.1, 1), (3.4, 0)),
    "kite":   ((0.12, 0), (0.3, 1), (0.8, 1), (0.98, 0)),
    "moths":  ((0.9, 1), (1.2, 0), (3.3, 0), (3.5, 1)),
    "south":  ((1.3, 0), (1.8, 1), (1.801, 0)),                                   # geese leaving
    "north":  ((3.2, 0), (3.65, 1), (3.651, 0)),                                  # and coming home
    "cloud":  ((0.5, .6), (1.5, .7), (2.5, .45), (3.5, .65)),                     # share of clouds out
    "wind":   ((0.5, .5), (1.5, 1), (2.5, .35), (3.5, .6)),
}
# Where the sun sits (x as a share of the width, y of the height) at each season's peak.
_SUN = np.array([(.70, .15), (.84, .41), (.96, .72), (.57, .28)])


def almanac(p):
    p %= 4
    a = SimpleNamespace(p=p, season=SEASONS[int(p)], **{k: key(p, v) for k, v in _CURVES.items()})
    a.sun = tuple(float(v) for v in weights(p, 0.08) @ _SUN)
    return a
