"""Palettes. Each ink is a dark-to-light ramp per season; `lut` blends them for one moment."""
import numpy as np

from .calc import F, smooth

T, K = 12, 16
SEASONS = ("summer", "autumn", "winter", "spring")

# ink: (spread, hold, snow, summer, autumn, winter, spring)
#   spread  how far apart in the year this ink's K cohorts change colour (patchy turning)
#   hold    share of each season spent on its pure palette before blending onward
#   snow    how completely settled snow hides it
_INKS = {
    "sky": (0, .2, 0,
            "2a66c8 3f85dc 5fa4ea 8cc4f2 bfe0f6 e6f3f4 fff7cf",
            "33386e 5a4f88 96608c d27a72 f2a25c fcc96a ffeaa6",
            "0e1433 16214d 22366e 3b5590 6f7fb4 b693b4 eeb9a4",
            "5e9fdc 83bbe8 a9d4f0 cde7f3 eaf0e6 fbeedd fff6d6"),
    "cloud": (0, .2, 0, "8fb0d6 c9dcef f4f9fd ffffff", "7a4f7c c4706f f4a86a ffd896",
              "1b2550 2b3a6c 46588c 6a7aa8", "a9bfe0 dbe6f4 fbf3f6 ffffff"),
    "mtn": (0, .25, 1, "4f74a8 6b90c0 8fb0d6 b4cde6", "4c3f78 75528a a86c90 dc9088",
            "1c2752 2b3b6c 425688 5f72a2", "6c90bc 8dacd0 b0c8e0 d0e0ee"),
    "forest": (.1, .25, .5, "163f3c 20584a 2f7458 43906a", "33283f 53364a 7a4a45 a66a44",
               "0f1730 18233f 233352 31466a", "2a5c58 3c7a68 549a7a 74b88c"),
    "hill": (.12, .25, 1, "2f7f46 4a9c50 6cb85a 98d46c", "86602a aa8032 cea43e ecc85a",
             "262e4c 363f60 4a5474 606a88", "4e9a50 70b85c 98d470 c2ea8c"),
    "meadow": (.15, .25, 1, "195f30 257c38 3a9a40 5cb648 8ad254 bce868",
               "5c4318 866222 b0862a d2aa38 eccc50 fbe67c",
               "1e2540 2c3552 3d4766 525d7c", "2a7438 3f9644 5eb650 88d262 b6ea7c def69c"),
    "front": (.15, .25, 1, "0b301e 124a26 1c662e 2e8436 4ca040", "30200f 4c3414 6e4e1a 946e22 b8922e",
              "12162a 1c2238 2a3350 3a4564", "123e24 1c5a2c 2e7a36 4a9a42 70b852"),
    "snow": (0, .2, 0, "8ea8d4 c4d6ee f2f7ff ffffff", "9c86ac d4b0c0 fbe0d0 fff6e8",
             "3f4f90 6478bc 94a6de c2cef2 e8eefc", "9ab4dc cadcf0 f4f8ff ffffff"),
    "water": (0, .2, 0, "17508f 2470b6 3c94d6 6cbaea a8dcf6 f0fbff",
              "2f2f66 5a4a88 a8627e e69060 fcc272 fff0b8",
              "0e1638 182654 28407c 4464a4", "2f74b0 4c98cc 78bce4 acdaf2 e0f2fa ffffff"),
    "ice": (0, .2, .3) + ("2c4a94 4a6cb8 6e92d4 98b8e8 c0d8f6",) * 4,
    "leaf_a": (.22, .44, 0, "0d4420 14602a 228030 3a9e3a 62bc48 96d858 c8ee70",
               "7a4a0c a6680f d48e16 f0b424 ffd648 ffee88",
               "3a2026 5c3038 86484c", "a8487a cc6c98 e894b6 f8bcd2 ffe0ea fff6f8"),
    "leaf_b": (.22, .44, 0, "0f4a26 186830 288838 44a642 70c24e a4dc5c d2f078",
               "64260c 923a10 c05416 e47620 fc9c3a ffc468",
               "3a2026 5c3038 86484c", "b878a0 dca4c0 f4cedc ffe8f0 ffffff"),
    "leaf_c": (.22, .44, 0, "0a3c22 105628 1a7430 2e9238 50ae44 80cc52 b0e466",
               "450e16 6e161c 9c2422 c63c30 e66046 f88c64",
               "3a2026 5c3038 86484c", "34742a 529a36 7cc048 aade60 d6f284"),
    "bark": (0, .25, 0, "24160e 3c2618 573a24 745232 946e46", "22120a 3e2110 60381a 865526 ac7636",
             "0c0c18 181828 28263c 3c3852 544e6c", "2c1c14 46301f 62462c 80603e a07e56"),
    "pine": (0, .25, .55, "0c3328 14503a 1f6e4a 2e8c58", "14302a 205038 316c44 478650",
             "0a1630 122444 1c3658 2a4a6c", "124434 1c6446 2c8456 44a468"),
    "wall": (0, .25, 0, "8a7c62 e6d8b8 f6ecd2", "845630 e8a868 fcd090",
             "1e2244 3c4370 525a8a", "90846a ecdfc2 faf2dc"),
    "roof": (0, .25, 1, "6e2a20 983c2c c0543a", "70281a 9c3a20 c8562c",
             "1a1c38 262a4c 343a60", "74322a a04636 c86046"),
    "glass": (0, .3, 0, "22304e 34466a", "c88a3a ffd060", "f0a030 ffd860 fff0a8", "2c3c5c 44587c"),
    "flower": (0, .25, 1) + ("ffffff ffe14a ff8fb8 c58cff ff5a4a fff2a0 ffb0d0",) * 4,
    "litter": (0, .25, 1) + ("8a3a10 c85a14 f09020 ffc23a b02a20 6a3a14",) * 4,
}
_INKS["bough"] = (0, .25, .9) + _INKS["bark"][3:]


def _ramp(spec):
    c = np.array([[int(s[i:i + 2], 16) for i in (0, 2, 4)] for s in spec.split()], F)
    at = np.linspace(0, len(c) - 1, T)
    return np.stack([np.interp(at, np.arange(len(c)), c[:, j]) for j in range(3)], 1)


ID = {name: i for i, name in enumerate(_INKS)}
RAMPS = np.array([[_ramp(v[3 + s]) for v in _INKS.values()] for s in range(4)], F)
_SPREAD, _HOLD, _SNOW = (np.array([v[i] for v in _INKS.values()], F)[:, None] for i in range(3))
_COHORT = np.linspace(-1, 1, K, dtype=F)[None, :]
_ORDER = np.linspace(0, 1, K, dtype=F)[None, :]
# The far range keeps its caps all year: its highest cohorts always count as snowed on.
_FLOOR = np.zeros_like(_SNOW)
_FLOOR[ID["mtn"]] = 0.25


def at(ink, k=0):
    """Index of tone 0 for cohort k of an ink."""
    return (ID[ink] * K + k) * T


def weights(p, hold=0.25):
    """Blend weights of the four seasons at year phase p; each is pure for `hold` around its peak."""
    q = (np.asarray(p, F) - F(0.5)) % 4
    i = np.floor(q).astype(int) % 4
    f = smooth(hold, 1 - hold, q - np.floor(q))
    w = np.zeros(np.shape(f) + (4,), F)
    np.put_along_axis(w, i[..., None], (1 - f)[..., None], -1)
    np.put_along_axis(w, ((i + 1) % 4)[..., None], f[..., None], -1)
    return w


def lut(p, snow):
    """Colour table (inks x cohorts x tones, 3) for year phase p with `snow` (0..1) settled."""
    col = np.einsum("mks,smtc->mktc", weights(p + _SPREAD * _COHORT, _HOLD), RAMPS)
    # Settled snow borrows only the bright half of the snow ramp, so rough ground still reads as white.
    white = col[ID["snow"], 0][(np.arange(T) + T) // 2]
    cover = smooth(0, 1, ((snow + _FLOOR * (1 - snow)) * 1.15 - _ORDER) / 0.15) * _SNOW
    col += (white - col) * cover[..., None, None]
    return (col + 0.5).astype(np.uint8).reshape(-1, 3)
