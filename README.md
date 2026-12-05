# feelgood

A pixel-art valley that drifts through the four seasons, rendered live in your terminal.

![The valley in summer, autumn, winter and spring](docs/preview.png)

One big tree, a river, a cottage and a mountain range, all drawn by code with no image
files. The canopy turns patch by patch and sheds, snow settles in drifts while the river
freezes from its banks, then the thaw brings blossom and the green comes back. A full year
takes one minute.

## Run it

Needs Python 3.10 or newer and [uv](https://docs.astral.sh/uv/):

```
uv run python -m seasons
```

Without uv, install numpy yourself (`pip install numpy`) and run `python -m seasons`.

It looks best in a terminal with 24-bit colour. Where the terminal doesn't advertise that,
it falls back to 256 colours, which is noticeably coarser.

## Keys

| Key | What it does |
| --- | --- |
| `space` | pause |
| `1` `2` `3` `4` | jump to summer, autumn, winter, spring |
| `←` `→` | halve or double the speed of the year |
| `h` | show or hide the status line |
| `q` | quit |

## Options

| Option | Default | |
| --- | --- | --- |
| `--year SEC` | `60` | seconds for a full year |
| `--fps N` | `30` | frame rate cap |
| `--start SEASON` | `summer` | season to open on |
| `--seed N` | `7` | a different seed grows a different tree |
| `--colors auto\|24\|256` | `auto` | colour depth |
| `--size COLSxROWS` | terminal size | draw at a fixed size |
| `--no-hud` | | hide the status line |
| `--frames N` | | stop after N frames and print timing |

## How it works

- **The scene is an image of palette indices, not colours.** Every pixel stores an ink
  (meadow, bark, water…), a tone, and a cohort. It is painted once per terminal size.
- **A season is a colour table.** Each ink has a dark-to-light ramp per season. About a dozen
  times a second the ramps are blended for the current moment of the year, and the whole frame is
  coloured with one lookup. Cohorts sit slightly apart in time, which is why leaves turn and
  snow settles in patches instead of all at once.
- **Only the moving parts are redrawn into the index image each frame:** sky and clouds,
  river, the leaves still hanging, flowers and leaf litter. Falling leaves, snow, smoke, the
  kite, geese and the snowman are stamped on afterwards.
- **Two pixels per character cell.** Each cell is an upper-half block `▀` with the top pixel
  as foreground and the bottom as background. Only cells that changed since the last frame
  are sent to the terminal.

## Layout

| File | Role |
| --- | --- |
| `seasons/__main__.py` | command line, main loop, status line |
| `seasons/scene.py` | builds the world for a size and composes each frame |
| `seasons/year.py` | the calendar: what happens when in the year |
| `seasons/inks.py` | palettes and the per-moment colour table |
| `seasons/land.py` | mountains, forest ridge, hills, cottage, pines |
| `seasons/flora.py` | tree skeleton, bark, canopy, flowers and litter |
| `seasons/sky.py` | sky gradient, sun, clouds, stars, moon |
| `seasons/water.py` | the river and its ice |
| `seasons/drift.py` | falling leaves, petals, snow, chimney smoke |
| `seasons/props.py` | kite, geese, butterflies, snowman |
| `seasons/term.py` | terminal output and keyboard |
| `seasons/calc.py` | noise, dithering and drawing helpers |

## Credit

The idea of a looping seasonal pixel scene came from watching a piece by @dwcminh.ascii.
This valley is an independent scene with its own code; nothing here is taken from that work.
