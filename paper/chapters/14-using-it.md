## 14. Using it

**The code runs on macOS and Linux with Python 3.12 or later.** This describes version 0.1.0. On 26 December 2026 it is on GitHub and not yet on PyPI, so it is installed from there:

```sh
uv add git+https://github.com/FergusFettes/wold
```

Once it is published on PyPI, `uv add wold` or `pip install wold` will do.

**The ground of any box of Great Britain** then takes one call and nothing cut beforehand:

```python
import wold

ground = wold.britain((520_000, 270_000, 540_000, 290_000))  # whole kilometres on the National Grid
fields = ground.forcing(range(1))
```

It reads the published data, `fergusfettes/wold-gb` on Hugging Face, and only the blocks that the box touches. It asks for the release that this wold was made with, `v1`, so the same wold gives the same ground; `version="main"` is the newest. The river lines are fetched once and kept.

**To cut ground of one's own** takes a copy of the source and [uv](https://docs.astral.sh/uv/). This needs no account and no large file:

```sh
git clone https://github.com/FergusFettes/wold && cd wold
uv sync
uv run wold cut --crs EPSG:32632 --bbox 575000 5180000 585000 5190000 --res 500 --habitats mosaic --use water= --out out/first
uv run --with matplotlib python scripts/picture.py out/first out/first.png
```

This fetches about 80 MB for ten kilometres round Davos, cuts it, and draws its heights, habitats and water. `docs/first-picture.md` goes on to a piece of Britain.

### 14.1 The commands

| Command | What it does |
|---|---|
| `wold raw` | lists every raw map, how large it is and how it is had; `wold raw britain` fetches what may be fetched, 2.8 GB |
| `wold sources` | lists sources, versions and licences |
| `wold cut` | writes a store for a box. `wold cut -h` names every option |
| `wold recut` | makes a store again from its own manifest, and says what differs |
| `wold peat` | grows Britain's peat through 11,700 years |
| `wold provenance` | writes the tables of rules and numbers |
| `wold cards` | runs the checks of chapter 10. `--build` leaves test halves shut |
| `wold release` | lays out, checks and describes a release of data |

`wold cards` needs the tables of measurements in `checks/data`, most of which are not in the public copy (appendix D). The tests need none.

HadUK-Grid needs a free account at CEDA. Without it, `--use climate=chelsa_v21` gives CHELSA's climate instead.

### 14.2 From Python

`import wold` gives everything that is promised to stay; `docs/public.md` has a line on each name. First cut a store, here ten kilometres of low ground south of the Humber, from maps that `wold raw britain` has fetched:

```sh
uv run wold cut --bbox 480000 418000 490000 428000 --res 500 --habitats mosaic --use climate=chelsa_v21 --out out/humber
```

Then read a box of it and run its water for an average year:

```python
import wold

tile = wold.fetch((480000, 418000, 490000, 428000), root="out/humber")
places, fields = wold.read_cells("out/humber", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]  # m under the ground: (runs, places, habitats, months)
```

In both squares the valley floor has its water 0.3 to 0.4 m down in January and 2.2 to 2.4 m in August. A habitat that a square does not have reads `nan`.

**A run over a map of today's ground** (`wold.MapGround`) should be given the national river lines as `rivers`: the river's level under the bank and the sea's under tidal ground then come by default (`shore`). Without them, by the model's own rules, summer water lies 0.4 to 0.9 m too deep on tidal floodplain and valley floor, and 0.4 m under riverbanks (section 5.4.1). Runs through time leave it off.

`wold.britain` does both by itself.

**With every axis named.** `wold.datasets` gives a store, its water in the average year or the output of a run as xarray datasets, and writes one field as a GeoTIFF for a map program:

```python
water = wold.datasets.average_water("out/humber")
water.water_depth.sel({"class": "floodplain", "month": 8})
wold.datasets.to_geotiff(water.water_depth, "depth.tif", water.crs)
```

**A model of one's own** stands on any `LivingGround` (9.3).

A store can also lie behind a web address: `fetch` then reads only the blocks it needs.

### 14.3 The licence follows from the data

**No licence is typed in.** Each source in the registry carries its own, read at the maker's page, with the day it was read. A cut works out what its output must carry from the sources it used, writes it into the store with the credits, and refuses a mix that no licence allows, such as share-alike with non-commercial (`wold.licence`).

- *The national store of this report* carries CC BY 4.0 with the credits of its ten sources, listed in Appendix C.
- *A source with unclear terms* counts as closed. It may be used on the machine that holds it, by name, and what is made with it says so.
- *The national river lines* carry CC BY 4.0 with the credits of six sources.
- *The code* is under Apache 2.0. That does not cover the data.

### 14.4 What is not given out

| What | Why |
|---|---|
| river gauges' flows (National River Flow Archive) | its terms do not let them be passed on. Scores and credits are given |
| single soil pits of LandIS, and tables of them | kept back by choice, not by its terms; the portal gives them. Scores and credit are given |
| soil profiles of the SPADE collection within WoSIS | for non-commercial use only. The rest of WoSIS is open, CC BY 3.0 or 4.0 by profile |
| stores with a depth to bedrock from the BGS thickness model | for non-commercial use only |
| stores with drowned land | a guess (section 8.3) |
| runs on two past climates whose makers state no terms | no permission. No figure from them is in this report |
| data kept back for tests not yet made | a test read beforehand is no test |

`wold release build` lays out one folder for each kind of licence and `wold release check` looks for closed sources, personal names, keys and home folders before anything may go. `wold release publish FOLDER OWNER/NAME v1` works only for a person at a keyboard; `--update` puts the next version into a repository that is there, and a version once given never changes.
