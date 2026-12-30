## 14. Using it

**The code runs on macOS and Linux with Python 3.12 or later.** This describes version 0.1.0:

```sh
uv add wold-ground   # or: pip install wold-ground; in Python it is `import wold`
```

**To get the ground of any box of Great Britain** then takes one call, with nothing prepared beforehand:

```python
import wold

ground = wold.britain((520_000, 270_000, 540_000, 290_000))  # whole kilometres on the National Grid
fields = ground.forcing(range(1))
```

It reads the published data, `fergusfettes/wold-gb` on Hugging Face, and only the blocks that the box touches. It asks for the data release that this version of wold was made with, `v1`, so the same wold gives the same ground; `version="main"` is the newest. The river lines are downloaded once and kept.

**To make your own store from the maps** takes a copy of the source and [uv](https://docs.astral.sh/uv/). This needs no account and no large file:

```sh
git clone https://github.com/FergusFettes/wold && cd wold
uv sync
uv run wold cut --crs EPSG:32632 --bbox 575000 5180000 585000 5190000 --res 500 --habitats mosaic --use water= --out out/first
uv run --with matplotlib python scripts/picture.py out/first out/first.png
```

This downloads about 80 MB for ten kilometres around Davos, makes a store from it, and draws its heights, habitats and water. `docs/first-picture.md` continues with a piece of Britain.

### 14.1 The commands

| Command | What it does |
|---|---|
| `wold raw` | lists every raw map, how large it is and how to get it; `wold raw britain` downloads those that may be downloaded, 2.8 GB |
| `wold sources` | lists sources, versions and licences |
| `wold cut` | makes a store for a box. `wold cut -h` names every option |
| `wold recut` | makes a store again from its own manifest, and lists what differs |
| `wold peat` | grows Britain's peat through 11,700 years |
| `wold provenance` | writes the tables of rules and numbers |
| `wold cards` | runs the checks of chapter 10. `--build` leaves the test sets unopened |
| `wold release` | assembles, checks and describes a release of data |

`wold cards` needs the tables of measurements in `checks/data`, most of which are not in the public copy (appendix D). The automatic tests need none.

HadUK-Grid needs a free account at CEDA. Without one, `--use climate=chelsa_v21` uses CHELSA's climate instead.

### 14.2 From Python

`import wold` gives everything that will be kept stable; `docs/public.md` has a line on each name. First make a store, here ten kilometres of low ground south of the Humber, from maps that `wold raw britain` has downloaded:

```sh
uv run wold cut --bbox 480000 418000 490000 428000 --res 500 --habitats mosaic --use climate=chelsa_v21 --out out/humber
```

Then read a box of it and calculate its water for an average year:

```python
import wold

tile = wold.fetch((480000, 418000, 490000, 428000), root="out/humber")
places, fields = wold.read_cells("out/humber", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]  # m under the ground: (runs, places, habitats, months)
```

In both squares the water in the valley floor is 0.3 to 0.4 m down in January and 2.2 to 2.4 m in August. A habitat that a square does not have reads `nan`.

**A run over a map of today's ground** (`wold.MapGround`) should be given the national river lines as `rivers`. The option `shore` is then on by default: riverbanks follow the river's level, and the water table under tidal ground is kept at or above sea level. Without the river lines, by the model's own rules, summer water is 0.4 to 0.9 m too deep on tidal floodplain and valley floor, and 0.4 m too deep under riverbanks (section 5.4.1). Runs through time leave `shore` off.

`wold.britain` does both by itself.

**Data with named axes.** `wold.datasets` returns a store, its water in the average year or the output of a run as xarray datasets, and writes one field as a GeoTIFF for a map program:

```python
water = wold.datasets.average_water("out/humber")
water.water_depth.sel({"class": "floodplain", "month": 8})
wold.datasets.to_geotiff(water.water_depth, "depth.tif", water.crs)
```

**To connect your own model,** use any `LivingGround` (9.3).

A store can also be read from a web address: `fetch` then downloads only the blocks it needs.

### 14.3 The licence follows from the data

**The licence is worked out, not typed in.** Each source in the registry carries its own licence, read on the maker's page, with the day it was read. When a store is made, the program works out the licence of the result from the sources used and writes it into the store with the credits. It refuses a mix that no licence allows, such as share-alike with non-commercial (`wold.licence`).

- *The national store of this report* carries CC BY 4.0 with the credits of its ten sources, listed in Appendix C.
- *A source with unclear terms* counts as closed. It may be used, if asked for, on the machine that holds it, and anything made with it says so.
- *The national river lines* carry CC BY 4.0 with the credits of six sources.
- *The code* is under Apache 2.0. That does not cover the data.

### 14.4 What is not published

| What | Why |
|---|---|
| river gauges' flows (National River Flow Archive) | its terms do not let them be passed on. Scores and credits are given |
| single soil pits of LandIS, and tables of them | withheld by our choice, not by its terms; the portal gives them. Scores and credit are given |
| soil profiles of the SPADE collection within WoSIS | for non-commercial use only. The rest of WoSIS is open, CC BY 3.0 or 4.0 by profile |
| stores with a depth to bedrock from the BGS thickness model | for non-commercial use only |
| stores with drowned land | a guess (section 8.3) |
| runs on two past climates whose makers state no terms | no permission. No figure from them is in this report |
| data kept back for tests not yet made | a test whose answers have been read is no test |

`wold release build` makes one folder for each kind of licence. `wold release check` looks for closed sources, personal names, keys and home folders before anything may be published. `wold release publish FOLDER OWNER/NAME v1` works only for a person at a keyboard; `--update` adds the next version to an existing repository. A published version never changes.
