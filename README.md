# wold

Turns open maps into ground a living world can stand on: tiles of terrain, habitats and climate for any box; soil water, bogs, fens, rivers and storms through the year;
and peat, sea and climate through the last 12,000 years. It is the ground under weald, a forest model, which never imports it.

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 on macOS or Linux (file locking uses `fcntl`).

```sh
git clone git@github.com:FergusFettes/wold.git && cd wold
uv sync
uv run pytest                      # made-up data, no downloads; about two minutes
uv run --with-editable ../weald pytest tests/test_switches.py tests/test_weald.py   # with weald beside it
```

To use it in another project: `uv add git+ssh://git@github.com/FergusFettes/wold`.

**[From nothing to a first picture](docs/first-picture.md)** takes three commands and no files prepared by hand.

```python
import wold
tile = wold.fetch((575000, 5180000, 585000, 5190000), profile="open", root="out/first")
tile.fields["elevation"], tile.classes, tile.manifest["licence"]
```

**What a program may use** is what `import wold` gives: [docs/public.md](docs/public.md) lists it with an example.

## Where things are

| | |
|---|---|
| What the model does, its scores, what was tried and left off, what each default cost | [paper/methods.md](paper/methods.md), built from `methods.src.md` by `uv run python scripts/paper.py` |
| How it is built | [docs/architecture.md](docs/architecture.md) |
| How it is kept: settings, sources, lint, proof of sameness | [docs/house-style.md](docs/house-style.md) |
| What it lacks | [paper/gaps.md](paper/gaps.md) |
| Every rule and number, with its source | [paper/tables](paper/tables), written by `uv run wold provenance paper/tables` from `src/wold/provenance/records.yaml` |
| Scores against measurements | [checks/SCORECARDS.md](checks/SCORECARDS.md); `uv run wold cards 2.5` runs one card. Many need data in `data/raw` that is not in git |
| Each experiment: its forecast, marks and result | `experiments/*.yaml`, with the script of the same name |
| What stands between the data and a release | [docs/release-blockers.md](docs/release-blockers.md). `wold release build` lays a store out as a data hub expects, `wold release check` says what is wrong with it |
| Data sets, licences and checksums | `src/wold/sources/registry.yaml`, `data/raw.lock.yaml` |
| Which places are building, test or sealed | `checks/data/*_split.csv` |

## Logging experiments

A commit that states, settles or withdraws an experiment ends with a block, forecast and result in separate commits:

```
Experiment: flood-soak
Verdict: forecast | adopted | off | failed | open | withdrawn
Finding: one line, with the number and what it is held against
Relies-on: other-experiment, weald:its-experiment
Replaces: older-experiment
```

A correction is a new commit with a new block (`git commit --allow-empty`), never an edit.

## Use

weald's own check on a tile runs if weald is there:
`uv run --with-editable ../weald pytest tests/test_weald.py`.

```sh
export WOLD_RAW_PATH=/path/to/raw   # extra read-only raw directories, colon separated

uv run wold sources
uv run wold cut --bbox 360000 255000 600000 530000 --res 1000 --habitats mosaic --out out/humber-1km
uv run wold cut --crs lonlat --bbox 9.6 46.6 10.2 47.0 --res 1000 --habitats mosaic --out out/davos-1km
uv run wold cut --bbox 480000 418000 490000 428000 --res 1000 --habitats mosaic --terrain ea_lidar \
    --context 360000 255000 600000 530000 --out out/squares/humber
uv run wold cut --bbox 0 0 660000 1230000 --res 1000 --habitats mosaic --split out/scratch --out out/gb/present  # Britain
uv run --with matplotlib scripts/national_summary.py out/gb/present
uv run wold cut ... --water natural       # no canals, drains or reservoirs
WOLD_REAL_TILES=out/humber-1km uv run --with-editable ../weald pytest tests/test_weald.py -k real   # weald's check on a cut store
```

```python
tile = wold.fetch((480000, 418000, 490000, 428000), profile="open", root="out/humber-1km")
```

**Sources.** `src/wold/sources/registry.yaml` holds a citation, licence class and checksums per dataset. `uv run wold raw` lists each map, whether it is here, and how it is had; `uv run wold raw os_vmd`
fetches one that has an open, direct address, and `wold raw britain` all that a British cut needs. The rest are had by hand, with the reason given: HadUK-Grid needs a free account. Raw files are checked
on use. Downloads go to `data/raw/` and their checksums to `data/raw.lock.yaml`.

**Licences.** The code is under [Apache 2.0](LICENSE). That does not cover the tiles: each store carries its own terms and
credits in its `LICENCE.md`, which follow from the data it was cut from.

**Before this repository is opened to anyone else, its history must be cleaned or a fresh one begun.** Commits of 23 December 2026
hold 98 soil profiles of EU-SPADE (CC BY-NC 4.0), since moved to `data/raw/wosis_spade`, and a file with a home folder's path.

**A profile limits the inputs; it is not the output licence.** `open` allows open, attribution and share-alike sources. `noncommercial` swaps share-alike for
non-commercial. `everything` allows any one of them. No profile lets share-alike meet a non-commercial source, or
two different share-alike licences meet, in one output. The output licence follows from the sources a cut really
used, so the same cut under two profiles can carry the same licence. Each build works it out and writes `LICENCE.md`.

**Stores** are cloud-optimised GeoTIFFs, one file per block and field group, plus a manifest:
[docs/tile-format.md](docs/tile-format.md). GeoTIFF was chosen over sharded Zarr because any GIS opens it, range
reads work over plain HTTP, and Britain at 1 km is under 100 files. The cost is one dtype per file.

**Big cuts.** `--split DIR` finds flow directions once, then routes each group of river basins alone and works through
the rest in blocks. The result is identical to a cut in one piece, which a test checks. Pixel layers go to `DIR` and
are deleted: Britain needs about 12 GB there.

**Habitats.** Eight classes: water, riverbank, floodplain, valley floor, lower, mid and upper slope, steep ground.
`mosaic` keeps all their shares; `tile` gives each cell its largest class. Thresholds and their sources are in
`habitat.PARAMS`. The riverbank strip is one channel width each side, 5 to 30 m, along channels draining 1 km² or
more (16 km² on bare chalk). **That rule is a prior**; only the channel width (Hey and Thorne 1986) and the height of the bank (River Habitat Survey) have a source.

Known limits:

- With `--water present`, drainage ditches count as rivers and get a riverbank. `natural` leaves out what was dug
  but cannot restore what was there before; rules are in [the tile format](docs/tile-format.md#water-modes).
- Floodplains on drained flats keep some straight edges. `--floodplain level` removes most of them, but it is not
  better everywhere, so it is not the default.
- The level of `wetness` rests on assumed transmissivities. Its pattern is better founded.
- A store holds the average year of 1981 to 2010. The engine draws other years from records when it runs.
- Windows is not supported.
- Copernicus heights include trees and buildings.
- Outside Britain there is no geology.
- Rivers entering the box carry no water from beyond it, so they come out too small, unless `--context` gives a wider box that holds their catchment.
