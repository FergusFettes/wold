# wold

Cuts ground tiles for any bounding box from open geodata, and says which habitats each cell holds. It is the
ground package for weald, a forest model, which never imports it.

## Install

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 on macOS or Linux (file locking uses `fcntl`).

```sh
git clone git@github.com:FergusFettes/wold.git && cd wold
uv sync
uv run pytest                      # made-up data, no downloads
```

To use it in another project: `uv add git+ssh://git@github.com/FergusFettes/wold`.

A first cut that needs no files prepared by hand. It downloads about 80 MB of terrain and climate for a box near Davos:

```sh
uv run wold cut --crs EPSG:32632 --bbox 575000 5180000 585000 5190000 --res 500 --habitats mosaic \
    --use water= --out out/first     # water= leaves out lakes, whose file has to be fetched by hand
```

```python
import wold
tile = wold.fetch((575000, 5180000, 585000, 5190000), profile="open", root="out/first")
tile.fields["elevation"], tile.classes, tile.manifest["licence"]
```

**Engine.** `wold.engine` steps soil water, snow and a water table by the month, and soil acidity by the year, on cells of a store.
It is described, with its gaps, in [paper/methods.md](paper/methods.md). `wold provenance DIR` writes tables of every rule and number with its source.

## Use

Cuts of Britain need raw files prepared by hand, below. weald's own check on a tile runs if weald is there:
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

**Sources.** `src/wold/sources/registry.yaml` holds a citation, licence class and checksums per dataset. Raw files
are checked on use. Downloads go to `data/raw/` and their checksums to `data/raw.lock.yaml`. HadUK-Grid, OS
Terrain 50, OS VectorMap, BGS and HydroLAKES are read from local copies and never downloaded.

**Licences.** The code is under [Apache 2.0](LICENSE). That does not cover the tiles: each store carries its own terms and
credits in its `LICENCE.md`, which follow from the data it was cut from.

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
- Climate is the 1981-2010 average year.
- Windows is not supported.
- Copernicus heights include trees and buildings.
- Outside Britain there is no geology.
- Rivers entering the box carry no water from beyond it, so they come out too small, unless `--context` gives a wider box that holds their catchment.

Design: [docs/architecture/index.html](docs/architecture/index.html), where the package is still called geo.
