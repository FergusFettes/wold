# wold

Turns open maps into ground that a simulated living world can stand on: tiles of terrain, habitats and climate for a box of land; soil water, bogs, fens, rivers and storms through the year;
and peat, sea and climate through the last 11,700 years. It is made for Britain at 1 km. Elsewhere it cuts tiles too, without geology.
It was made as the ground under weald, a forest model that some pages name; wold runs without it.

Combines OS Terrain 50, OS Open Rivers, OS VectorMap District, BGS Geology 625k, BGS Soil Parent Material, HadUK-Grid, CHELSA, and PALTIDE into CC BY 4.0 Cloud-Optimised GeoTIFFs (British National Grid, EPSG:27700), `xarray` datasets, and national river lines for hydrology, forestry, woodland ecology, peatland, and landscape modelling. Pre-cut Great Britain data live on Hugging Face at [fergusfettes/wold-gb](https://huggingface.co/datasets/fergusfettes/wold-gb).

![Habitat shares of Great Britain at 1 km](https://raw.githubusercontent.com/FergusFettes/wold/main/paper/figures/habitats.png)

**How far to trust it.** In the frozen evaluation, of 25 checks against measurements 11 pass, one passes in part and 13 fail. How much water rivers carry and where they run, the height of land, and most of the weather hold. The width and depth of rivers, water in the soil, wet ground and what soil is made of do not.
**[The methods report](https://github.com/FergusFettes/wold/blob/main/paper/methods.md)** tells every rule, every score, what was tried and dropped, and what is not known; [the gaps](https://github.com/FergusFettes/wold/blob/main/paper/gaps.md) are listed by number. See [how to rebuild the report and PDF](https://github.com/FergusFettes/wold/blob/main/paper/README.md). It has not been reviewed outside the project.

[Two hills, the same water](docs/hillslope.md) is a small groundwater experiment you can run offline.
[What does a hill have to remember?](experiments/groundwater/README.md) collects 25 experiments on drainage, rain, roots, peat and what a well can tell us.

**A question for later.** Do the trees surviving in western Scotland require once-connected woods, or could scattered refuges, recolonisation or planting explain them?

## Start

```sh
uv add wold-ground   # or: pip install wold-ground; in Python it is `import wold`
```

Stream any box of Great Britain straight from [fergusfettes/wold-gb](https://huggingface.co/datasets/fergusfettes/wold-gb) — no raw maps, no CEDA account, and only the blocks your box touches are read:

```python
import wold

ground = wold.britain((240_000, 740_000, 260_000, 760_000))   # 20 km around Rannoch (EPSG:27700)
year = ground.forcing(range(1))                              # monthly water depth, drought index, wetness, climate
ds = wold.datasets.of_run(ground, year, range(1))            # xarray.Dataset
wold.datasets.to_geotiff(ds.water_depth.isel(year=0), "rannoch_water.tif", ds.crs)
```

**Open in QGIS (no Python; works on Windows, macOS and Linux):** every `.tif` block in [fergusfettes/wold-gb](https://huggingface.co/datasets/fergusfettes/wold-gb) is a Cloud-Optimised GeoTIFF. In QGIS, open `Layer → Add Layer → Add Raster Layer → Protocol: HTTP(S)` and paste the raw file URL of any block.

To cut your own tiles or work on wold itself, it needs [uv](https://docs.astral.sh/uv/) and Python 3.12 on macOS or Linux (the Python package does not support Windows). From a clone:

```sh
git clone https://github.com/FergusFettes/wold && cd wold
uv sync
uv run pytest        # made-up data, no downloads; a few minutes
```

The [synthetic catchment example](https://github.com/FergusFettes/wold/blob/main/examples/README.md) runs from terrain and weather to tiles and a monthly water plot using generated inputs.

**[From nothing to a first picture](https://github.com/FergusFettes/wold/blob/main/docs/first-picture.md)** takes three commands and no files prepared by hand. Then, from Python:

```python
import wold
tile = wold.fetch((575000, 5180000, 585000, 5190000), profile="open", root="out/first")
tile.fields["elevation"], tile.classes, tile.manifest["licence"]
```

| | |
|---|---|
| What a program may lean on | [docs/public.md](https://github.com/FergusFettes/wold/blob/main/docs/public.md) |
| What is in a tile | [docs/tile-format.md](https://github.com/FergusFettes/wold/blob/main/docs/tile-format.md) |
| What serves a model of settlements | [docs/settlements.md](https://github.com/FergusFettes/wold/blob/main/docs/settlements.md) |
| How it is built, and how it is kept | [docs/architecture.md](https://github.com/FergusFettes/wold/blob/main/docs/architecture.md), [docs/house-style.md](https://github.com/FergusFettes/wold/blob/main/docs/house-style.md) |
| Each rule's source | `src/wold/provenance/records.yaml` |
| Data sets, licences and checksums | `src/wold/sources/registry.yaml` |
| Experiments the report cites: forecast, marks and result | `experiments/*.yaml`, with the script of the same name |

The notes of experiments name who asked or judged by role: orch orders the work, wold-maps holds the maps, wold-engine the water, the reviewer reads the work of both, and the librarian reads sources and keeps the test places shut.

**Some checks run from a clone, some need more.** `uv run wold cards --build --no-save` runs what it can on the building half of the data, and prints NOT RUN with the reason for the rest: those need raw maps,
the river lines, or measurements that may not be passed on, such as the National River Flow Archive's. The scores of the frozen evaluation are in `checks/freeze.yaml`. Leave test and sealed places shut: [CONTRIBUTING.md](CONTRIBUTING.md) says why.

## Cutting tiles

```sh
export WOLD_RAW_PATH=/path/to/raw   # more folders of raw maps, colon separated, only read

uv run wold raw                      # each map, whether it is here, and how it is had
uv run wold raw britain              # fetches what a British cut needs and may be fetched
uv run wold cut --bbox 480000 418000 490000 428000 --res 500 --habitats mosaic --use climate=chelsa_v21 --out out/humber
uv run wold cut --bbox 0 0 660000 1230000 --res 1000 --habitats mosaic --water wild --split out/scratch --out out/britain
```

HadUK-Grid, the better climate for Britain, needs a free account; with it, leave out `--use climate=chelsa_v21`. Downloads go to `data/raw/` and are checked on use.

## Citing, helping

[CITATION.cff](CITATION.cff) says how to cite wold. [CONTRIBUTING.md](CONTRIBUTING.md) says how to help; known faults and plans are in the [issues](https://github.com/FergusFettes/wold/issues).

## Licences

The code is under [Apache 2.0](https://github.com/FergusFettes/wold/blob/main/LICENSE). It does not cover `checks/data/peat_map.npz`, which comes from peat maps of Natural England, NatureScot and the Welsh Government under the Open Government Licence v3.0 (credits in `checks/c2_2_peat_map.py`). Nor does it cover the tiles: each store carries its own terms and credits in its `LICENCE.md`, which follow from the data it was cut from.

**A profile limits the inputs; it is not the output licence.** `open` allows open, attribution and share-alike sources. `noncommercial` swaps share-alike for
non-commercial. `everything` allows any one of them. No profile lets share-alike meet a non-commercial source, or
two different share-alike licences meet, in one output. The output licence follows from the sources a cut really
used, so the same cut under two profiles can carry the same licence. Each build works it out and writes `LICENCE.md`.

**Stores** are cloud-optimised GeoTIFFs, one file per block and field group, plus a manifest:
[docs/tile-format.md](https://github.com/FergusFettes/wold/blob/main/docs/tile-format.md). GeoTIFF was chosen over sharded Zarr because any GIS opens it, range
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
  but cannot restore what was there before; rules are in [the tile format](https://github.com/FergusFettes/wold/blob/main/docs/tile-format.md#water-modes).
- Floodplains on drained flats keep some straight edges. `--floodplain level` removes most of them, but it is not
  better everywhere, so it is not the default.
- The level of `wetness` rests on assumed transmissivities. Its pattern is better founded.
- A store holds the average year of 1981 to 2010. The engine draws other years from records when it runs.
- Windows is not supported by the Python package (the hosted Cloud-Optimised GeoTIFFs on Hugging Face open in QGIS and GDAL on Windows, macOS and Linux).
- Copernicus heights include trees and buildings.
- Outside Britain there is no geology.
- Rivers entering the box carry no water from beyond it, so they come out too small, unless `--context` gives a wider box that holds their catchment.
