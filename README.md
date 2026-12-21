# wold

Cuts ground tiles for any bounding box from open geodata, and says which habitats each cell holds. It is the
ground package for [weald](../weald), which never imports it.

```sh
export WOLD_RAW_PATH=~/worldtree/personal/sim/data/raw   # extra read-only raw directories, colon separated

uv run wold sources
uv run wold cut --bbox 360000 255000 600000 530000 --res 1000 --habitats mosaic --out out/humber-1km
uv run wold cut --crs lonlat --bbox 9.6 46.6 10.2 47.0 --res 1000 --habitats mosaic --out out/davos-1km
uv run wold cut --bbox 480000 418000 490000 428000 --res 1000 --habitats mosaic --terrain ea_lidar \
    --context 360000 255000 600000 530000 --out out/squares/humber
uv run pytest
```

```python
tile = wold.fetch((480000, 418000, 490000, 428000), profile="open", root="out/humber-1km")
```

**Sources.** `src/wold/sources/registry.yaml` holds a citation, licence class and checksums per dataset. Raw files
are checked on use. Downloads go to `data/raw/` and their checksums to `data/raw.lock.yaml`. HadUK-Grid, OS
Terrain 50, OS VectorMap, BGS and HydroLAKES are read from local copies and never downloaded.

**Profiles.** `open` allows open, attribution and share-alike sources. `noncommercial` swaps share-alike for
non-commercial. `everything` allows any one of them. No profile lets share-alike meet a non-commercial source, or
two different share-alike licences meet, in one output. Each build writes `LICENCE.md`.

**Stores** are cloud-optimised GeoTIFFs, one file per block and field group, plus a manifest:
[docs/tile-format.md](docs/tile-format.md). GeoTIFF was chosen over sharded Zarr because any GIS opens it, range
reads work over plain HTTP, and Britain at 1 km is under 100 files. The cost is one dtype per file.

**Habitats.** Eight classes: water, riverbank, floodplain, valley floor, lower, mid and upper slope, steep ground.
`mosaic` keeps all their shares; `tile` gives each cell its largest class. Thresholds and their sources are in
`habitat.PARAMS`. The riverbank strip is one channel width each side, 5 to 30 m, along channels draining 1 km² or
more. **That rule is a prior**; only the channel width has a source (Hey and Thorne 1986).

Known limits:

- Water, drains and reservoirs are the present-day map. Drainage ditches count as rivers and get a riverbank.
- Climate is the 1981-2010 average year.
- Copernicus heights include trees and buildings.
- Outside Britain there is no geology, and rivers entering the box carry no water from beyond it.

Design: [docs/architecture/index.html](docs/architecture/index.html), where the package is still called geo.
