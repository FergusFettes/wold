# From nothing to a first picture

Needs [uv](https://docs.astral.sh/uv/) on macOS or Linux. From a clone of the repository:

```sh
uv sync
uv run wold cut --crs EPSG:32632 --bbox 575000 5180000 585000 5190000 --res 500 --habitats mosaic --use water= --out out/first
uv run --with matplotlib python scripts/picture.py out/first out/first.png
```

The second line takes a few minutes, for it fetches about 80 MB of terrain and climate for ten kilometres round Davos, and cuts it; the third draws its heights, its habitats, and how deep the water lies month by month.
`--use water=` leaves lakes out, whose file is large.

## A piece of Britain

```sh
uv run wold raw britain          # 2.8 GB, most of it Ordnance Survey's rivers and lakes
uv run wold cut --bbox 480000 418000 490000 428000 --res 500 --habitats mosaic --use climate=chelsa_v21 --out out/humber
uv run --with matplotlib python scripts/picture.py out/humber out/humber.png
```

The BGS geology comes page by page from a slow server and can take twenty minutes. `wold raw` alone lists every map, how large it is, and how it is had. Those it cannot fetch are had by hand, with the reason beside them. Leave out `--use climate=chelsa_v21` once HadUK-Grid is
there, which is the better climate for Britain and needs a free account at CEDA. Raw maps may also lie elsewhere: `export WOLD_RAW_PATH=/one/folder:/another`.

Next: [what a program may use](public.md), [how wold is built](architecture.md), [the tile format](tile-format.md).
