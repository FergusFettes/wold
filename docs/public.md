# What wold offers

`import wold` gives everything below; nothing else is promised to stay where it is. A name leaves only after a release in which the old one still works and
warns. Units are SI but for rain and evaporation, mm a month. Maps run (rows, columns) with row 0 in the north, months last; boxes are xmin, ymin, xmax, ymax in metres.

```python
import wold

tile = wold.fetch((575000, 5180000, 585000, 5190000), root="out/first")
places, fields = wold.read_cells("out/first", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]                         # m, (runs, places, habitats, months); nan where a place lacks the habitat
```

## Tiles

| | |
|---|---|
| `Grid`, `utm_grid` | a box with its cell size and projection; one from longitude and latitude |
| `cut` | writes a store of tiles from raw maps |
| `fetch`, `Tile` | reads a box of a store, on disk or on the web |
| `load_manifest` | what a store says of itself. The format is in [tile-format.md](tile-format.md) |

## Raw maps

| | |
|---|---|
| `Raw` | the folders where raw files lie, and the fetching of those that may be fetched |
| `MissingRaw`, `LicenceError` | a file is not here; the licences asked for do not go together |
| `ADAPTERS` | the reader of each raw map, by variable and source. `ADAPTERS["water"]["os_vmd"](raw, grid)["tidal"]` is where the tide comes, `ADAPTERS["elevation"]["os_terrain50"](raw, grid)` heights |
| `plan_sources`, `climate_fields` | which sources a region uses; monthly climate from them |
| `haduk_rain`, `terraclimate` | recorded months of one place |
| `dug`, `os_tile` | which mapped rivers people dug; the name of a 20 km map square |

## Water

| | |
|---|---|
| `Places`, `read_cells` | the ground of the places to be worked; read from cells of a store |
| `Engine` | soil water, snow and the water table by the month |
| `limits` | how much each place's stream can give it |
| `held_up` | the share of a place's ground whose winter rain is held up by a tight subsoil, off bogs and floodplains; tells tight ground, not wet winters; low on average in England and Wales |
| `likely_gleyed`, `GleyRanks` | **an experiment:** the share of a place's ground that is likely gleyed, by tight ground and by winter rain over slope. It fell short of its own mark and misses many wet soils; it changes no water. Needs `GleyRanks`, made once from a national store; none comes with wold |
| `squares`, `Squares` | cells under 1 km worked as the square kilometres they lie in, and the water laid back on them. Run them no other way: ground water does not pass between cells |
| `runoff` | what a year's rain leaves over, mm |
| `Record`, `Weather`, `draw` | recorded weather; years dealt from it; which years are dealt |
| `DRY_GROUND` | options of `Engine` that let all low ground drain, as before 23 December 2026 |
| `VALUE` | each number of the engine, by name. `wold provenance` lists them with their sources |
| `GAUGED_FLOOD_DAYS` | days a year a floodplain is under water |

## Ground for a forest, through time

| | |
|---|---|
| `MapGround` | a window of a national store as weald's ground, meeting the trees every so many years |
| `FineGround` | the same for a small window on cells finer than 1 km: water by the square, height, shore, soil and bog by the cell |
| `Dealt`, `aged` | recorded years laid on an average climate; that average, century by century |
| `Grown` | peat and sea that change with the centuries, from the files of `wold peat` |

## Rivers, storms, ways

| | |
|---|---|
| `rivers` | the river lines of the country: `Network.load`, `width`, `depth`, `speed` |
| `storm` | `fifty_year_gust` of a place, `rarity` of each year's worst storm, `gust` of that year there |
| `gates` | where ways over land narrow: `gait`, `spread`, `traffic`, `gates` |

## Settings

| | |
|---|---|
| `settings` | `settings.NAMED`: quick, standard and full, how finely a national run is worked; `save` and `read` for settings on file; `mark` for what a file or array holds |
| `recut` | cut a store again as its manifest says it was cut, and hear what differs. Also `wold recut STORE --out NEW` |

`Engine.settings()` is plain values: `Engine(places, **settings)` is the same engine. `MapGround.settings()` holds the options and a mark of each thing the run was handed:

```python
wold.settings.save("run.json", ground.settings())
ground = wold.MapGround.again(wold.settings.read("run.json"), weather=weather, grown=grown)  # an error if they are not what the run had
```

## Moved

| was | is |
|---|---|
| `wold.sources.ground._tile20` | `wold.os_tile`. The old name works, with a warning |
