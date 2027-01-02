# What wold offers

`import wold` gives everything below; nothing else is promised to stay where it is. A name leaves only after a release in which the old one still works and
warns. Units are SI but for rain and evaporation, mm a month. Maps run (rows, columns) with row 0 in the north, months last; boxes are xmin, ymin, xmax, ymax in metres.

The ground of any box of Great Britain, with nothing cut or downloaded beforehand:

```python
import wold

ground = wold.britain((520_000, 270_000, 540_000, 290_000))    # whole kilometres on the National Grid
fields = ground.forcing(range(1))
```

It reads wold's published data from Hugging Face, only the blocks the box touches, in the release this wold was made with, so that the same wold gives the same ground. `version="main"` is the newest, any tag an
older one. The river lines are fetched once and kept in `~/.cache/wold` (`WOLD_CACHE`). The data are at
[fergusfettes/wold-gb](https://huggingface.co/datasets/fergusfettes/wold-gb). To read a folder that `wold release build` made instead, set `WOLD_DATA` to it.

From a store of your own:

```python
import wold

tile = wold.fetch((575000, 5180000, 585000, 5190000), root="out/first")
places, fields = wold.read_cells("out/first", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]                         # m, (runs, places, habitats, months); nan where a place lacks the habitat
```

Or in one call, from a folder or an address on the web, with every axis named:

```python
water = wold.datasets.average_water("out/first")          # an xarray.Dataset
water.water_depth.sel({"class": "floodplain", "month": 8})
wold.datasets.to_geotiff(water.water_depth, "depth.tif", water.crs)
```

## Tiles

| | |
|---|---|
| `Grid`, `utm_grid` | a box with its cell size and projection; one from longitude and latitude |
| `cut` | writes a store of tiles from raw maps |
| `fetch`, `Tile` | reads a box of a store, on disk or on the web |
| `britain` | `MapGround` of a box of Great Britain, from wold's published data |
| `hub` | those data: `data(version)` finds a release; its `store` is an address that `fetch`, `MapGround` and `datasets` take, its `rivers` a file on this machine |
| `load_manifest` | what a store says of itself. The format is in [tile-format.md](tile-format.md) |

| `datasets` | `tiles`: a box of a store as an xarray dataset. `average_water`: its water in the store's average year. `of_run`: what `MapGround` or `FineGround` gave. `of_tile`: what `fetch` gave. `to_geotiff`: one field for a map program |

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
| `held_up` | the share of a place's ground whose winter rain is held up by its subsoil, off bogs and floodplains; tells what holds rain up, not wet winters; low on average in England and Wales |
| `squares`, `Squares` | cells under 1 km worked as the square kilometres they lie in, and the water laid back on them. Run them no other way: ground water does not pass between cells |
| `runoff` | what a year's rain leaves over, mm |
| `drawn_days` | days drawn within known months: temperature and rain of each day, from a month's mean and sum, which both stay. Wetter months have more wet days, wet days come together, and the heaviest rain falls within spells. All places given in one call share one run of weather |
| `Record`, `Weather`, `draw` | recorded weather; years dealt from it; which years are dealt |
| `DRY_GROUND` | options of `Engine` that let all low ground drain, as before 23 December 2026 |
| `VALUE` | each number of the engine, by name. `wold provenance` lists them with their sources |
| `GAUGED_FLOOD_DAYS` | days a year a floodplain is under water |

## Ground for a forest, through time

| | |
|---|---|
| `MapGround` | a window of a national store as weald's ground, meeting the trees every so many years |
| `FineGround` | the same for a small window on cells finer than 1 km: water by the square, height, shore, soil and bog by the cell |
| `LivingGround` | what a living model may ask of either, as a type: below |
| `Dealt`, `aged` | recorded years laid on an average climate; that average, century by century. Evaporation is worked from sun, wind, damp and warmth; `evaporation="warmth"` has it from warmth alone, as before 31 December 2026, and as every store outside Britain needs. Peat grown through time was grown on warmth, since on the sun it spreads too far. To run it, ask for both, `aged(..., peat_evaporation="warmth")`, and give `MapGround(..., peat_evaporation="own")`: bogs then keep their own, and all else, fens too, goes by the weather |
| `Grown` | peat and sea that change with the centuries, from the files of `wold peat` |

Both have `pet_form`, which weald asks for before it uses its drought line: `"runs"` where evaporation is worked from warmth, `"sun"` where it is worked from sun, wind and damp, each on
which that line was fitted, and `None` where the weather does not say (`evaporation` on a weather of your own).

Options after the box are given by name. By place they still work, with a warning.

`MapGround` of today's ground with `rivers` holds the water under a bank at the river's level, and lets no water table fall below the sea where the tide comes (`shore`). This is the default since
26 December 2026; `shore=False` is as before, and settings kept from an older run still give that run. Without `rivers` it cannot be had, and the first year worked warns.

With `rivers`, today's mapped bog keeps the water of open bog whatever stands on it, and what any bog sheds, mapped or grown, goes to its stream (`bog_water`). `bog_water=False` is as before, and settings kept from an
older run still give that run. Without `rivers` trees meet mapped bog as dry ground. What a tree does to a bog's water is not told.

With `rivers`, `river_floods=True` gives bank and floodplain the flood days of the largest river in their square, from the bare chalk, runoff and floodplain of its whole basin, in place of one number for every river. Off by
default. Squares whose river drains under 10 km² keep that number. The extra class field `flood_days_apr_sep` gives mean days per year in April to September. It takes 11% of annual days even on small rivers. Permanent water gets all 183 days. The fixed share badly understates some long floods (`experiments/summer_floods.yaml`).

### A model of your own

Anything that grows can stand on this ground: ask for some years, live through them, hand back how much of each kind of ground is under leaves. The next years' water is worked under that.

```python
def live(ground: wold.LivingGround, years: int):
    for start in range(0, years, ground.block):
        block = range(start, min(start + ground.block, years))
        fields = ground.forcing(block)                       # years first
        for i, year in enumerate(block):
            cover = grow(fields, i)                          # yours: (rows, columns, classes), 0 to 1
            ground.accept(year, {"crown_cover": cover})
```

`scripts/toy_grass.py` is a whole one. `accept` takes `crown_cover` and reads nothing else. `forcing` gives, each with years and then (rows, columns) first:

| | then | |
|---|---|---|
| `tas`, `pr`, `pet` | months | degC, mm, mm |
| `t_cold`, `t_warm`, `gdd5`, `gdd55` | | coldest and warmest month, degC; degree-days over 5 and 5.5 degC |
| `aet_pet_tm`, `wetness` | classes | water drawn over water wanted, 1 for no drought; share of the soil that is saturated |
| `moisture` | | `aet_pet_tm`, the mean over the ground |
| `water_depth` | classes, months | m below the surface, the mean of the last ten years |
| `site_fraction`, `soil_depth`, `base_status`, `flood_days`, `scour` | classes | the ground, which changes by the century if at all. `slow=False` leaves these out |
| `soil_maturity`, `canopy_loss` | | |
| `gust`, `gust_50`, `rsds`, `rsds_month`, `n_avail`, `sweet_share` | | only where asked for: `storms`, `sunshine`, `grown`, `sweet` |
| `snow_days`, `snow_bare` | classes, months | only under daily snow rules (`snow="drifts"`, `"drifts_wet"`, `"drifts_bursts"`, `"drifts_spells"`, `"drifts_joined"`, `"drifts_drawn"`): exposed snow-covered days and mean exposed snow water equivalent on covered days, mm |

For daily rain in the snow calculation, `snow="drifts_spells"` gives wet days exponential weights and repeats yesterday’s wetness rank half the time within a month. This option was fitted on MIDAS build stations. With `"drifts_joined"` the same chance of repeating applies across month ends too. The earlier `"drifts_bursts"` uses more variable gamma weights and repeats the rank a quarter of the time. With `"drifts_drawn"` each place has wet days by its own month's rain, as `drawn_days` gives them. All four preserve monthly rain and mean temperature. Snow cover and melt can change.

With daily snow and `hill_lift`, `Engine(snow_excess_wind=True)` lets terrain change only the wind above the threshold for drifting. Under this option no snow moves into hollows at or below 200 m. The usual rule lets a ridge start drifting lower down.

## Rivers, storms, ways

| | |
|---|---|
| `rivers` | the river lines of the country, which `MapGround` takes as `rivers`: `Network.load`, `width`, `depth`, `speed` |
| `storm` | `fifty_year_gust` of a place, `rarity` of each year's worst storm, `gust` of that year there |
| `gates` | where ways over land narrow: `gait`, `spread`, `traffic`, `gates` |

## Settings

| | |
|---|---|
| `settings` | `settings.NAMED`: quick, standard and full, how finely a national run is worked; `settings.PROFILES`: release and integration, the ground rules a run is made with; `save` and `read` for settings on file; `mark` for what a file or array holds |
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

### Warmer weather for mapped ground with `Warmed`

Pass `weather=wold.Warmed(drivers, degrees)` to `MapGround` for a building
run on today's ground. Use zero degrees for its control. Both use FAO-56
and give weald `pet_form="sun"`. Use the matching `sun` drought slopes.
The driver function takes the year and national row and column arrays.
Return these fields for the requested cells, before warming.

| Shape | Fields and units |
|---|---|
| (cells, 12) | `tas` mean °C, `pr` mm/month, `dtr` daily temperature range K, `sun` bright hours/day, `damp` vapour pressure kPa, `wind` m/s at 10 m |
| (cells,) | `lat` degrees north, `elevation` metres |

The usual store alone lacks these drivers. Use the same years for each
temperature. Rain, sunshine, wind and daily range stay fixed. Relative
humidity at mean temperature stays fixed unless you pass
`humidity="vapour_pressure"` to hold vapour pressure fixed instead.
This is a sensitivity experiment. It supplies no separate weather for
peat grown on Thornthwaite.

For an average year on a British store, use the same monthly fields for
the water engine and the tree drought calculation.

```python
tile = wold.fetch(bounds, "open", store)
year = wold.Warmed.monthly(tile, raw, degrees=2, rain=0.8)
```

This returns `tas`, `pr` and `pet` in tile shape, with months last. Use
`drought_slopes="sun"` in weald. The control is zero degrees and a rain
multiplier of one. Read `pet_sun` for that control. The tile's plain
`pet` is Thornthwaite. Changing the control changes drought even at zero
degrees.

Supply the original HadUK-Grid 1981–2010 monthly averages for temperature
(mean, minimum and maximum), sun, vapour pressure and wind through `raw`.
Land beyond those grids also needs OS Terrain 50 for the height correction.
The calculation checks FAO-56 against stored demand on land before applying
the temperature change. It keeps the store's temperature and rain for the
water balance, including any gap fills. Where temperatures were filled,
the store can differ from the HadUK temperature used for demand.
The rain multiplier leaves air humidity unchanged. This gives the average
year only. Annual departures
and filling gaps off land remain the caller's responsibility.

To repeat that average year through mapped water and tree forcing, use
the same store and bounds for the tile and ground. A smaller window
inside the tile also works.

```python
weather = wold.Warmed.average(tile, raw, degrees=2, rain=0.8)
ground = wold.MapGround(store, bounds, weather=weather)
```

The weather records degrees, rain multiplier, humidity rule and a mark of
the monthly fields and their position. Supply the same weather when
reopening a run. Each year starts with the previous year's water stores.
