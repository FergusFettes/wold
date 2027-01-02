# Fields for a model of settlements

Which of wold's maps serve land, travel, fertility, waterways and harbours, in what units and cells, how gaps are marked, and what wold does not have.
Shapes and units of every field are in [tile-format.md](tile-format.md), the calls in [public.md](public.md).

## Where it is

| | Cells | How it is read |
|---|---|---|
| National store, Great Britain, 0 to 660 km E, 0 to 1,230 km N | 1 km | `wold.fetch(box, "open", root)`; `out/gb-current.txt` names the usual one. Read that file, never a folder by name |
| A box on finer cells | 100, 200, 250 or 500 m on OS Terrain 50; 25 or 50 m on the same heights smoothed, which adds no detail | `wold cut` |
| Rivers | lines of 50 m pixels, 2.8 million of them | `wold.rivers.Network.load(file)`; `out/rivers/current.txt` names the usual one |
| Land, sea and bog by century | 1 km; Arran and 30 km about Rannoch at 100 m | `wold.MapGround`, `wold.FineGround` |

British National Grid (EPSG:27700), metres, row 0 in the north. Months run January to December. Everything is today's ground but for water: reservoirs and dug channels are out.

## What serves what

**P** marks a value that comes from a rule and not from a measurement.

| For | Field | Units | What to know |
|---|---|---|---|
| **Land** | `land_fraction` | 0-1 | land where >= 0.5. 20,474 squares hold land and sea both |
| | `elevation`, `slope`, `aspect` | m, deg, deg | `slope` is the mean of the 50 m ground, not the slope between cells |
| | `open_water_fraction` | 0-1 | lakes and wide rivers |
| | `site_fraction[class]` P | 0-1 | water, riverbank, floodplain, valley floor, lower, middle and upper slope, steep; they add up to 1 |
| | `height_over_stream[class]` P | m | how far a habitat stands above its stream: what is dry and near water |
| | `hill_lift[class]` P | 1 | how far ground stands into the wind; `storm.fifty_year_gust` makes m/s of it. No shelter: glens come out too windy |
| **Travel** | `elevation`, `slope`; `site_fraction` steep, floodplain, water | | take cells of 100 m or less. A 1 km mean hides passes and fords |
| | `wetness[class]` P | 0-1 | saturated share of the soil, the year's mean. For wet ground by the month run `Engine`: `water_depth`, m |
| | river `width`, `depth(at="riffle")`, `speed`, each by month | m, m, m/s | depth over the shallows is what a ford meets. Two sites in five come within 1.5 times of the measured depth |
| | `wold.gates.gates` | | passes, fords and narrows, **from a cost per metre that you bring**. wold has no speeds of walking, carts or beasts |
| **Fertility** | `base_status` P | 0-1 | sour to limy, looked up on rock and drift. Not a pH |
| | `texture_first`, `texture_coarsest`, `clay_named` | enum | topsoil by parent material, one name a square |
| | `depth_class` | enum | how deep it can be dug, BGS. `soil_depth` P is a rule on slope alone: thin chalk soils are missing from it |
| | `drift_unit`, `rock_unit` | enum | alluvium, brickearth, till, peat, sand |
| | `tas`, `pr`, `pet`, `rsds` by month | degC, mm, mm, MJ/m2/day | means of 1981 to 2010. `pet_hargreaves` for grass or a crop, `pet` for the tree models. `pet` is too even from south to north |
| | flood days | days a year | one number a habitat: 2.2 on every floodplain. `MapGround(river_floods=True)` gives each river its own |
| **Waterways** | `Network`: `cell`, `down`, `area_km2`, `flow` (12 months) | , , km2, m3/s | from 1 km2 of drained land. `down` is the pixel below, -1 at the sea |
| | `z`, `slope`, `width`, `depth`, `speed` | m, rise over run, m, m, m/s | the river as nature leaves it: no weirs, locks, canals or towpaths, and no tide |
| **Harbours** | `land_fraction` between 0 and 1 | | tidal water counts as not land |
| | tidal water, 50 m or finer | true or false | `wold.ADAPTERS["water"]["os_vmd"](raw, grid)["tidal"]`: high-water shape of estuaries and creeks |
| | river mouths | | `Network` pixels with `down == -1`: 4,397 of them, with flow and width |
| | sea's level and tide by thousand years | m | `wold.history.sea.levels`: where a river meets the sea, from mean sea level and the spring tide. Coarse |
| | shore by century | | `wold.history.coast`, on GEBCO's sea floor of about 450 m: a coastline, not a chart |

## No data

- **NaN is "not known".** The manifest gives, for each field, how many land squares lack it (`land_cells_missing`).
- Whole numbers that stand for names (`enum`) are held as floats, so that they can be NaN. **0 is a name too**: `unknown` for rock and texture, `none_mapped` for drift.
- **Sea is `land_fraction` 0, and there other fields still hold numbers.** Climate runs on over the sea, `open_water_fraction` is 0, and `site_fraction` says water. Mask by `land_fraction` first.
- **Man, Ireland and France are outside the map.** Stores before the one that marks them give them `land_fraction` 0, as sea. Do not sail there.
- On land, 25 squares lack rock, 64 lack texture (all of Scilly and Foula among them), 39 have no aspect, being flat.
- A square without a habitat (`site_fraction` 0) carries the square's mean in that habitat's other fields.

## What wold does not have

- **Woods, crops, grass, land cover, yields, grazing.** A tree model grows woods on wold's ground; nothing grows food.
- **Nitrogen, phosphorus, organic matter and pH as maps.** `chemistry` works out acidity for single places.
- **People and what they made:** roads, tracks, bridges, fields, drains, towns, ownership, archaeology. Reservoirs, drained fens and peat cuttings show in today's ground all the same.
- **Paths and speeds** over land or water, and what a load weighs or costs.
- **The sea as a road:** depth close inshore, rocks, shelter, waves, currents, tide by the hour, ice. No list of harbours.
- **Springs and wells.** The water table is a mean for a habitat, and fails against measured wells.
- **Useful stone, ore, clay, salt, flint, peat for fuel**, beyond the kind of rock and drift.
- **Ireland, Man, the Channel Islands.**
- **Harvest weather by the day.** Weather comes by month, for the recorded years 1950 to 2025.

## Licence

The national store may be passed on under CC BY 4.0 with the credits in its `LICENCE.md`; restate them in anything made from it. The river lines may go too, under CC BY 4.0 with their credits: `wold release build` writes their page. They are made from Ordnance Survey, BGS and HadUK-Grid maps, with rules fitted to the River Habitat Survey, all under the Open Government Licence. Ask before passing on the runs through time.
