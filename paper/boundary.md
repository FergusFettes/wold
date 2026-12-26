## The weald–wold boundary

weald grows trees and wold supplies the ground they grow on. weald never imports wold. The two meet in one
interface, `Ground` (`weald/ground/contract.py`), with three calls:
- `static()`: fields that do not change;
- `forcing(years)`: fields for each year in a range;
- `accept(year, fields)`: what the trees hand back.

There are three couplings. They differ in who owns soil water and whether anything flows back, so they are kept apart.

### A. Tiles: one way, an average year

`TileGround` (`weald/ground/tiles.py`) reads a box from a wold tile store (format `wold-tiles/2`) without importing wold.

- **What wold supplies.** One average year, repeated every year:
  - per cell: elevation, land fraction, soil depth, base status, and monthly temperature, precipitation and potential evapotranspiration (Thornthwaite);
  - per cell and habitat class: site fraction, soil depth, base status and, optionally, wetness;
  - per class, a bundle from the store's manifest: flood days, scour, treeless, wetness.
- **What weald computes itself.** All soil water. From the supplied weather and depth, weald runs its own bucket at 150 mm of available water per metre of soil (`water.AWC_PER_M`). This gives the drought index $\mathrm{AET}/\mathrm{PET}$, the two-layer stores, and degree days above 5.5 °C.
- **Constants weald fixes.** Soil maturity is 1000 years and canopy loss is zero.
- **Nothing goes back.** `accept()` does nothing.

### B. Engine: two way, year by year

`WoldGround` (wold `experiments/switches.py`) wraps wold's engine.

- **What wold owns:** the year's weather, soil water, snow and the water table, which floodplain, fen, bog and coast hold up by rules of their own.
- **Habitat rows.** Each row of the grid is one habitat of one place, so the site fraction is 1. Areas are applied afterwards.
- **Each year, in this order:**
  1. weald asks for `forcing(y)`.
  2. wold draws year $y$'s weather and steps its water for 12 months. The crown cover it uses is the one weald handed over at the end of $y-1$, zero in the first year. wold uses that cover only when its canopy switch is `on` or `grass`, which both mean grass between the crowns, or `bare` (bare ground between them). Runs with trees use `on`. When it is `off`, wold assumes a closed canopy.
  3. wold hands over, per habitat:
     - the drought index as `aet_pet_tm`, and the same values as `moisture`: water drawn over water wanted, in months at or above 5.5 °C;
     - wetness; the month's temperature, precipitation and PET;
     - the coldest and warmest month, and degree days above 5 and 5.5 °C;
     - the July–August mean daily maximum;
     - the fixed soil depth, base status, flood days and scour.
  4. weald does a year: light, growth rates, seed production, mortality (scour and patch reset included), growth, then establishment and soil maturity.
  5. weald hands back crown cover per stand through `accept()`: crown area over stand area, at most 1. wold reads crown cover only.
- **This order needs `chunk=1`.** weald's runner asks for forcing one chunk of years at a time and hands back once per chunk; its default chunk is 10 years. `WoldGround` runs use `chunk=1` (`switches.grow`). With a longer chunk, wold would draw the water for the whole chunk before weald grows any of it, using one cover for all of it.
- **What weald reads and ignores in B.** wold sends the soil-water stores `swc_top` and `swc_sub` as zeros.
  - weald reads them only under the drought indices `supply_pet` or `annual_supply`, or the establishment gate `top_fraction`. None of these is a default, and none may be used in B.
  - Under the default index (`forclim`), weald reads `aet_pet_tm` and never `moisture`. `moisture` is read only by the older `degree_day_drought` driver.
  - Soil maturity is a constant 1000 years and canopy loss is zero.

### C. Map: two way, year by year

`MapGround` (`wold.exchange`) does what B does for every square kilometre of a window of the national store, and all runs over maps, national ones too, stand on it.

- **A cell holds all its habitats**, each with its share of the land, `site_fraction`, and weald grows a stand on each.
- **The order of a year is that of B.** Crowns are handed back every `block` years, one unless told otherwise.
- **Water passes from square to square.** With the national river lines, squares are worked from the hills to the sea in each month, and one square's stream is the next one's supply (wold 5.4). On today's ground with those lines the river has its own level under the bank, and the sea is a floor to the water table (`shore`); in runs through time neither holds unless asked for. In runs through time, squares that the sea backs up take water without limit.
- **What can be added by name:** peat and a sea that change by the century, with the bog as a class of its own; past climate; yearly gusts; sunshine; only one square in every few.
- **Sent as well as in B:** the depth to water by month, averaged over the last years, and nitrogen on bog that grew.

### Who owns what

| Quantity | A (tiles) | B (engine) and C (map) |
|---|---|---|
| weather | wold: one average year | wold: each year |
| soil water, drought index | weald | wold |
| snow, water table | none | wold |
| flood days, scour, wetness | wold (class bundle, fixed) | wold (fixed) |
| soil depth, base status | wold (fixed) | wold (fixed) |
| trees, crown cover | weald | weald, handed to wold each year |
| the year's strongest gust | none | wold, by habitat, sent as `gust`, with the place's 50-year gust as `gust_50`, when a run asks for storms; which trees fall is weald's |
| river level | none | wold, fixed at the water level of bank surveys, under the riverbank only: in B at levels `river` and `limited`; in C on today's ground with river lines (`shore`), and through time only if asked for |
| soil pH and bases, humus, nutrients, a changing river stage | nobody | nobody; wold's chemistry runs alone, with prescribed litter |

weald reads only a static base status. Nothing yet couples soil chemistry to the trees.

**Class values belong to the store.** Flood days, scour and wetness come from the store's manifest, so they can differ between stores.

### The same number in two places

The bucket is coded twice, on purpose, so that weald never imports wold:
- 150 mm of water per metre of soil, a 0.3 m top layer and an open-ground demand of 0.4;
- Thornthwaite PET;
- the ForClim one-layer bucket.

A wold test checks that the two ForClim one-layer buckets agree, in the average year, to a relative $10^{-12}$. Nothing checks the 0.3 m layer, the 0.4 open-ground demand or the PET against each other (a gap).
