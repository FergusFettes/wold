## 9. Under a forest

{{boundary}}

### 9.1 What got worse with today's defaults

Each default replaced an older rule, which is still available as an option. The table shows what got worse with each change:

| Default now | Before | What got worse |
|---|---|---|
| Grass between crowns; floodplain and fen that hold water; the water table kept at or above sea level near the coast (single places only); 2.2 flood days | Bare ground; soil that drains to the stream; 10 flood days (`DRY_GROUND`, canopy `bare`) | Fen winters 0.33 m too dry; three of five floodplains about 0.4 to 0.8 m too wet in winter; beech takes 20 % on clay and sand floodplains; wet woods are thin, 13 to 20 m²/ha |
| Flood days vary with the winter flow of the stream beside the place | They varied with the square's own runoff, which gave dry squares no flood in half their years and 40 to 50 days in one (`--no-flood-river`) | Nothing found: woods change by under 3 percentage points of share and 2 m²/ha. The stream's flow varies with the winters of the whole country, which fit the days counted at 139 gauges better than each basin's own do |
| Year-to-year variation in rain from the Met Office's grid | TerraClimate (`--rain terraclimate`) | Alder in wet woods falls from 15 to 11 % at Wicken, and from 58 to 27 at Swaton with scarce seed; upland beech falls from 34 to 25 |
| Snow melts by degree-days | ForClim's rule (`melt="forclim"`) | Cold basins a little too wet in winter, 1.18 of the measured flow |
| Gusts by the shape of the hill | By altitude (`--wind altitude`) | Three lowland stations 10 to 13 % too calm |
| Topsoil named by the parent material map | Looked up from the rock (`--texture lookup`) | Nothing found; always saying "coarse" still scores better |
| Rivers follow the map's arrows | Rivers follow the terrain (`follow="terrain"`) | River level 0.81 m out on test squares, from 0.73; floodplain on the Thames matches mapped silt at 0.46, from 0.52 |
| Years drawn in runs of five | One by one (`--block 1`) | Nothing measured |

### 9.2 Ground on finer cells

`FineGround` combines a store of fine tiles with a `MapGround` run over the same area. The edges of the area follow whole kilometres, the fine cells divide a kilometre evenly (for example 100, 250 or 500 m), and both stores use the same habitat classes.

The kilometre square runs the water balance and the river routing, and passes its water to the fine cells habitat by habitat. If a fine cell has a habitat that the square lacks, it takes its water from the class nearest in wetness. Crown cover is passed back from the fine cells to the square by habitat and area. Sideways flow of groundwater between fine cells is not calculated (`GAP 30`).

Fine cells can use the climate of each century, adjusted for the difference between their height and the square's, and share the square's departures from year to year. With a moving coast, cells that are in today's store count as water until the sea exposes them. Soil age counts from that moment, and peat needs time to form before the ground can become bog. Land outside today's fine store stays water.

There are two ways to place bog within the square. Fine cells can put the square's bog on its gentlest ground, or use the peat grown in each cell (8.1). Both use the water that the square calculated for open bog.

### 9.3 Using another living model

Nothing above depends on weald. `wold.britain(box)` gives a `MapGround` of any box of Great Britain, in whole kilometres, straight from the published tiles and river lines, with `shore` on.

`LivingGround` is a Python type that sets out what a living model can rely on: `static()`, `forcing(years)`, `accept(year, fields)`, the classes of ground and the grid. `MapGround` and `FineGround` both provide it. A model asks for a block of years, simulates them, and returns crown cover by class. It needs to know nothing else about wold.

`wold.datasets.of_run(ground, fields, years)` names the axes of what `forcing(years)` returned, as an xarray dataset. `scripts/toy_grass.py` is a complete example, a model of grass. The tests check that this interface works, not that the ecology is right.

### 9.4 Saving, resuming and sampling a run

`MapGround.save(path, year)` and `FineGround.save(path, year)` save the state for the first year not yet calculated, after all earlier crown cover has been returned. To resume, create the ground again with the same inputs and settings, call `load(path)`, and ask for the returned year next. The tests check that a resumed run matches an uninterrupted one bit for bit. The state of the living model must be saved separately.

With `yearly_level=True`, `MapGround` supplies the current year's monthly water depths, with `water_depth_years` set to one. The usual output averages the depths over recent years.

`squares` places a chosen set of national squares on a new grid, with `square_m` giving the output cell width. Empty positions are water. Squares that are neighbours in this layout need not be neighbours in reality; river routing still uses the national coordinates.
