## 9. Under a forest

{{boundary}}

### 9.1 What today's defaults cost

Each default replaced a rule that is still there by name. What got worse with it:

| Default | Before | Worse since |
|---|---|---|
| Grass between crowns; floodplain and fen that hold water; the sea's level as a floor (single places only); 2.2 flood days | Bare ground; soil that drains to the stream; 10 flood days (`DRY_GROUND`, canopy `bare`) | Fen winters 0.33 m too dry; three of five floodplains 0.35 to 0.55 m too wet in winter; beech takes 20 % on clay and sand floodplains; wet woods thin, 13 to 20 m²/ha |
| Flood days by the winters of the stream beside the place | By the square's own runoff, which gave dry squares no flood in half their years and 40 to 50 days in one (`--no-flood-river`) | None found: woods change by under 3 points of share and 2 m²/ha. The stream swings with the whole country's winters, which fit the days counted at 139 gauges better than each basin's own do |
| Rain's swing by the Met Office's grid | TerraClimate (`--rain terraclimate`) | Alder in wet woods, 15 to 11 % at Wicken, 58 to 27 at Swaton with scarce seed; upland beech 34 to 25 |
| Snow melts by degree-days | ForClim's rule (`melt="forclim"`) | Cold basins a little too wet in winter, 1.18 of the flow seen |
| Gusts by the hill's shape | By altitude (`--wind altitude`) | Three lowland stations 10 to 13 % too calm |
| Topsoil named by the parent material map | Lookup by rock (`--texture lookup`) | None found; always saying coarse still scores better |
| Rivers follow the map's arrows | The terrain (`follow="terrain"`) | River level 0.81 m out on squares held back, from 0.73; floodplain on the Thames matches mapped silt at 0.46, from 0.52 |
| Years dealt in runs of five | One by one (`--block 1`) | None measured |

### 9.2 Ground on finer cells

`FineGround` joins a fine tile store to a `MapGround` run over the same window. The bounds follow whole kilometres, the fine cells divide a kilometre (for example 100, 250 or 500 m), and both stores use the same habitat classes. The square runs the water balance and river routing. Its water is passed to the fine cells by habitat. If a fine cell has a habitat absent from the square, it takes water from the nearest class in order of wetness. Crown cover comes back from the fine cells to the square by habitat and area. Lateral groundwater flow between fine cells is outside this calculation (`GAP 30`).

Fine cells can use century climate adjusted for their elevation difference from the square and share its year-to-year weather departures. With a moving coast, cells in today's store are water until exposed. Soil maturity counts from exposure, and peat has time to form before the ground can become bog. Land outside today's fine store stays water. Fine cells can carry a square's bog down onto its gentlest ground, or take their own bog from cell-grown peat (8.1). These are two ways to place bog within the square. Both use the square's open-bog water.

### 9.3 Any living model

Nothing above asks for weald. `wold.britain(box)` gives a `MapGround` of any box of Great Britain, in whole kilometres, straight from the published tiles and river lines, with `shore` on. `LivingGround` is the contract as a Python type: `static()`, `forcing(years)`, `accept(year, fields)`, the classes of ground and the grid. `MapGround` and `FineGround` both meet it. A model asks for a block of years, lives through them, and hands back crown cover by class; it needs to know no more of wold. `wold.datasets.of_run(ground, fields, years)` names the axes of what `forcing(years)` gave, as an xarray dataset. `scripts/toy_grass.py` is a whole such model, of grass. The tests hold the contract and not the ecology.

### 9.4 Continuing and sampling a run

`MapGround.save(path, year)` and `FineGround.save(path, year)` save the state for the first unworked year, after all previous crowns have been returned. Recreate the ground with the same inputs and settings, call `load(path)`, and ask for the returned year next. The resume tests compare with an uninterrupted run bit for bit. Save the state of the living model separately.

With `yearly_level=True`, `MapGround` supplies the current year's monthly water depths, with `water_depth_years` set to one. The usual output smooths the depths over recent years. `squares` can lay distinct, explicitly selected national squares out on a new grid, with `square_m` giving the output cell width. Empty positions are water. Adjacency in this layout says nothing about geography; river routing still uses the national coordinates.
