## 9. Under a forest

{{boundary}}

### 9.1 What today's defaults cost

Each default replaced a rule that is still there by name. What got worse with it:

| Default | Before | Worse since |
|---|---|---|
| Grass between crowns; floodplain and fen that hold water; the sea's level as a floor; 2.2 flood days | Bare ground; soil that drains to the stream; 10 flood days (`DRY_GROUND`, canopy `bare`) | Fen winters 0.33 m too dry; three of five floodplains 0.35 to 0.55 m too wet in winter; beech takes 20 % on clay and sand floodplains; wet woods thin, 13 to 20 m²/ha |
| Flood days by the winters of the stream beside the place | By the square's own runoff, which gave dry squares no flood in half their years and 40 to 50 days in one (`--no-flood-river`) | None found: woods change by under 3 points of share and 2 m²/ha. The stream swings with the whole country's winters, which fit the days counted at 141 gauges better than each basin's own do |
| Rain's swing by the Met Office's grid | TerraClimate (`--rain terraclimate`) | Alder in wet woods, 15 to 11 % at Wicken, 58 to 27 at Swaton with scarce seed; upland beech 34 to 25 |
| Snow melts by degree-days | ForClim's rule (`melt="forclim"`) | Cold basins a little too wet in winter, 1.18 of the flow seen |
| Gusts by the hill's shape | By altitude (`--wind altitude`) | Three lowland stations 10 to 13 % too calm |
| Topsoil named by the parent material map | Lookup by rock (`--texture lookup`) | None found; always saying coarse still scores better |
| Rivers follow the map's arrows | The terrain (`follow="terrain"`) | River level 0.81 m out on squares held back, from 0.73; floodplain on the Thames matches mapped silt at 0.46, from 0.52 |
| Runoff waits once | Twice (`waits="twice"`) | Chalk streams rise 0.7 months early |
| Years dealt in runs of five | One by one (`--block 1`) | None measured |
