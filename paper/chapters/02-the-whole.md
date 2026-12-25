## 2. The whole in one picture and one table

### 2.1 Entities, state variables and scales

**The entity is a habitat within a cell.** Habitats in a cell share its weather and one water table. They do not otherwise exchange water.

**Space.** Any box, any cell size. The experiments use single 1 km cells at twelve places. Terrain pixels are 50 m in Britain (10 m is possible in England). A habitat has an area, not a position (`GAP 6`).

**Time.** Water steps by the month, in 20 parts for the finer levels. Acidity steps by the year. Runs last 800 years (trees) or 6,000 (acidity).

| State variable | Of | Units | Changes |
|---|---|---|---|
| water in the soil, top layer and below | habitat | mm | 20 times a month |
| snow | habitat | mm of water | 20 times a month |
| water table | cell | mm over the stream's level | 20 times a month |
| exchangeable bases, two layers | habitat | eq/m² | yearly, acidity runs only |
| carbonate, two layers | habitat | eq/m² | the same |
| bases held in plants | habitat | eq/m² | the same |
| pH, two layers | habitat | | follows from the bases |

| Fixed property | Of | Units |
|---|---|---|
| area share, 8 habitats | cell | 1 |
| soil depth; height over the stream | habitat | m |
| texture | habitat | one of 8 classes |
| wetness; flood days; scour | habitat | 0 to 1; days a year; chance a year |
| base status | habitat | 0 acid to 1 calcareous |
| average monthly temperature, rain, potential evaporation | cell | °C; mm; mm |

The eight habitats are open water, riverbank, floodplain, valley floor, lower, middle and upper slope, and steep ground. Water holds no trees. The *riverbank* means the top of the bank, not its face.

### 2.2 Process overview and scheduling

**The cutter runs once, before any simulation.** In order: read terrain, water, rock and climate; find flow directions with mapped rivers cut in; add up drained area and runoff; mark channels and floodplains; measure heights; share each pixel between water, bank and one other habitat; average each habitat over the cell.

**The engine's year** (`engine/core.py`):

1. Take the year's twelve months of temperature, rain and potential evaporation.
2. For each month, 20 times (at the level `simple` once, and four times where trees stand on it):
   1. For each habitat, find the depth to water from the table as it stands, and how fast water can rise from there.
   2. Take off rain caught by leaves. Split the rest into rain and snow. Melt snow.
   3. Fill, draw and drain the soil, in an order that depends on the level:
      - *one store* (`simple`, `fine`): set what roots draw from the water held before this step's rain; add the rain and take the draw; then drain what is over capacity;
      - *two layers* (`detailed`): add the rain to the top layer; pass what is over its capacity to the layer below, and drain what is over capacity there; only then let roots draw, from the top layer first.
   4. Let water rise to meet demand the soil did not.
   5. Add all habitats' drainage to the shared table, less what rose. Let the table drain to the stream, and send there anything that would lift the table above its cap (section 5.4).
3. At the year's end return, for each habitat, the drought index and the wetness, both over months of 5.5 °C or more. Also the depth of the water below the surface in each month.

Habitats are treated in turn, but all see the table as it stood at the start of the step, so their order does not matter.

Acidity is not in this loop. It runs alone, on average drainage and prescribed litter.

### 2.3 Design concepts

- **Basic principles.** Water balance by bucket, as in the ForClim forest model, extended with a second soil layer and a shared water table. The soil, the water table and the crowns' effect on water each have a level `off`, so their effects can be measured by switching them.
- **Emergence.** Drought, and which habitats draw on groundwater, follow from weather, soil and height. Habitat areas and flood days do not emerge: they are imposed.
- **Interaction.** Habitats in a cell interact only through the water table.
- **Stochasticity.** Which recorded year comes next is random. Nothing else in wold is.
- **Observation.** Drought index, wetness, every store and flux, and two checks: water and bases unaccounted for.
- **Do not apply.** Adaptation, objectives, learning, prediction, sensing and collectives: ground makes no decisions.

### 2.4 How a run starts

**Start.** Soil full, no snow, table at stream level, no crowns. Acidity starts with exchange sites full of bases and an assumed carbonate share, which at some places still affects pH after 6,000 years.
