## 2. The whole in one picture and one table

wold does two jobs, one after the other. The **maps** part (chapter 4) reads terrain, rocks and climate once, and sorts the land into habitats and rivers. The **engine** (chapters 5 to 8) then steps water, weather and peat on that ground, year by year. A tree model may stand on it (chapter 9).

![The flow of maps and monthly water through wold. Historical runs supply century conditions. The living model returns crown cover for the next year.](../figures/architecture.png)

*Figure 2.1. Historical runs supply century conditions. The living model returns crown cover for the next year.*

### 2.1 What there is, and in what units

**The unit is a habitat within a cell.** Habitats in a cell share its weather and one water table. They do not otherwise exchange water.

**Space.** Cells are squares of the British National Grid. The national store has cells of 1 km, some 240,000 with land, cut from terrain pixels of 50 m. The national runs described here work at 1 km. For a local window, `FineGround` supplies finer cells to the living model while water is still worked by the kilometre square (9.2). Many experiments use twelve single cells, chosen by hand. A habitat has an area in its cell and not a position (`GAP 6`).

**Time.** Water steps 20 times a month by itself, and four times a month under trees. Acidity steps by the year, and peat by the century. Runs last from a few years to 11,700.

| State, what changes in a run | Of | Units | Changes |
|---|---|---|---|
| water in the soil, one layer or two | habitat | mm | 4 or 20 times a month |
| snow | habitat | mm of water | the same |
| water table | cell | mm over the stream's level | the same |
| water held over a floor in the ground (floodplain, fen, bog) | habitat | mm | the same |
| peat: bog on the slopes, fen on the floodplain | cell | m, by layers of age | each century, runs through time only |
| silt on the floodplain; level of the sea | cell | m | the same |
| exchangeable bases and carbonate, two layers; bases in plants; pH | habitat | eq/m²; none | each year, acidity runs only |

| Fixed in a run | Of | Units |
|---|---|---|
| share of the cell, 8 habitats | cell | 1 |
| soil depth; height over the stream | habitat | m |
| soil texture | habitat | one of 8 classes, and peat |
| flood days; scour, the chance that a flood strips the ground | habitat | days a year; chance a year |
| base status, how limy the ground is | habitat | 0 acid to 1 calcareous |
| average temperature, rain, potential evaporation, by month | cell | °C; mm; mm |

When peat grows, soil depth, texture, base status and the wet share of the cell change with it, once a century.

**The eight habitats** are open water, riverbank, floodplain, valley floor, lower, middle and upper slope, and steep ground (section 4.6). No tree stands in open water. The *riverbank* is the top of the bank and not its face.

### 2.2 What happens in a year, in order

1. **Weather.** Take the twelve months of a recorded year and lay them on the average climate, today's or the century's (section 6.1). Draw the year's strongest gust (6.2).
2. **Water.** For each month, in 4 or 20 equal steps:
   1. For each habitat, find the depth to water from the table as it stands, and how fast water can rise from there.
   2. Take off the rain that leaves catch. Split the rest into rain and snow. Melt snow.
   3. Fill, draw and drain the soil. With *one store* (levels `simple` and `fine`), roots draw on the water held before this step's rain; the rain goes in; what is over capacity drains. With *two layers* (`detailed`), rain fills the top layer, the excess passes to the layer below and out of it, and only then do roots draw, from the top first.
   4. Let water rise to meet demand that the soil did not.
   5. Add all habitats' drainage to the shared table, less what rose. Let the table drain to the stream, or draw on it, within its limits (5.4).
3. **Results.** For each habitat: the drought index and the wetness, over months of 5.5 °C or more; and the depth to water in each month.
4. **Trees,** if there are any, grow for a year on that and hand back their crown cover, which wold uses in the next year (chapter 9).

Habitats are treated in turn, but all see the table as it stood at the start of the step, so their order does not matter, unless the stream runs short: then they draw on what is left of it one after another. Cells on a map are worked from the hills to the sea in each month, for the stream of one is the supply of the next. Acidity is not in this loop. It runs alone, on average drainage and prescribed litter (7.1).

**In runs through time each century comes first.** The climate of the century is set. Twenty of its years are worked for their water. Peat is laid down, rots and washes off by that water; the sea and its rivers take their level; and the new ground is what the years of the century then stand on (8.1).

### 2.3 Levels of detail

Each process has levels, chosen by name, and `off` is one of them. That is how chapter 11 finds what each is worth.

| Process | Levels | Under trees on a map |
|---|---|---|
| soil | `off`, a fixed index; `simple`, one store; `fine`, the same in 20 steps; `detailed`, two layers | `simple`, 4 steps |
| water table | `off`; `simple`, one level a cell; `river`, banks at the river's level; `limited` and `lent`, the stream lends only what it carries | `lent`, with river lines |
| crowns | `off`, a closed canopy; `bare`, trees over bare ground; `on`, trees over grass | `on` |

There is no single default for the engine alone: a run names its levels.

### 2.4 Chance, and how a run starts

**Chance.** Which recorded year comes next, and how rare the year's storm is, are drawn from a seed. In runs through time the wet and dry months of each century are drawn too. Nothing else in wold is random. Two runs with the same seed and settings are the same to the last bit.

**Nothing is steered toward an answer.** Drought, depth to water and where peat lies follow from weather, soil and height. Habitat areas, flood days and river courses do not: they are read off today's maps or set.

**Start.** A run of today's ground begins with soil full, no snow, the table at stream level and no crowns, and its first years are not read. A run through time begins 11,700 years ago with 0.5 m of mineral soil and no peat. Acidity begins with exchange sites full of bases and an assumed share of carbonate, which at some places still affects pH after 6,000 years.

### 2.5 What was scored, and what came after

**The scores of chapters 1 and 10 belong to one version,** tagged `report-1`. Version 0.1.0 holds more, and the frozen scores say nothing of it:

| | What | Evidence |
|---|---|---|
| Frozen at `report-1` | the national store and river lines, the engine, peat through time, the rules of chapters 4 to 8 but for those below | the 25 checks (10.1) |
| Default changed since | `shore`: the river's level under the bank and the sea's floor, on maps of today's ground with river lines | model against model on 9,587 squares (5.4.1); no measured water level |
| Added since, by name | `FineGround`, and bog by the cell (`Grown.cells`) | the imprint of the grid (8.1); not where water or bog truly lies (`GAP 30`) |
| | rock and deep soil water, `deep` and `thin` | yearly flow at nine chalk gauges of the building part (5.3, `GAP 31`) |
| | coastal climate, `--coast carried` | hidden cells of the same climate grid (4.8) |
| | `wold.britain`, `wold.datasets`, `LivingGround` | tests of the software only; they add ways in and no rule |

One number was mended since: water passes down through undrained marsh clay at $2.2 \times 10^{-5}$ m a day in the middle, where $0.7 \times 10^{-5}$ was used. The test of bog by the cell (8.1) and the check of tight ground under dated peats leave marsh clay out, so it did not touch them. The count of tight squares was made before the wrong value came in, on a leakier one, and has not been made again (`marsh_clay.yaml`). The published data do not use it.
