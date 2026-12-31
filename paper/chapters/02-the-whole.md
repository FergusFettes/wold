## 2. The whole in one picture and one table

wold does two jobs, one after the other. The *cutter* (chapter 4) reads maps of terrain, rock and climate once, and sorts the land into habitats and rivers. The *engine* (chapters 5 to 8) then calculates water, weather and peat on that ground, year by year. A tree model can be run on top (chapter 9).

![The flow of maps and monthly water through wold. Historical runs supply century conditions. The living model returns crown cover for the next year.](../figures/architecture.png)

*Figure 2.1. How the parts fit together. In historical runs, climate, peat and coast are updated each century. The living model returns its crown cover, which wold uses in the next year.*

### 2.1 What the model holds, and in what units

**The basic unit is a habitat within a cell.** The habitats in a cell share its weather and one water table. They do not exchange water in any other way.

**Space.** Cells are squares of the British National Grid. The national store has cells of 1 km, some 240,000 of them with land, made from terrain pixels of 50 m. The national runs described here work at 1 km. For a local area, `FineGround` supplies finer cells to the living model while water is still calculated by the kilometre square (9.2). Many experiments use twelve single cells, chosen by hand. A habitat has an area in its cell but no position (`GAP 6`).

**Time.** Water is calculated in 20 steps a month when wold runs alone, and in four steps a month under trees. Acidity is calculated by the year, and peat by the century. Runs last from a few years to 11,700.

| What changes in a run | Held for each | Units | Changes |
|---|---|---|---|
| water in the soil, one layer or two | habitat | mm | 4 or 20 times a month |
| snow | habitat | mm of water | the same |
| water table | cell | mm above the stream's level | the same |
| water held above a watertight layer (floodplain, fen, bog) | habitat | mm | the same |
| peat: bog on the slopes, fen on the floodplain | cell | m, by layers of age | each century, in runs through time only |
| silt on the floodplain; level of the sea | cell | m | the same |
| exchangeable bases and carbonate, two layers; bases in plants; pH | habitat | eq/m²; none for pH | each year, in acidity runs only |

| What stays fixed in a run | Held for each | Units |
|---|---|---|
| share of the cell, 8 habitats | cell | 1 |
| soil depth; height above the stream | habitat | m |
| soil texture | habitat | one of 8 classes, and peat |
| flood days; scour, the chance that a flood strips the ground | habitat | days a year; chance a year |
| base status, how limy the ground is | habitat | 0 acid to 1 calcareous |
| average temperature, rain, potential evaporation, by month | cell | °C; mm; mm |

When peat grows, soil depth, texture, base status and the wet share of the cell change with it, once a century.

**The eight habitats** are open water, riverbank, floodplain, valley floor, lower, middle and upper slope, and steep ground (section 4.6). No tree stands in open water. *Riverbank* means the top of the bank, not its face.

### 2.2 What happens in a year, in order

1. **Weather.** Take the twelve months of a recorded year and apply their departures from normal to the average climate, either today's or that of the century being run (section 6.1). Draw the year's strongest gust (6.2).
2. **Water.** For each month, in 4 or 20 equal steps:
   1. For each habitat, find the depth to the water table, and how fast water can rise from it.
   2. Subtract the rain that leaves catch. Split the rest into rain and snow. Melt snow.
   3. Fill the soil, let roots draw from it, and drain it. With *one store* (levels `simple` and `fine`), roots draw on the water held before this step's rain; then the rain goes in, and whatever is over capacity drains. With *two layers* (`detailed`), rain fills the top layer, the excess passes down to the layer below and out of it, and only then do roots draw, from the top layer first.
   4. Let water rise from the water table to meet demand that the soil did not.
   5. Add the drainage of all habitats to the shared water table, and subtract what rose. Let the water table drain to the stream, or draw on it, within its limits (5.4).
3. **Results.** For each habitat, record the drought index and the wetness, over months of 5.5 °C or more, and the depth to water in each month.
4. **Trees,** if there are any, grow for a year on those results and return their crown cover, which wold uses in the next year (chapter 9).

The order in which habitats are treated does not normally matter, because all of them see the water table as it was at the start of the step. The exception is when the stream runs short: then they draw on what is left of it one after another. On a map, the cells are calculated from the hills to the sea in each month, because the stream leaving one cell supplies the next. Acidity is not part of this loop. It runs separately, on average drainage and a fixed amount of litter (7.1).

**Runs through time go century by century.** For each century, wold:
1. sets the climate;
2. calculates the water of twenty sample years;
3. uses that water to work out how much peat is laid down, rots and washes away;
4. sets the level of the sea and of the rivers that reach it.

The years of that century then run on the updated ground (8.1).

### 2.3 Levels of detail

Each process can be run at several named levels of detail, and `off` is one of them. Chapter 11 switches levels to find out how much each process matters.

| Process | Levels | Used under trees on a map |
|---|---|---|
| soil | `off`, a fixed index; `simple`, one store; `fine`, the same in 20 steps; `detailed`, two layers | `simple`, 4 steps |
| water table | `off`; `simple`, one level for each cell; `river`, banks at the river's level; `limited` and `lent`, where the stream can supply no more water than it carries (5.4) | `lent`, with river lines |
| crowns | `off`, a closed canopy; `bare`, trees over bare ground; `on`, trees over grass | `on` |

The engine has no single default when it is used alone: each run says which levels it uses.

### 2.4 Random choices, and how a run starts

**Random choices.** Two things are drawn at random from a seed: which recorded year comes next, and how rare the year's storm is. In runs through time the wet and dry months of each century are drawn too. Nothing else in wold is random. Two runs with the same seed and settings are identical to the last bit.

**Nothing is steered toward a known answer.** Drought, depth to water and the location of peat follow from weather, soil and height. Habitat areas, flood days and river courses do not: they are read from today's maps or set by hand.

**Start.** A run of today's ground begins with the soil full, no snow, the water table at stream level and no crowns, and its first years are not used. A run through time begins 11,700 years ago with 0.5 m of mineral soil and no peat. Acidity runs begin with the soil's exchange sites full of bases and an assumed share of carbonate, which at some places still affects pH after 6,000 years.

### 2.5 What was scored, and what came after

**The scores of chapters 1 and 10 belong to one version of the model,** tagged `report-1` and not changed since. Version 0.1.0 has more in it, which those scores do not cover:

| | What | Evidence |
|---|---|---|
| In the scored version, `report-1` | the national store and river lines, the engine, peat through time, and the rules of chapters 4 to 8 except those listed below | the 25 checks (10.1) |
| Default changed since | `shore`: riverbanks follow the river's level, and the water table near the coast cannot fall below sea level. Used on maps of today's ground with river lines | one version of the model against another, on 9,587 squares (5.4.1); no measured water level |
| Added since, as options | `FineGround`, and bog decided cell by cell (`Grown.cells`) | whether the kilometre grid shows in the result (8.1); not where water or bog truly lies (`GAP 30`) |
| | water from rock and deep soil, `deep` and `thin` | yearly flow at nine chalk gauges of the development set (5.3, `GAP 31`) |
| | coastal climate, `--coast carried` | cells of the same climate grid, hidden for the test (4.8) |
| | `wold.britain`, `wold.datasets`, `LivingGround` | software tests only; these are ways of using wold and add no rule |

One number has been corrected since: the rate at which water passes down through undrained marsh clay. Its median is $2.2 \times 10^{-5}$ m a day, where $0.7 \times 10^{-5}$ was used. The correction does not affect the published data, the test of bog cell by cell (8.1), or the check of whether the ground under dated peats drains too slowly for its rain, because the last two leave marsh clay out. The count of squares that drain too slowly for their rain was made with an earlier value that let more water through, and has not been repeated (`marsh_clay.yaml`).
