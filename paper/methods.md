<!-- built from paper/chapters by scripts/paper.py; edit those -->

# wold: the ground, water and weather of Britain under a model forest

Fergus Fettes

### Abstract

A riverbank and a dry hillside can share a kilometre square but give trees very different water supplies. wold (version 0.1.0) is a Python library that cuts terrain, geology, rivers and climate into versioned tiles for Great Britain. It represents up to eight terrain habitats per square and steps snow, soil water, the water table and river supply through each month. A coupled ecological model can return canopy cover for the next year. Finer local grids supply cell-level terrain, coast and peat to that model while retaining kilometre-scale hydrology. Runs through time use reconstructed climate and changing sea level to explore how the ground could have changed since the start of the Holocene. The national tiles and river lines are published as open data under CC BY 4.0.

Every rule and number has a record of its source, or is marked as assumed; about half are. The technical report documents equations, sources, data licences and evaluation against simple baseline rules. The frozen evaluation found useful skill in yearly river flow and river location, but weak results for shallow water tables and several soil properties. The tested Holocene peat rules gave poorer initiation dates than a single common age, and a rainfall-only rule matched their skill in locating mapped bog. These results bound the use of wold as environmental forcing for ecological simulations and as a tool for comparing ground processes across places and scenarios.

## 1. What wold is, and what it must not be used for

**wold describes the ground under a forest, and how water moves through it from month to month.** It covers Great Britain in squares of one kilometre and can supply finer ground for local runs. It was built so that a model of trees, called weald, could be run on real ground, now and since the end of the last ice age.

**Why the ground needs a model of its own.** In one square kilometre of Britain a river bank, a wet flat and a thin-soiled slope can lie side by side, and each suits different trees. Many forest models give each site one climate and one store of soil water. wold splits each square into as many as eight habitats and follows the water in each.

**What goes in:** open maps of terrain, rivers, lakes, rock and its loose cover; averages of warmth, rain and sunshine; recorded weather, of 1950 to 2025 at single places and of 1971 to 2010 on maps (6.1); and, for the past, a climate model's months at every thousand years.

**What comes out,** for each habitat in each square:
- how dry the growing season is, as water had over water wanted, from 0 to 1;
- how far down the water stands in each month, and how much of the rooted soil it wets;
- soil depth, texture and lime; days under flood; the strongest gust of the year;
- for the past, where bog and fen peat lie and how deep, and where the coast runs.

It has two parts. The *cutter* turns maps into squares and habitats (chapter 4). The *engine* steps water through them, month by month (chapter 5). Trees drink from this water, and their crowns change it (chapter 9).

### Where it sits among other models

ForClim simulates forest succession and includes a soil-water bucket (Bugmann 1996). wold keeps that bucket as a reference and lets another model supply the canopy for ground with several habitats in each square. TOPMODEL also uses topography to organise wetness, with a variable contributing area for predicting basin runoff (Beven and Kirkby 1979). wold routes monthly flow and supplies water, flood and terrain fields for habitats, from the bank to the slope. The `pastclim` package helps researchers obtain climate reconstructions (Leonardi et al. 2023). Those reconstructions can supply boundary conditions to wold, which adds simulated water and peat. Holocene peat initiation needs separate observations.

Four other kinds of model lie near it. *Toolkits:* Landlab gives grids and process components from which others build models of the land surface (Hobley et al. 2017); wold is one fixed chain for one country, with its data, and takes some soil numbers as Landlab tabulates them (5.4). *Large-scale water models:* PCR-GLOBWB 2 works the whole Earth's water, with people's use of it, in cells of 5 arc minutes (Sutanudjaja et al. 2018), and JULES solves the exchange of energy and water between land and air (Best et al. 2011). wold has no energy balance and no water use, steps by parts of a month, and spends its detail on kinds of ground within a kilometre. *Hillslopes inside a land model:* Swenson et al. (2019) let water move sideways between the columns of a hillslope in the Community Land Model. wold's habitats share one water table and pass nothing to each other directly (`GAP 29`). *Peat at one place:* the Holocene Peat Model grows a column of peat by yearly cohorts of litter (Frolking et al. 2010), and Swinnen et al. (2019) grow blanket peat over a Scottish landscape. wold borrows rates from both and runs them over all Britain, more coarsely and, for when bogs began, badly (1.2). None of these was run beside wold, so this says how they differ and not which is better.

### 1.1 How far it can be trusted for today

**How much water rivers carry in a year, and where they run, mostly holds; their width, depth and level do not.** The height of low ground holds and its slope does not. Runs of dry and cold years hold, as do gusts on German hills; gusts on British low ground do not. Water in the soil, wet ground, and what the soil is made of mostly fail.

Each line below is a check of chapter 10. "Read before" means that the places it is scored on had been looked at in earlier versions, so a pass says that the rule still holds, not that it was proved on fresh ground.

**"Judged by" names what wold was measured against, not another model.** Mostly it is the best measurement to be had. A fail means that wold is too far from it. Whether a plain guess comes nearer is told under "Simplest rule".

Lidar is heights measured by laser from the air. wold does not start from it, but from a coarser map, OS Terrain 50, which covers all of Britain. In England lidar can be asked for by name; it is off by default, since it shows today's ditches and banks (chapter 13). Slope fails on low ground alone, 17 % too steep; on every other kind it is right within 2 %.

| What wold says | Judged by | Score | Asked | Simplest rule | Verdict |
|---|---|---|---|---|---|
| Height of low ground, on pixels of 50 m | lidar, England | 94 % of pixels within 1 m | 90 % |  | still holds, read before |
| Depth of peat where there is some, as wold tells it from maps | peat probed in the field, England | 1.65 times out in the middle | 2, and better than one depth for all | 1.79 | still holds, read before |
| Yearly flow of rivers | river gauges, Britain | 96 % within a factor of 2 | 95 % | 63 % | still holds, read before |
| Winter flow over summer flow | river gauges, Britain | 1.19 times out in the middle | 1.3 | 1.25 | holds, after two fails on the same gauges |
| Rivers in the right place, joined in the right order | the river map that wold is steered by | 96.4 % of length within 100 m | 95 % |  | pass |
| Runs of dry and cold years | English weather records since 1766 | 16 of 16 measures within wold's spread | all | 15 of 16 | still holds, read before |
| Strongest gust on hills, in Germany | weather stations, Germany | 11 % out, typically | 12 % | 26 % | still holds, read before |
| Slope of the ground, on pixels of 50 m | lidar, England | slopes on low ground come out 1.17 times too steep; within 2 % elsewhere | 1.10 on every kind of ground |  | **fails** |
| How high the ground beside a river stands over its water | lidar, England | 0.78 m out in the middle | 0.5 m | 1.23 m | **fails** |
| Which squares are peat today, as wold tells it from the geology map | the peat maps of England, Scotland and Wales | finds 32 %; 83 % of those named are right | 80 and 70 % | 18 and 47 % | **fails** |
| How deep the water lies in summer, in three classes | wells dipped by hand, England | 72 % right | better than always saying deep | 75 % | **fails** |
| Width of rivers | river surveys, England | 64 % within a factor of 1.5 | 70 % | 33 % | **fails** |
| Depth of rivers in summer | river surveys, England | 46 % within a factor of 1.5 | 50 % | 40 % | **fails** |
| Days a year a river stands over its bank, by a rule of rock and season | river gauges, England | 1.51 times out | a fifth better than one number | 1.48 | **fails** |
| Soil as shallow, gleyed, peat or deep | soil profiles, Britain | deep and peat mostly right; none of 41 gleyed soils found | 2 in 3 of every class |  | **fails** |
| Topsoil as sandy, loamy or clayey | soil profiles, Britain | 35 % right in the worst class; 74 % over all | 2 in 3 of every class | 79 % over all, by always saying sandy | **fails** |
| How deep trees root | measured roots, north-west Europe | 39 % within a factor of 1.5 | 50 %, and 10 points over the species alone | 37 % | **fails** |
| Strongest gust in ten and in fifty years, British low ground | the published gust curves of three weather stations | 13 % out at the worst of three stations | 10 % | 12 % | **fails** |

**Set each score against the simplest rule,** which is one number for all, the commonest class, or luck. Three of the passes are thin beside it: winter over summer flow, 1.19 times out for 1.25; peat depth, 1.65 for 1.79; and runs of dry and cold years, 16 of 16 for 15. Four of the fails are worse than it: topsoil is right at 74 % of places where always saying sandy is right at 79; wells at 72 % where always saying deep is right at 75; days over the bank are 1.51 times out for 1.48; and gusts on low ground 13 % out for 12. The pass for winter over summer flow came after the rule had failed twice on the same gauges and been made anew.

So wold can be used to compare kinds of ground, or one choice of rule with another, over many squares. It cannot say what one field, wood or bog is like.

### 1.2 How far it can be trusted for the past

**Much less far, and most of what it says of the past has not been tested at all.** A run through 11,700 years starts from bare ground, is driven by a climate model's months, and arrives at the present. Only the arrival can be compared with maps.

| Question | What can be said | Trust |
|---|---|---|
| Where is there bog today, if 11,700 years are run? | 70.9 % of mapped peat is found and 45.5 % of what is named is right. Taking as many of the rainiest squares does as well: 73.3 and 47.1 % | no better than rain |
| When did a bog begin? | Starts miss the 27 dated bases of the building part, looked at before, by 5,130 years on average, mostly too early. One age for every bog misses by 2,030 | do not use |
| How deep is the peat on hills? | 0.98 m in the middle, for 0.68 m probed | too deep |
| How much of Britain was bog 9,000 years ago? | 27.5 or 23.0 % of squares, by which dates of the climate model are used; a second set of bog rules gives far less | a wide range, never one number |
| What was the climate? | One model's months, with a correction that is borrowed at seven of its thirteen dates. It makes a wet summer in the south-east of England 9,000 years ago and a hot, dry 7,000 that must not be told as history | the broad course only |
| What was the weather of a given century? | Recorded years, on maps those of 1971 to 2010, shifted to that century's average. No cold spell 8,200 years ago, no drought worse than those on record | not known |
| Where were rivers, lakes and floodplains? | Where they are today, in every century | assumed |
| What was the ground before peat and river silt covered it? | Bare rock or a guess | assumed |

**For the past, use wold as a set of stated assumptions, and run every result under more than one of them:** both sets of bog rules, and the climate with and without its seven borrowed dates. Where those disagree, wold has no answer. Where they agree, it may still be wrong in a way they share.

### 1.3 What it must not be used for

- **Flood risk or river levels.** The river in the engine never moves.
- **The state of a real field, farm or nature reserve.** Soil depth, texture and lime come from rules, not from a survey of the place.
- **Drained, embanked or pumped land.** None of these is in the model ([`GAP 4`](gaps.md)).
- **Soil pH on lowland sand.** The model fails there: Thursley ends at pH 6.1 under pine, where British heath soils measure 4 to 5 (`GAP 13`).
- **A forecast for a given year.** Weather is drawn at random from the record.
- **The age of a bog, or bog in a past century, as a fact** (section 8.1).

### 1.4 How much of it is assumed

About half the rules, numbers and lookup tables have no source and are assumed; chapter 3 counts them and says how each kind is marked. Every gap that is known has a number and stands in [gaps.md](gaps.md).

## 2. The whole in one picture and one table

wold does two jobs, one after the other. The **maps** part (chapter 4) reads terrain, rocks and climate once, and sorts the land into habitats and rivers. The **engine** (chapters 5 to 8) then steps water, weather and peat on that ground, year by year. A tree model may stand on it (chapter 9).

![The flow of maps and monthly water through wold. Historical runs supply century conditions. The living model returns crown cover for the next year.](figures/architecture.png)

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

## 3. How to read a rule

**Every rule and number that shapes a result has a record.** It gives the rule's name, its equation, its numbers, where they come from and how well they are known. The names are the same in this text, in the tables of Appendices A and B and in the code, and a test fails if a number in the code has no record. Each rule and number has one of four marks:

| Mark | Meaning |
|---|---|
| *measured* | fitted here, to data that is named |
| *published* | taken as a source gives it |
| *adapted* | a source's, changed for use here; the record says how |
| *prior*, in the text "assumed" | no source; a guess of the authors |

| of | measured | published | adapted | prior |
|---|---|---|---|---|
| rules | 18 | 25 | 41 | 48 |
| constants | 39 | 33 | 5 | 50 |
| tables | 34 | 38 | 19 | 139 |

**So close to half of wold is assumed,** and which half matters (chapter 11). By chapter:

| Chapter | Rules, numbers and tables | Assumed | Share |
|---|---|---|---|
| 4, the maps | 187 | 104 | 56 % |
| 5, water | 160 | 65 | 41 % |
| 6, weather and storms | 20 | 10 | 50 % |
| 7, acidity and nitrogen | 24 | 12 | 50 % |
| 8, through time | 81 | 33 | 41 % |
| 9, under a forest | 17 | 13 | 76 % |
| all | 489 | 237 | 48 % |

**How a source was read** is marked too. *Source*: at the page. *Secondhand*: as another work quotes it, and the text says so. *Unread*: only an abstract or a search result was seen. *Own*: our own rule or fit. *Standard*: in any textbook. *Data*: a data set, not a claim. Sources known only at second hand are a doubt of their own (`GAP 18`). Some rules were carried over from landsim, another landscape model by the same hands. A rule of landsim's with no source of its own counts as assumed.

**Default, by name, or off.** A *default* is what runs when nothing is said. A rule *by name* can be asked for and is never used unasked: it is either unproven or needs something else to go with it. A rule that is *off* failed a test, or made something worse, and stays so that anyone can try it again (chapter 13).

**How rules were tested.** Before a rule was made, the places with measurements were dealt out by chance:

- the **building** part, on which rules may be fitted and compared;
- the **test** part, scored only when a rule is finished, with the pass mark and what was expected written down first;
- where there are enough places, a **sealed** part that no one has opened.

**A look is one scoring of a test part.** The first look is the fairest. After it, whoever changes the rule has seen the result, and a later pass proves less. Chapter 10 therefore says beside each score how often its test part had been looked at, and what was changed afterward. Data that history must arrive at, such as today's peat, soil depth and river silt, is never read by runs through time.

**Marks were set before scores.** A score that misses its mark is a fail, however near it comes. Beside most scores stands what the *simplest rule* gets: one number for every place, the commonest class, or luck. A rule that does not beat it is not worth its trouble, whether or not it passes.

**In the equations** symbols are explained under each. Water is in mm over the ground it lies on, heights in m, flow in m³/s, and months run from January, numbered 1 to 12. "Out by a factor of 1.3" means 1.3 times too high or too low. *Middle* means the median.

`GAP` followed by a number points to a list of known holes, given at the end of chapter 12.

## 4. The maps

**This chapter says what the ground is made of before any water moves.** A program, `wold cut`, reads open maps and writes a *store*: for every square of land, its height, rock, soil, climate and the shares of eight habitats. The store used throughout this report covers Great Britain in squares of 1 km. It was cut once, by commit 68f4a91, and is named `gb-68f4a91`. A second file holds the *river lines*, `britain-recorded-3f8ee24f`: 2,790,612 river pixels of 50 m with their flow in each month.

Counts and shares of the store in this chapter come from `gb-68f4a91` itself (`scripts/store_numbers.py`). Limits called *assumed* have no source.

### 4.1 Input data

| Input | Source | Used for |
|---|---|---|
| height of the ground | OS Terrain 50, 50 m | everything that follows from shape |
| water, rivers and their direction, names | OS VectorMap District, OS Open Rivers, OS Open Names | open water, routing, what people dug |
| lakes and reservoirs | HydroLAKES 1.0 | which water is a reservoir |
| lakes before their dams | Murray and Pullar 1910, read by hand | 25 lakes under or beside reservoirs |
| rock and loose cover | BGS Geology 625k | rock and drift class, base status, how ground carries water |
| topsoil texture | BGS Soil Parent Material Model, 1 km | texture |
| average climate, 1981 to 2010 | HadUK-Grid, 1 km; CHELSA 2.1 where it has none | warmth, rain, daily range |
| sunshine | CHELSA 2.1 | sunshine only |

Every raw file is checked against a recorded sha256. `wold sources` lists versions and licences. Appendix C gives credits. Recorded years of weather are in chapter 6, past climate and sea level in chapter 8.

**Ireland, Man and the Channel Islands are not in the store.** It holds 239,559 squares with any land. 230,292 are half land or more, and these are what the engine works on.

### 4.2 Terrain

**Each square is worked as 400 pixels of 50 m.** Slope is taken from the pixels, by central differences, and then averaged: the slope of a square is the mean steepness of its ground, not the fall from one square to the next (rule `slope`).

**Its known faults** come from 125 squares of 1 km of Environment Agency lidar (`experiments/ground.yaml`; scores in chapter 10):

- on low ground the 50 m map is about 1.2 times too steep, which is noise of the survey;
- the pixel that holds a small river is mostly its bank, so the ground there stands 0.95 m over the water on chalk and 1.2 to 1.5 m elsewhere. Section 5.1 says what is done about it;
- it is today's ground. Ditches, embankments, quarries and the flat floor of a drained reservoir are all in it.

**Cells under 1 km** can be cut by name, down to 25 m, on OS Terrain 50 smoothed to pixels of 12.5 m by a cubic spline (rule `smoothed heights`). They passed seven of eight marks set beforehand, and missed one by 0.04 points (`experiments/fine_cuts.yaml`). They are for looking at the shape of the ground: the water on a valley floor comes out too low in them (`experiments/cell_rivers.yaml`).

### 4.3 Which way water runs

**Rivers go where the map says, and the way its arrows point.** Terrain at 50 m cannot tell which way a river runs on flat land. So the routing uses the lines and arrows of OS Open Rivers, and the shape of the ground only between them (rule `national rivers by the map's arrows`; `experiments/river_arrows.yaml`).

1. A mapped river gets a level that rises from the open sea along the arrows, by 2 mm a km. This level is for routing only and is never used as a height.
2. All other land is raised by 30 m, so water leaves it for the nearest river and not across it.
3. To run against an arrow costs as much as 1,000 km of river. Water does so only where it has no other way out, because a few arrows are wrong.
4. A canal counts ten times its length. A river leaves by a canal only if its own way is ten times longer.
5. Where the map breaks a river off, it goes on to the nearest river within 500 m that reaches the sea. A tidal river that ends in a firth goes on through low water to the open sea.
6. Each river pixel leads to the next pixel of its own river. Where two rivers share a pixel it belongs to the larger, so a ditch beside a river, or an aqueduct over it, takes nothing from it.
7. Hollows are filled, and each remaining pixel drains to the steepest of its eight neighbours.

All these numbers are assumed.

**A channel begins** where the ground drained reaches 1 km² (assumed), or 16 km² on bare chalk. The second is measured: natural rivers on bare chalk begin, at the middle one, below 17.2 km² in the south of England (328 heads) and 9.2 km² in the north (30 heads). On mixed ground each km² counts by its own threshold (rule `where channels begin`).

**A box cut from the country has a catch.** A river that rises outside the box comes out too small, unless a wider box is given for its upstream land. `wold cut` warns when a mapped river loses more than a tenth of its channels upstream. No river in the national store does. The twelve trial places of the runs with trees were cut in windows of 21 km with one more around it; at two, Newark and Glen Affric, the window alone would lose most of the river, so their whole basins were read (`experiments/cut_off.py`).

### 4.4 Runoff and the river lines

**Yearly runoff** is rain less evaporation, by a formula for whole years (rule `yearly runoff`):

$$Q = P - \frac{P}{\left(1 + (P/PET)^{2}\right)^{1/2}}$$

$Q$, $P$ and $PET$ are the year's runoff, rain and potential evaporation, mm (Turc 1954; Pike 1964; neither has been read). It nears $PET$ where rain is ample and rain where it is scarce. **It sizes channels and rivers only.** The engine keeps its own water balance (chapter 5), and the two differ; every cut of the river lines prints by how much.

**Two potential evaporations (PET) are in use.** The habitats' channels, and the default water balance, take Thornthwaite's. The river lines take Penman and Monteith's, the reference evapotranspiration $ET_0$ of FAO-56, from the Met Office's averages of warmth, sun, damp and wind for 1981 to 2010.

**Potential evaporation** follows Thornthwaite (1948), for two reasons: ForClim's drought tolerances assume it, and bogs grown on the FAO-56 form spread too far, over 35 % of ground for 28, where 17.2 is mapped (chapter 13). It is known to ask too much on hills, 17 to 18 % over 200 m:

$$PET_m = 16 \left(\frac{10\,T_m}{I}\right)^{a} \frac{L_m}{12}\frac{d_m}{30}, \qquad I = \sum_m \left(\frac{T_m}{5}\right)^{1.514}$$

$T_m$ is the month's mean temperature (°C, not below 0), $L_m$ day length in hours, $d_m$ days in the month, and $a$ a cubic in $I$. It knows nothing of wind, humidity or sunshine.

**A river's months** (rules `runoff by month` and `water that waits in the rock`). The engine runs each square under grass, on silt loam 1 m deep, through the thirty recorded years 1981 to 2010. The water that leaves the soil gives the shape of the year, and is scaled to the yearly sum above. A share of it then waits in the ground, in a store that empties by $1 - e^{-t/122}$, $t$ in days:

| Ground | Share that waits |
|---|---:|
| bare or covered chalk | 1.00 |
| sandstone, sand and gravel | 0.52 |
| limestone | 0.51 |
| all other | 0.36 |

Shares and days are *measured*: fitted to the months of 168 river gauges (`experiments/river_recorded.yaml`). This is the option `waits="recorded"`. The code's own default is an older rule, `waits="once"`, with one average year, shares of 1.00, 0.86, 0.90 and 0.77 and 97 days. The river lines of this report do not use it.

*Doubt.* In the dry east, June to September flow reads 0.60 of the gauges'. Most of that is at gauges below towns, taken to be waste water, on few rivers (`experiments/river_networks.yaml`).

**The flow of a pixel** is the sum of the runoff of all that drains to it, month by month (rule `river lines`). The middle river pixel carries 0.09 m³/s in the mean, one in ten over 2.2, and the largest 240.

**Width, depth and speed** at any flow $q$, on a river whose mean flow is $Q_m$, both m³/s:

$$w = 8.04\,Q_m^{0.458}\left(\frac{q}{Q_m}\right)^{0.26}, \qquad d = 0.273\,Q_m^{0.209}\,S^{-0.12}\left(\frac{q}{Q_m}\right)^{0.40}, \qquad v = \frac{q}{w\,d}$$

$w$ is water width and $d$ depth along a run, m; over a riffle $d$ is half as much. $S$ is the slope of the river, rise over run, taken over 50 channel widths, no less than 1 km and no more than 10 km (assumed). The exponents in $q$ are Leopold and Maddock's (1953). The rest is fitted to 984 of the least changed sites of the River Habitat Survey (`experiments/river_size.py`; rules `river width`, `river depth`, `river speed`). No speed has been tested.

**Bankfull width**, which sets the riverbank, is another number: $W = 3.33\,\sqrt{5\,Q_m}$, m, with $Q_m$ in m³/s, where the 5 is bankfull over mean flow (assumed). The 3.33 lies between grassy and wooded banks in Hey and Thorne (1986), secondhand. Their four classes of bank run from 4.33, grassy, to 2.34, the most wooded. Soar and Thorne (2001, table 5.9) sort the same data into two: 3.69 for 29 sites under grass and 2.45 for 33 under trees. *A known fault:* the banks here stand under forest. Wooded channels should then be about a quarter narrower than here.

![Rivers of Britain by their mean flow](figures/rivers.png)

*Figure 4.1. River lines of the frozen file with a mean flow of 1 m³/s or more, 25,300 km in all: 14,800 km carry 1 to 5 m³/s, 7,200 km 5 to 20, 2,900 km 20 to 80 and 430 km more than 80. Flow is the model's and no gauge is drawn. Lines run through the lakes on their way. Contains OS data © Crown copyright and database right. Flow rests on HadUK-Grid (Met Office) and the British Geological Survey's 1:625,000 geology. Numbers: `figures/rivers.csv`.*

### 4.5 Open water, and the lakes under reservoirs

**A cut has one of three waters.** `present` is the map as it is. `natural` leaves out what people dug. `wild` is `natural` with the natural lakes that a dam enlarged given back. The national store of this report is `wild`; the twelve trial places were cut as `natural`.

**What counts as dug** (rule `water without what people dug`; the limits are assumed):

- *River links* go by name (Drain, Dyke, Canal, Leat and the like), by the map's own word for a canal, or if they are unnamed and straight: length under 1.02 times the distance between their ends.
- *Water areas* stay if a natural link runs along at least a fifth of their length. They also stay if they are compact pools with a natural name (Loch, Tarn, Mere), or if the land within 500 m rises by 100 m or more, which tells a tarn from a gravel pit.
- *Reservoirs* go if HydroLAKES or a name within 100 m says so.

In the national store 317 km² of reservoir, 444 km² of drain and canal, and 515 km² of pools were left out. **The rule cannot give back what was there before.** Drained fens stay drained in shape, and a straightened river keeps its straight course.

**Dammed lakes.** HydroLAKES calls 25 natural lakes reservoirs, because a dam raised them. Of 24 the size before the dam is known from the bathymetrical survey of 1902 to 1904, or for Haweswater from one of 1894. Today's reservoir is shrunk evenly from its shore until the surveyed area is left (rule `natural lakes that a dam changed`). Thirlmere's size was not found, and it keeps today's shore.

*How good this is.* The survey was held against today's map on other, undammed lochs, with marks set beforehand, and **missed them twice**: the middle loch agreed within 5 %, but only nine of twelve within 15 %, where eleven were asked (`experiments/dammed_lakes.yaml`). Sizes are good to about a quarter. Where the old shore lay is a guess. The mend is kept because a lake a quarter out is nearer the truth than dry land. The field `dammed_lake` marks the 531 squares it touches, and none may be used to score lakes or water.

### 4.6 Eight habitats

**A square is not one kind of ground.** Each of its pixels is shared between water, riverbank and one other habitat, and the square keeps the share of each and its mean conditions (rules `strips of water and bank`, `habitat classes`, `cell means by class`). In order, the first that fits:

| Habitat | Rule | Share of Britain |
|---|---|---:|
| open water | mapped water; or a channel, as wide as it is at bankfull | 1.95 % |
| riverbank | a strip on each side as wide as the channel, 5 to 30 m | 0.64 % |
| steep ground | slope of 30° or more | 0.96 % |
| floodplain | ground that a flood reaches, below | 9.01 % |
| valley floor | under 2 m over its stream | 4.69 % |
| lower slope | 2 to 10 m | 16.96 % |
| middle slope | 10 to 40 m | 33.77 % |
| upper slope | 40 m and more | 32.02 % |

Shares are of the squares that are half land or more. **The limits are assumed.** The bands follow an idea of Swenson et al. (2019), of which only the abstract was read. No measurement of habitat areas has been set against them (check 1.3, not built).

**Height over the stream** is a pixel's height less that of the channel pixel it drains to. Hydrologists call it HAND, height above the nearest drainage (Nobre et al. 2011, abstract). These bands use the ground of that pixel. How far roots stand over the water is another height, corrected for the bank: section 5.1.

**Floodplain** (rule `floodplain by flow path`). Only active channels start floods. Where the map excludes dug links, they cannot start a flood. Nor can dry valleys below the channel threshold on bare chalk. Low ground in either can still flood from a river downstream. Ground is flooded if it stands no higher over its river than

$$h = A^{0.3}$$

$h$ in m, $A$ the drained area in km², for rivers that drain 10 km² or more (assumed). Nardi et al. (2019, eq. 1) say only that $h$ is *in proportion to* $A^{0.3}$ and give no coefficient. The 1 is that of the program pyflwdir and is assumed here. **It gives a 15 m flood for the Trent at Newark** (`GAP 3`). *A known fault:* land beside a great river is judged by the small stream it drains to, so great floodplains are too narrow. Before this restriction to active channels, the Thames floodplain held 62 % of the mapped river silt (`checks/LIMITS.md`).

**Riverbank.** The least and greatest width are assumed. For a channel drawn as a line we fit its direction locally and count the part of each pixel inside the water and bank strips. Both strips end half a grid step beyond the last channel centre, measured along the line. This keeps the area of a straight strip even when it is narrower than a pixel and runs diagonally. The fitted direction is approximate on bends and stepped lines. Mapped water over 200 m wide counts as lake or estuary and has no bank (assumed).

The old rule lost up to 29 % of the water and bank area on narrow channels running at 45°. The table still gives the old cut of `gb-68f4a91`. We have yet to recut Britain with the corrected rule.

**A habitat has an area and not a place** (`GAP 6`). What the store does not say is where in the square it lies.

**Conditions fixed by habitat** (table `habitat.CLASSES`):

| Habitat | Flood days a year | Scour, chance a year | Soil depth | Basis |
|---|---:|---:|---|---|
| riverbank | 2 | 0.003 | 1.5 m | below |
| floodplain | 2.2 | 0.002 | 1.5 m | days measured, below; scour and depth assumed |
| steep | 0 | 0.005 | by slope | assumed |
| other land | 0 | 0 | by slope | assumed |

- *Bank scour.* Janes et al. (2017, table 5) mapped 0.0023 to 0.0091 of a channel's width worn away each year, as means of seven groups of English and Welsh rivers. Shared over a strip one channel wide on both banks, that is a yearly chance of 0.0012 to 0.0046 of losing a stand. The value is near the middle. Where the strip is held at 5 or 30 m and not one channel wide, the true chance differs.
- *Bank flood days.* 29 rivers of England and Wales flow over their banks 0.6 % of the time, just over 2 days a year (Nixon 1959, p. 162; `GAP 7`).
- *Floodplain flood days.* The land beside a river floods when the river tops its bank. Gauges cannot show where a natural bank stood: most stand where the river keeps to its bed. The bank is taken as the flood passed in two years of three, close to the average for natural rivers, though rivers fed by ground water top theirs less often (Petit and Pauquet 1997). At the middle of 139 English gauges flow stood over it on 2.2 days a year, and on another 89, 2.4 (`checks/c3_7_flood_days.py`). So the floodplain is given 2.2 days. Runs with weald also let each year's days follow the cube of the flow in October to March, with the same mean; that power is fitted to the first 139 gauges and not tested on others (`experiments/floods_years.py`). The flow is that of the stream beside the place. Trees feel these days; the soil gets no water from them (`GAP 25`). Days with water left standing in hollows are not counted (`GAP 23`).

**Parts.** The ground that is neither water, bank nor floodplain is also kept in five equal parts, sorted by how fast they drain: slope over the way to the nearest channel (rule `five parts of a square`). Only the peat of section 8.1 uses them, by name.

![Habitats of a valley, from above and in section](figures/valley.png)

*Figure 4.2. The rules at work on 50 m pixels in Wensleydale, 8 km by 8 km. The section follows the dashed line. A pixel is drawn as water if water fills half of it, and as riverbank if it holds any bank; the store keeps the true shares. No habitat was checked on the ground. Contains OS data © Crown copyright and database right. Channels rest on HadUK-Grid (Met Office) and the British Geological Survey's 1:625,000 geology. Numbers along the line: `figures/valley.csv`.*

![Where three groups of habitats lie in Britain](figures/habitats.png)

*Figure 4.3. Share of each square kilometre, in the frozen store, squares half land or more. Water, 2 %, is left out. Contains OS data © Crown copyright and database right. Channels as in figure 4.2. Numbers: `figures/habitats.csv`.*

### 4.7 Rock, soil and lime

**Rock and loose cover** come from the BGS map at 1:625,000. Its words are sorted into 16 classes of rock and 13 of cover by the first keyword that fits (rule `geology classes`), and a square takes the commonest class of 25 points 200 m apart. Finer units, for how ground carries water, are described with the water in chapter 5.

**Base status** says how limy the ground is, from 0, acid, to 1, chalk (rule `base status`). It is half the rock's value and half the cover's, or the rock's alone where no cover is mapped. **It is a score and not a measurement.** The values are assumed, taken over from landsim, a sister model:

| Rock | | Cover | |
|---|---:|---|---:|
| chalk | 1.00 | sea and estuary mud | 0.70 |
| limestone | 0.95 | river silt, blown sand, raised beach | 0.60 |
| rock with salts | 0.85 | till, lake clay | 0.55 |
| basalt and the like | 0.75 | other mixed drift | 0.50 |
| mudstone | 0.55 | river terrace, hillwash | 0.45 |
| volcanic ash, unknown | 0.50 | glacial sand and gravel | 0.40 |
| siltstone | 0.45 | peat | 0.10 |
| coal measures, soft young beds | 0.40 | | |
| conglomerate | 0.35 | | |
| sandstone, schist | 0.30 | | |
| gneiss | 0.25 | | |
| granite, quartzite | 0.15 | | |

**Soil depth** is assumed (rule `soil depth by slope`; `GAP 8`):

$$D = 1.5\,e^{-s/20}$$

$D$ in m, $s$ the slope in degrees. The shape is landsim's; no survey is behind it. Banks and floodplains have 1.5 m whatever their slope.

**Texture** is named by the BGS parent material map, one range for each square kilometre (rule `named soil textures`; `GAP 9`). The store keeps the first and the coarsest named. Chapter 5 says which the engine uses.

### 4.8 Climate today

**One average year, 1981 to 2010, by month.** Mean warmth, rain and daily range are the Met Office's HadUK-Grid at 1 km, and CHELSA 2.1 on the 9,389 squares of shore that it leaves out, 811 of them half land or more. A square has one warmth from foot to top. Potential evaporation is worked out from warmth and latitude, above.

**Sunshine** is CHELSA's for every square. It is some 4 % over what the Met Office's hours of sun give for Britain, 9.83 against 9.47 MJ/m² a day, and most in spring (`experiments/sunshine_check.yaml`).

**Coastal climate.** Where HadUK-Grid is the first climate source, `wold cut --coast carried` extends its temperature and rain to coastal land cells missing those fields. The default tries the next climate source. On 4,880 temporarily hidden coastal build cells, mean annual rain error against HadUK-Grid fell from 149 to 30 mm, and temperature error from 0.36 to 0.06 K. This tested reconstruction of the same gridded product. Headlands and slivers of land farther from coverage had no equivalent test (`experiments/coast_rain.yaml`).

### 4.9 Crossings and narrow places

The cutter can identify where paths through the terrain converge, such as narrow valleys and river crossings. This is a terrain measure and does not predict settlement or traffic. The methods supplement gives the rules and the tests.

<!-- supplement-only -->

**wold can say where the ways across a piece of land squeeze together.** This is for whoever moves over it, beast or trader, and nothing in the water or the trees uses it (rule `gates`).

1. One starting place is set in each square of 2 km. The cheapest way between every pair is found, over a map of what each pixel costs to cross.
2. The busiest pixels are shut, one spot at a time, each 500 m across. The spot that adds most to the cost of all ways is the first *gate*.
3. Its *stretch* is the ground that 0.8 of its ways pass one after the other.

All its numbers are assumed. **It is not steady:** on coarser pixels or in a larger box it finds too few of the same gates (checks 6.11 and 6.12, chapter 10). No gate has been checked against a record of movement.

<!-- end-supplement-only -->

### 4.10 The store

**A store is a folder that explains itself.** It holds the fields as GeoTIFF files, a manifest, a licence and a card. The national one is 80 map files, 190 MB. Any program that reads GeoTIFF and JSON can use it; the format is `wold-tiles/2`, set out in `docs/tile-format.md`.

- *The manifest* holds every option the cut was given, the commit that made it, the sha256 of every raw file and of every block, and for each field its unit, its sources and whether it is a rule or a measurement. `wold recut` makes the store again from it and names what differs.
- *Nothing is filled in silently.* A field with no source is marked `missing` and has no band. The national store lacks a depth to bedrock and a share of gleyed soil.
- *Fields that come from an assumed rule* carry `confidence: prior`: among them soil depth, base status, the lakes given back and the five parts.
- *The same input gives the same store.* A proof of sameness (`scripts/same.py`) cuts small pieces and compares every field. At the frozen commit c4efd11 cuts, rivers and gates come out as recorded, so the code that cut the store and the code of this report agree.

Cutting Britain took 14 minutes and 9 GB of memory on a laptop (829 s and 8.8 GB, from the log of that cut).

## 5. Water

The engine's twelve places, named in the tables below, are single squares of 1 km: Newark on the Trent, Wicken Fen, Holkham on the Norfolk coast, Thursley on Surrey sand, Knepp on Sussex clay, Bradfield in dry Suffolk, Martin Down on chalk, Carrifran, Glen Affric, Ennerdale, Moor House and Ingleborough. They are called the trial places.

### 5.1 Height over the water

**This sets how far roots are from the water table.** On 50 m terrain the pixel that holds a small stream is mostly bank, so its height is not the water's. Heights are therefore counted from water that lies one bank height below that pixel's ground.

**Bank height**, $H$ in m over the water, is a line fitted to the River Habitat Survey (`experiments/bank_height.py`). The survey itself says its dimensions are context for habitat surveys and should not be used for other purposes, so this is a rough guide:

$$H = 0.497\,W^{0.421}, \qquad W \ge 1$$

- *Data:* 2,703 surveys where both bank tops are where the river spills out and people have changed the channel little. The line is fitted to 1,355 of them.
- *Test:* on the other 1,348, 70 to 89 % lie within a factor of 2, in every class of width.
- *Why not a formula:* Nixon's, with flow at a fifth of bankfull, puts only 21 % within a factor of 2 for channels under 3 m wide, and 83 % above 50 m.
- *What "water" means:* the level on the day of survey. 92 % of the surveys were made between May and October, and the manual asks for low, clear water, so $H$ is probably too large measured from mean flow.
- *No correction is made*, because the surveys cannot give one. If the season set the water, depth would follow the flow expected for the month with a slope near 0.4 (Leopold and Maddock 1953). Across 17,500 surveys the slope is 0.01 ± 0.01. At 452 sites surveyed more than once it is 0.07 ± 0.06.
- *The error is bounded.* Had the survey met half the mean flow, $H$ would be 5 to 7 % too large; at a fifth of it, 14 to 20 % (`experiments/bank_level.py`, `GAP 1`).

**Other ground.** For a pixel at height $z$ whose water runs to a channel pixel at $z_c$, with pixel size $r$:

$$\text{height} = z - z_c + H\,\max(1 - W/r,\ 0)$$

Mapped water keeps the terrain's own height. The class limits in 4.6 use $z - z_c$.

**What it leaves out:** each habitat has one mean height, though its ground varies, and one flat water table lies under them all, where a real one rises under higher ground. What this does to the drought index is not known (`GAP 6`).

### 5.2 Canopy, rain and snow

**Leaves catch a share of rain, and open ground wants less water.** For crown cover $c$ from 0 to 1:

$$I = 0.3\,c\,P, \qquad D = \left[0.4 + 0.6\,c\right]\max(PET - I,\,0)$$

$I$ is rain caught, lost at once; $D$ is what plants want to draw. The 0.3 is ForClim's. The 0.4 is a prior shared with weald. The canopy has three levels: closed, $c = 1$ (`off`); weald's crown cover with bare ground between crowns (`bare`); and the same with grass between them, which draws as a closed canopy does but catches no rain (`on`). Runs with trees use `on`.

*What it leaves out:* the catch can exceed what the air could evaporate. It does so by 280 to 335 mm a year at the four wettest places (`experiments/water_budget.py`, `GAP 11`).

**Snow.** All of it falls as snow at −1 °C or below and none at 3 °C or above, in proportion between, by the month's mean (ForClim; Huber 2019; `snow="month_mean"`, what the engine runs). The same limits laid on single days, `drawn_days`, are an option that failed (chapter 13), though the function `snow_share` takes them when called by itself. Opt-in daily two-patch snow rules (`snow="drifts"` and `snow="drifts_wet"`, off by default; `experiments/snow_drifts.yaml`) move fresh snow from exposed open ground into sheltered hollows up to a finite depth limit—scaled by height and topographic wind lift so sheltered valleys keep their snow while ridges clear earlier without spoiling cold rivers—and remain experimental pending check 5.7 on the build snow grid. In the open 3.51 mm melts for each degree-day above 0 °C, and 0.16 mm less for each tenth of canopy cover, as measured at 12 Finnish stations (Kuusisto 1980). Models fitted to Scottish snow surveys take 2 to 4.5 mm (Spencer 2016). Days are taken to spread round the month's mean by 2.7 °C, as winter days do in central England, so a month at 0 °C still melts some snow. ForClim's own rule, 0.5 mm above −1 °C on monthly means, stays as an option. It was fitted to American snow on 1 April, and it kept snow in the Scottish hills a month too long: on one river of the eastern Highlands the model gave no more water in winter than in summer. It now gives 2.4 times as much, near what the gauge has (`experiments/snow.yaml`).

### 5.3 Soil water

**One store** (`simple`, monthly, and in four steps under weald's trees; `fine`, in 20 steps) is ForClim's:

$$E = \min\!\left(120\,\frac{W_s}{W_{max}},\ D\right), \qquad W_s \leftarrow \min(W_s + P - I - E,\ W_{max})$$

$W_s$ is water in the soil and $E$ what roots draw, mm a month. Roots draw from what was held before the step's rain; the excess then drains. Source: Bugmann (1996, pp. 2060 to 2061). A test holds it to weald's own copy within 1 part in 10¹².

**Two layers** (`detailed`, 20 steps) split the store at 0.3 m. Rain fills them and drains through before roots draw. The top layer is asked for the share of demand that matches its share of roots. The layer below is asked for whatever is still wanted. Each gives all that is asked until half empty, then less in proportion to what is left. For a layer of capacity $K$ holding $w$, asked for $d$:

$$w' = \begin{cases} w - d & \text{if } w - d \ge K/2 \\ w\,\dfrac{K/2}{K/2 + d} & \text{otherwise} \end{cases}$$

The layer thickness, the half and the order of drawing are priors. The share of roots above depth $z$ cm is $1 - 0.966^{z}$ (Jackson et al. 1996, table 1, temperate deciduous forest).

**How much a soil holds** for plants, its available water capacity (AWC). The default is 150 mm a metre (prior). The runs in chapter 11 mostly use measured values by texture instead (Agricultural Land Classification JP069, 2025, table 14), at moderate structure and without stones. `GAP 5`.

**Soil depth** is assumed, 1.5 m on the flat and less with slope (section 4.7, `GAP 8`).

**Drought index**, passed to weald: water drawn over water wanted, over months of 5.5 °C or more. It is adapted from Bugmann (1996, eq. 6), who gives the shortfall and not the share met, and over the whole year. weald stops a tree's growth when it falls to a limit set by species: 0.75 for oak and ash, 0.92 for alder.

**Water drawn from rock and deep soil.** With `deep=True`, roots on bare chalk may draw from measured rock storage. `deep="low"` and `deep="high"` also apply the bounds in `DEEP_ENDS` to clay and sand, with separate capacities under crowns and grass. In the deep-store solver, let $w$ be water held, $W_*$ the threshold for full supply, and $i$ and $d$ the inflow and demand rates. Roots draw $d$ above $W_*$ and $d\,w/W_*$ below it. The solver integrates the linear and exponential segments analytically and sends overflow to drainage. The exact integration is for this store given steady rates in a step. Other processes can still depend on the number of steps.

`thin=True` uses mapped depth classes and slope on bare chalk and limestone. It requires a store with `depth_class`. In the tested chalk runs, depth had little effect on drought when the rock store was on. Limestone has no calibrated rock-water store, so drought there can be exaggerated. The deep-store experiment reported smaller annual flow errors at nine chalk build gauges. These are option checks on selected ground, with uncertain transfer to other rocks and regions (`experiments/deep_store.yaml`, `GAP 31`).

### 5.4 Water table

**One store for each cell, drained by its stream:** a linear reservoir with a recession time of 45 days. With $S$ in mm over stream level and $G$ the net gain from all habitats:

$$\frac{dS}{dt} = G - \frac{S}{45\ \text{days}}, \qquad \text{level} = \frac{S}{1000\,S_y}$$

$S_y$ is specific yield, the share of the ground that drains (Johnson 1967, table 29). The 45 days is from Brutsaert (2008), who gives 45 ± 15. The step is solved exactly.

**The table has a cap**, where the whole place would be saturated: $S \le 1000\,S_y \sum_h a_h z_h$, with $a_h$ a habitat's share of the land and $z_h$ its height over the stream. What would lift it further goes to the stream in the same step. The cap uses the mean height, so low ground can be under water while the table is still below it.

**The table can fall below the stream, and then the stream feeds the ground without limit.** At the fen it does so on balance in 92 % of 76 recorded years, lending 111 mm a year under closed forest. At Newark the figures are 82 % and 42 mm, on the coast 68 % and 46 (`experiments/water_budget.py`).

**The stream can be given a limit.** wold has five levels of the water table, by name, and three of them have a stream to draw on. A map given `shore` works at `limited` and not at `lent`, but with no fading of the reach, which stays the whole square:

| Level | Where it is used | What the stream lends | River's own level under the bank | Sea's floor |
|---|---|---|---|---|
| `river` | single places | all that is asked | yes | yes |
| `limited` | single places, with trees | what it carries that month, to the share of the land it reaches; the bank takes first | yes | yes |
| `limited`, by `shore` | maps of today's ground with river lines, since 26 December 2026 | what it carries that month, after the squares upstream have taken theirs, to the whole square; the bank takes first | yes | yes |
| `lent` | **other maps, and so every national run in this report** | what it carries that month, after the squares upstream have taken theirs, to the whole square | **no** | **no** |

At `lent`, then, the bank is watered from the shared table like other ground, a stream reaches all of its square, and nothing holds the table up to the level of the sea. Where a run is given peat grown through time (8.1), squares the sea backs up take water without limit instead, and their floodplain trades water with its river at the river's level. In a run of today's ground no such square is marked. What the missing rules would move is in 5.4.1. `shore` adds floor and bank to a map run. Since 26 December 2026 it is on for runs of today's ground that are given the river lines; runs made before then are without it unless they name it.

**On a map the water is handed down.** Squares are worked from the hills to the sea, month by month. What came to a square, less what it took, plus what it gave, comes to the next one down, which the largest stream of each square names. Over 15 recorded years this cuts what the Fens take from their rivers in summer from 11.5 to 1.7 m³/s, and changes nothing in Wales or the Highlands (`experiments/river_pass.py`). That run, and all runs with trees quoted in this report, read an earlier file of river lines, `britain-280331b6`. It has the same rivers and differs only in their months of flow, which such a run reads for no river but those that come in over the edge of its box. On a box that cuts the four great rivers of the Fens the two files put summer water within 0.0002 m of each other (`experiments/fens_networks.yaml`). There are no days on the way, and a river is one square wide (`GAP 27`).

At single places in level `limited` the reach fades as $e^{-x/L}$ with distance $x$, and $L = \sqrt{K_s D t / S_y}$ is 25 to 60 m, for assumed $D = 5$ m and $t$ = half a year (`GAP 2`).

The flow a stream carries swings with the year's weather as it does for the country as a whole: in the driest month of twenty it is 0.20 of the mean, where 36 gauges have 0.16 to 0.19 (`experiments/dry_months.py`).

**By the sea the table has a floor** (`sea_floor`), at levels `river` and `limited`: it falls no lower than mean sea level, taken as 0 m over Ordnance Datum, and the sea gives what that needs. The tide is taken to reach squares that hold tidal water, and squares whose ground lies on the mean under the sea, as if there were no walls or pumps. That is 8.8 % of the squares with land (`experiments/sea_squares.py`). At Holkham, under grass, summer water then lies 2.55 m down and never more than 2.86; without the floor, 4.07 and 5.44 (`experiments/sea_level.py`). Salt, the daily tide and floods by the sea are left out.

**What the ground under the soil carries** (rule `measured flows of the ground`). Rocks and loose covers are sorted into 27 and 15 units, finer than the classes of 4.7. Each has a flow from tests. Rock has a transmissivity $T$, what a metre of its width passes sideways, m² a day. Loose cover has $T = K\,D$, with $K$ its conductivity, m a day, and $D$ the metres of it that are wet, 10 (assumed) or 2 for peat, hillwash and brickearth. What it lets *down* is told apart where tests do so.

| Ground | $T$ of rock, or $K$ of cover | Source |
|---|---:|---|
| Permo-Triassic sandstone | 206 | Allen et al. 1997, 763 sites |
| Old Red Sandstone, Scotland; Wales | 61; 14 | Graham et al. 2009; Jones et al. 2000 |
| Millstone Grit; older hard rock | 26; 19 | Jones et al. 2000 |
| Mercia Mudstone | 0.1 | Hobbs et al. 2002 |
| London Clay and the other soft clays | 0.003 | Dixon et al. 2018; Chandler et al. 1990 |
| glacial sand and gravel; river terrace, as glacial | 3.4 | MacDonald et al. 2012, 8 sites |
| till, sandy; clayey | 0.027; 0.0025 | MacDonald et al. 2012, 13 sites; Klinck et al. and Wealthall et al. |
| chalk, limestone; other sandstone; river mud, peat | 100; 20; 1 and 0.5 | assumed |

Most rock values are middles of pumped holes, which are sunk where water is hoped for, so they lean high. The Scottish values for cover come from one county, Moray. **Today's water does not use this rule.** Peat grown through time does (8.1), to tell where rain cannot get away, and so does a map of tight subsoils that can be asked for by name.

**Rise.** Water rises from the table to the foot of the soil, $z$ m above it, at no more than (Gardner 1958):

$$q = K_s \left(\frac{\pi/n}{\sin(\pi/n)}\,\frac{h_b}{z}\right)^{n}, \qquad n = 2 + 3\lambda, \quad q \le K_s$$

$K_s$ is saturated conductivity, $h_b$ bubbling pressure and $\lambda$ the pore-size index, by texture (Rawls et al. 1983, whose printed conductivity is half the full one and is doubled here; Rawls et al. 1992, secondhand, as Landlab tabulates it). In silt loam that is 8 mm a day over 1 m and 1.3 over 2 m; in clay, 2.5 and 0.4 (`experiments/height_need.py`). Of the textures that the parent material map names for a square (section 4.7), the engine takes the first, or the coarsest where yearly rain is over 800 mm. Where none is named, and on ground a river laid, it takes one by rock and loose cover (`GAP 9`). It puts 74 % of measured topsoils in the right one of three groups; the rock and cover alone, 33 %; always saying sandy, 79 % (check 4.2). Rise only meets demand the soil could not. It never refills the soil (`GAP 10`).

**Held floodplain water** (`held_floodplain`), a perched table that drains sideways as a slab does (Dupuit and Forchheimer's assumption). Soil tubes at five floodplains (House et al. 2016; Stutter et al. 2026) show summer water 0.2 to 0.9 m under the ground, and a table that falls to the stream puts it 1.7 to 3.4 m down (`experiments/floodplain_level.yaml`). So floodplain soil has a floor at its foot. Water over it leaves only sideways, in a time of $4 S_y L^2 / (\pi^2 K D)$, where $L$ is half the floodplain's width along one kilometre of river and $D$ the soil's depth. $S_y$ and $K$ are those of the soil's texture, so no number is fitted. At two floodplains not used in choosing the rule, the mean miss is 0.36 m, against 2.0 m where the soil drains to the table. It is too wet in winter at three of the five, by 0.35 to 0.55 m. wold's figures are for floodplain squares near four of the sites, whose own coordinates are not published.

**Fen.** Mapped peat where rain does not exceed evaporation is fen. On its floodplain and valley floor, with or without trees, a floor lies at the foot of the soil and lets nothing through. The peat holds 0.33 of its volume for plants (JP069, table 14) and yields 0.12 (West Sedgemoor on the Somerset Levels, 0.10 to 0.14, Gilman et al. 1990, secondhand). While there is room above the floor the stream gives up to 10 mm a month (Catfield Fen, Gilvear et al. 1997), and never more than it carries. Water above the surface runs off. The 10 mm is one site's and provisional: with grass, the summer level at Wicken is right to 0.05 m and the winter level 0.33 m too deep (`experiments/wicken.yaml`). These rules hold the right depth of water where a floodplain or fen is, and do not say which ground is one: land that the floodplain rule keeps wet holds mapped fen off peat at 3.0 times the rate of other land, the lowest ground of the same area at 3.2 (`experiments/seepage.yaml`, England, building squares, by 50 m pixel).

**River under the bank** (levels `river` and `limited`). Under the riverbank the water stands at the river's level, whatever the shared table does. The bank draws from the river and drains to it. By default the river does not rise or fall with the season. A monthly level can be given instead. With one made from runoff, seven banks were tested without trees: six stay fully supplied, and at Newark, where the bank is 2.9 m high, a third of years become too dry for alder. Summer flow in that test comes from one 45-day store with no deep groundwater, so summer levels are probably too low (`experiments/river_stage.py`, `GAP 7`).

#### 5.4.1 What maps leave out, measured

**In runs of today's ground**, with no peat or sea grown.

The three rules that `lent` lacks were added one after another, in the order of the table, on 9,587 squares in five boxes with coast and large rivers: the Wash, the Humber, Somerset, Lancashire and the Broads. Ten recorded years, crowns at 0.9, today's peat (`experiments/map_shore.py`). Change of the mean depth to water, m, minus being nearer the surface:

| Rule | Ground | Summer | Winter | Squares moved over 0.1 m in summer, all rules so far |
|---|---|---:|---:|---:|
| River's level under the bank | bank, off the tide | -0.43 | -0.31 | 51 % |
| | bank, tidal squares | -0.14 | +0.01 | 36 % |
| Sea's floor | floodplain, tidal squares | -0.38 | -0.43 | 36 % |
| | valley floor, tidal squares | -0.91 | -1.04 | 51 % |
| | lower slope, tidal squares | -0.15 | -0.19 | 22 % |
| Reach of the stream | floodplain, off the tide | +0.08 | +0.12 | 30 % |
| | valley floor, off the tide | +0.05 | +0.08 | 13 % |

Other ground moves by 0.02 m or less. So in such runs water lies too deep under tidal ground and under riverbanks, by the model's own rules. The drought index moves by 0.04 on banks and 0.02 on tidal valley floors. The tide reaches 21,178 squares, 8.8 % of those with land, and they hold a tenth of all floodplain and valley floor. Banks lie in 152,680 squares and are 0.7 % of the land.

**In runs through time**, where the sea already feeds the squares it backs up, the same rules move little. In the last century the floor lifts summer water on tidal valley floors by 0.16 m and on floodplain not at all; 6,000 years ago it moves nothing. The river's level makes banks a little wetter in summer and drier in winter: off the tide 0.03 to 0.08 m nearer the surface in summer and 0.01 to 0.12 m further from it in winter. On tidal banks the winter fall is 0.11 m in the last century and 0.61 m 6,000 years ago, the largest move of all. The drought index of banks off the tide falls by 0.03, since a bank that may draw on its river alone runs short in dry summers. The sea of old dates is here moved by the change of high water, not of the mean sea, which differ by up to 0.7 m at 6,000 years ago in the Wash. What trees would make of it was not tried (`GAP 28`).

**Wetness** is the share of roots below the water: $0.966^{100 z}$, where $z$ is here the depth of the water in m. weald reads it as waterlogging. In wold, waterlogged roots still draw water at the full rate.

### 5.5 Slope wetness (tiles only)

The tiles also carry a wetness for weald's one-way coupling, from the slope and the land above it:

$$w = \min\!\left(\frac{R\,a}{T \tan s},\ 1\right)$$

$R$ is runoff, $a$ the area drained per metre of contour, $T$ transmissivity (adapted from O'Loughlin 1986 and Montgomery and Dietrich 1994, who have the sine of the slope where O'Loughlin and this have the gradient; at 20° that is 6 % less). $T$ is assumed: 5 to 100 m² a day by rock. Trust the pattern, not the level. The engine does not use it.

## 6. Weather and storms

### 6.1 Recorded years

**How drawn weather is made.** Let $x_{ym}$ be the record in year $y$, month $m$, and $\hat x_{ym}$ its straight-line trend. Then

$$T = \bar T_m + (x_{ym} - \hat x_{ym}), \qquad P = \bar P_m \, \frac{x_{ym}/\hat x_{ym}}{\langle x_m/\hat x_m \rangle},$$

with evaporation treated as rain is. $\bar T_m$ and $\bar P_m$ are the average climate above. Departures average to nothing, so variability does not shift the mean. A year keeps its twelve months. Years are dealt in runs of five that follow each other in the record, so that cold years clump as they do in the long English series. All are dealt out before any comes again.

**There are two spans of record.** Single places deal from the 76 years 1950 to 2025. Runs over maps (`Dealt`, for `MapGround`) deal from 40, 1971 to 2010, the years for which the Met Office's grid has every field that evaporation needs. So trees on a map, today's or through time, never meet the summers of 1959, 2018 or 2022. What the shorter span does to trees has not been measured (`GAP 16`).

**Rain swings as gauges do.** At seven British stations held back, the grid's half-year rain has 0.97 to 0.99 of the gauge's spread between years; TerraClimate's has 0.80 to 0.87 (`experiments/rain_grid.py`). These gauges are probably among those the grid is made from.

*What this leaves out:* years worse than the record never come, and dry years do not cluster more than by chance (`GAP 16`). TerraClimate's evaporation is Penman-Monteith, and its ratios are put on a Thornthwaite mean (`GAP 12`).

### 6.2 The year's strongest gust

**One storm a year strikes the whole map.** The gust is the strongest 3-second one of the year, at 10 m over open ground. A place's 50-year gust is

$$G_{50} = 1.52 \times 1.04\; v(x, y)\,\frac{1 + g + 0.566}{1 + 0.566}$$

$v$ is the UK wind map's 50-year 10-minute mean at sea level, 21.5 m/s around Oxford and 30 in Shetland, read by eye at the corners of the 100 km grid (SCI P394, figure 5.1). 1.52 turns that mean into a gust over open country (EN 1991-1-4). 1.04 is what ERA5, set right by German stations, asks for over the map. $g$ is how much faster the mean wind blows for the shape of the ground, taken for each habitat in a cell: zero on flat land and in valleys, and at most 1.2. 0.566 is the part of a gust that comes from turbulence, which a hill does not raise.

Each year draws one number $p$, evenly from 0 to 1, for all places at once:

$$G = G_{50}\left[1 + 0.075\,\big(y(p) - y(0.98)\big)\right], \qquad y(p) = -\ln(-\ln p)$$

0.075 is fitted to the curves of three stations in Forestry Commission Bulletin 114, figure 2.12, read by eye. They give 0.071 to 0.080.

**Height above the sea adds nothing by itself.** What counts is standing above the land around. Against pairs of German hill and lowland stations the building code's rule, 0.1 % more wind for each metre of altitude, gives 28 % too much above 700 m. The hill's shape alone, with nothing fitted, is right on average and typically 11 % out on 14 hills kept back (`experiments/hill_pairs.yaml`). The code's rule stays as an option.

**The wind over low ground is the weak part.** The curves of Larkhill, Eskdalemuir and Tiree, read by eye from an older figure, are 10 to 13 % windier than the model (`checks/c5_4_low_gusts.py`). The code's rule comes closer at the two inland ones. Fourteen Dutch and Irish stations by the sea side with ERA5: they are 0.98 to 1.00 of it (`experiments/sea_wind.yaml`). On the outer Atlantic coast two of four stations are 8 to 10 % windier than ERA5, so runs there should also be made with the wind 10 % higher. Between 4 and 17 % over the map, the years between damaging gusts on a hill change three- to fivefold (`experiments/hill_storms.py`).

*What it leaves out:*
- Shelter behind hills, open coasts and wind direction (`GAP 21`). A deep glen gets the wind of flat land.
- Any link between a year's storm and its rain.
- The size of a storm (`GAP 22`). One draw suits a map some tens of kilometres across, not all of Britain.

## 7. Soil acidity and nitrogen

### 7.1 Soil acidity (runs alone)

**Bases are counted; pH follows.** Each year, in each of two layers (top 0.2 m, and below):

$$B_{t+1} = B_t + \text{litter} + \text{air} + \text{weathering} + \text{dissolved carbonate} - \text{uptake} - q\,[BC]$$

$B$ is exchangeable bases (eq/m²), $q$ drainage (m a year) and $[BC]$ bases in the draining water (eq/m³). Three relations close it, all from the VSD model (Posch et al. 2003):

- *Exchange* (Gapon), $E_B$ being the share of exchange sites (the cation exchange capacity, CEC) held by bases:
$$E_B = \frac{1}{1 + \left(K_H[H] + K_{Al}[Al]^{1/3}\right)/\sqrt{[BC]_{mol}}}, \qquad [BC]_{mol} = \frac{[BC]}{2000}$$
  Here $[H]$, $[Al]$ and $[BC]_{mol}$ are in mol/l. The 2000 turns eq/m³ into mol/l for bases of charge two. The two constants are Gapon's, by soil group.
- *Charge:* $[BC] = [HCO_3^-] + [\text{organic anions}] - [H^+] - 3\,[Al^{3+}]$, all but aluminium in eq/m³ and aluminium in mol/m³, so that three charges go with each, plus bases that balance sea salt and strong acids.
- *Aluminium* as a power of $[H^+]$, by soil group.

A solver finds the pH at which held, drained and taken bases add up. **What we added to VSD:** a second layer, litter and uptake, carbonate, and calcite as an upper limit to pH.

**Organic acids** follow Oliver et al. (1983; Mapping Manual 2004, eq. 5.47). A second set (Santore) carries a tenth of the charge at pH 4. We chose Oliver's because it fits soil water from two Scottish podzols. That is a choice on two sites, not a validation.

*What it leaves out:* podzol formation, humus build-up, nitrogen, and any effect on the trees. The carbonic acid constant is fixed at 8 °C, while calcite's follows the site's temperature (`GAP 13`).

**Nitrogen is a fixed table, not a process.** For ground never farmed, wold gives a low, middle and high supply (kg N/ha a year) by kind of ground (`params.NITROGEN`). *This table is mostly guesswork.* The middles are 60 on sand, 80 on chalk and till, 90 on limestone, clay and hard rock, 120 on river-laid ground, 85 in fen and 10 on bog. Only sand and hard rock rest on two or more measured woods, all of them abroad or read at second hand. On a bog the 10 is an assumption that matters to trees. The engine gives trees no figure at all off bogs; a tree model must be told to use the table. Nitrogen from polluted air is not added (`GAP 24`).

## 8. Through time

### 8.1 Peat that grows (runs through time)

**The ground can change during a run.** Area, soil depth, height, texture, distance to a channel and what is bog are the engine's state (`Engine.ground`). `reshape` changes them between steps. Each habitat keeps its water; what the new ground cannot hold runs off and is booked.

**Growth.** Bog plants make $60.06\,T^{1.134}$ g/m² a year, $T$ the mean temperature in °C, adapted from Swinnen et al. (2019, eq. 7), a fit at Moor House. Their term for how wet the ground is has been left out. Litter rots slower the more of it has rotted, $dm/dt = -k\,m^2/m_0$, $m$ being what is left of $m_0$. For bog plants $k$ is 0.22 a year, our mean of Frolking et al. (2010, table 1): 0.55 of moss at 0.09 and 0.45 of other plants at 0.37. For the sedges of fens it is 0.57 (the same table). Part of it is roots, laid down through the depth they reach: 0.80 of the growth of sedges, and 0.28 of a bog's. What passes from the loose upper peat (acrotelm) to the old peat below (catotelm) depends on how long it lay above the water, with fresh litter at 50 kg/m³. Under the water litter rots on at 0.3 of the best rate, falling by e every 0.3 m. Old peat rots at $10^{-4}$ a year in water (Clymo 1984) and at 2.15 % a year where it is dry (Swinnen et al. 2019). *These two do not belong together.* Swinnen and others fitted the 2.15 % along with 0.24 % a year in water, 24 times faster than Clymo's. The pair is ours, and it lets bogs grow deeper than either paper's own would. All rates are for 10 °C, move with temperature as in Swinnen et al., and stop where the year's mean is under −4 °C. Peat weighs 128 kg/m³, with a scatter of 63 among the 35 samples it is the mean of (Swinnen et al. 2019).

The historical runs here used half the stream-to-divide length for mound drainage on tight ground and peat. The correction in #77 slows this part of drainage fourfold at fixed head. The historical scores stand as run.

**Start.** A square begins as 0.5 m of mineral soil (assumed by Swinnen et al. too), its texture that of the rock or drift, and with no peat. Where the ground (its measured flows, section 5.4) can carry away less than rain leaves over from evaporation, the soil has a floor at its foot and water stands on it. A square is bog from 0.1 m of peat. Bogs drain down their slope as well as to the stream. Peat can also wash off them, 3 t/km² a year in the runs shown here. That is a round number for six catchments under whole vegetation, 1.1 to 5.5, whose middle is 3.35 (Li et al. 2018; Pawson et al. 2008). Worn or ploughed bogs in the same tables lose 10 to 110.

**Fens and the sea.** The sea's level and tides each thousand years (Scourse et al. 2024) hold up the rivers that reach it, over beds as they are today. A fresh river meets the sea halfway between its mean level and high water of spring tides. A floodplain trades water with its river both ways. Where the river stands over the ground, sedges and reeds lay peat under up to 2 m of water, and silt fills the ground at up to 5 mm a year, less by e for every 25 km from the mouth. Peat 1 m over its river lives on rain, as a bog.

**The slow clock.** The ground moves once a century, after 20 years of water worked in 20 steps a month. The litter of those years is averaged, not their water: it falls off so fast with depth that wet years bring most of it. Against moving the ground every ten years, 99.4 % of squares are alike in being bog or not, and nine depths in ten are within 1.9 % (`experiments/peat_nation.yaml`).

**Climate.** Each month's change since then comes from a climate model, laid on today's averages by way of the measured step from 1901–1930 to 1981–2010, with straight lines between dates. Wet and dry months are drawn on top. The default is HadCM3's snapshots every thousand years (Beyer et al. 2020). Other past climates exist, and the usual one has artefacts. Seven of its dates carry a correction borrowed from other dates, so the same snapshots are also run without those. With all of them there is a hot, dry 7,000 BP, a cool, wet 11,000 and, in the south-east of England, a wet summer at 9,000: on Breckland the rain of May to September then falls 119 mm short of evaporation, and 255 mm without the seven dates (`experiments/finer_air.yaml`). These spells must not be told as history.

**Where bogs are today.** Run over all Britain at 1 km, from bare ground, wold grows bog on 29.6 % of squares, 1.56 m deep at the middle one and 0.98 m on hills. It is held against the mapped peat of 94,235 squares that took no part in making it, though the bog rule for present-day runs had been scored on them, and against a plain rule: as many of the squares where rain most exceeds evaporation. *Finds* is recall, the share of mapped peat that is found; *right* is precision, the share of what is named that is mapped. landsim, the other model here, is set beside both at equal ground.

| Bogs on the squares held back | Finds, of mapped peat | Right | Margin, and nine draws in ten of 50 km blocks |
|---|---|---|---|
| wold | 70.9 % | 45.5 % | |
| as many of the wettest squares | 73.3 % | 47.1 % | wold −1.6 points, −4.9 to +1.5: a tie |
| wold, cut to landsim's number | 69.5 % | 46.0 % | |
| landsim | 62.7 % | 41.5 % | wold +4.5 points, +1.2 to +8.4: more |
| the wettest, cut to landsim's number | 72.1 % | 47.7 % | over landsim +6.2 points, +2.9 to +10.0: more |

"Take the wettest squares" places today's bogs as well as 11,700 years of peat on wold's water. What the history adds is depth, age and spread, and each needs its own evidence (`experiments/peat_look.py`).

**How early they spread.** Which squares are bog today hardly depends on those seven dates: without them 98 squares in 100 are the same. The middle depth moves by 0.1 m. The spread before 7,000 years ago does depend on them, and is to be given as a range (`experiments/peat_sample.py`, 7,971 squares; the runs of this table wash no peat off).

| Bog, share of squares | HadCM3 | HadCM3 without the seven dates |
|---|---|---|
| 11,000 years ago | 17.4 % | 16.5 % |
| 9,000 | 27.5 % | 23.0 % |
| 7,000 | 28.8 % | 25.0 % |
| 5,000 | 29.2 % | 28.5 % |
| today | 30.5 % | 29.2 % |

![Bog through time, by the usual rules](figures/bogs-through-time.png)

*Figure 8.1. Bog grown from bare ground by the usual rules, all Britain, on Beyer's climate (CC BY 4.0). It is no better than rain at saying where bogs are, and spreads too early: a picture of what the model does, not of what happened. Numbers: `figures/bogs-through-time.csv`.*

![Share of squares that are bog, by three sets of rules](figures/bog-spread.png)

*Figure 8.2. How much of Britain is bog hangs on the rules more than on the climate. Lines and points are of the same 7,971 squares. Numbers: `figures/bog-spread.csv`.*

The oldest radiocarbon dates of 208 British peats, also of the building part, can show a climate to be late, since a date means peat by then. They cannot show it to be early, as most are not from the base of the peat. Where wold has peat today, it has it by the date at 93 % of them under HadCM3 and 92 % without the seven dates (`experiments/peat_dates.py`; dates from Payne et al. 2016, calibrated by Reimer et al. 2020).

Dates from the base of the peat show that wold cannot tell when a bog began. Against 27 dated bases in 14 places, all of the building part and looked at before, its starts are 5,130 years out on average, and 4,400 years too early in the middle place. One age given to every bog in Britain is 2,030 years out (`experiments/bog_mark.py`, output in `bog_mark_time.txt`). Nor does it tell which dated peats had begun, against ground 10 to 50 km from them: it does so no better than chance, and no better than the rainiest squares do (`bog_mark_place.txt`). Soils that clog with age, water that drains to the nearest hollow and squares worked in five parts were tried, and all fail the same test. They start bogs 1,200 to 2,300 years too late in the middle place, because many places never get one.

A further building run lets young soil drain quickly at first, then approach the rate of old soil. A bog can spread from the slowest draining fifth of a square to the next. Together these changes gave all 14 places a start in each of three runs. Exponential clogging alone did so in two. The middle start moved from 2,703–3,458 years before present with exponential clogging alone to 5,000–5,325 years. The shares begun by each millennium came closer to those observed, but we do not yet know whether the right bogs began first. Both options remain off (`experiments/bog_starts.yaml`).

In that run the spreading bog restores 10 cm of peat whenever it falls below that depth and the front is active. Giving peat only once as the front arrives, and passing only the time remaining in a century to the next fifth after a crossing, still gives all 14 places a start in each of three runs (`W1` 857, 1,071 and 1,286 years from whole counts of places, against 2,429, 2,286 and 2,429 for exponential clogging alone) and clears all three building peat-map marks across 7,971 squares (16.9–17.1 % cover, +7.7 to +7.8 points over the wettest ground, +7.4 to +7.9 on deep peat in England and Wales). The first depth comparison used the second part of the peat map as well as the first to select building probes. With both map and probes confined to the building part, the model grows bog at 101 of 150 probes, with middle depths of 0.80, 0.64 and 0.80 m against 0.57 m observed there. Increasing litter decay on raw soil before a bog forms (`raw_k` = 0.37 a year, Frolking et al. 2010, table 1) brings probe depth to 0.57–0.59 m and reduces the share of starts at least 9,000 years old. Doubling slope drainage brings median depth to 0.53–0.62 m. In seed 0 it also cuts bog cover on cool slopes of at least 20° from 26.6 % to 14.6 %, against 13.7 % mapped. Only seed 0 was scored by slope. Restricting the unclogged clay rule to `clayey_till` brings the national median start from 8,650–8,750 to 5,950–6,250 BP. All three changes drop national bog cover to 13.7–14.4 %, under the 15.2 % floor. Both faster litter decay and doubled drainage worsen timing across the 14 places (`experiments/bog_starts.yaml`).

No model at 1 km could be told the date of a single bog. By dates of the building part, cores from one bog are 2,300 years apart in the middle, two bogs in different places 2,650 (`experiments/bog_dates_apart.py`). What can fairly be asked is the share of bogs begun by each date. There wold has 79 % begun by 6,000 years ago, where 43 % of the dated places of the building part had.

**Depth.** Hill bogs are 0.98 m deep in the middle, and the middle of 81 probes of the building part on hills with mapped peat is 0.68 m: too deep. In the Fens peat is thin and late on today's ground, since the silt that lies there now keeps the sea out.

**A second set, for runs with trees.** The bogs above cover too much ground, and no tree stands on them, so a second set can be had by name (`experiments/bog_set.py`). A square's dry ground is worked in five equal parts, each with its own way to the nearest hollow and its own slope, as cut from the 50 m ground. Soils clog with age, and tight rock or drift under a part keeps its water in. Moss and other litter rot apart. With trees, the parts that hold peat are a class of ground of their own.

| 7,971 squares; ranges over blocks of 50 km | Bogs above | Second set | Mapped |
|---|---|---|---|
| Bog, share of all ground today | 28.0 % | 15.4 % (12.4 to 18.9) | 17.6 % |
| Bog, 6,000 years ago | 26.3 % | 8.3 % (6.6 to 10.2) | |
| Mean miss of 27 dated bases | 5,130 years | 4,091 years | |
| Middle place begins | 4,400 years too early | 3,100 years too late | |
| Right, over the rainiest squares | | −0.8 to +11.5 points | |

The second set fails for time, too late; it is nearer the mapped amount of bog, and is not shown to beat rain on where bogs are. The choice matters to woods. In three boxes of 10 km the stand after 600 years goes from 1 to 26 m²/ha in the Lake District 6,000 years ago, from 15 to 19 on Rannoch Moor and from 25 to 33 in the Fylde, nearly all of it on ground set free of bog (`experiments/peat_early.yaml`). Early in the Holocene the first set gives too little wood and the second too much, so a result that hangs on it needs both.


**Peat grown on finer cells.** A fine window can use `Grown.cells` to map its cell-grown peat directly. Each fine cell is bog as a whole where its own peat meets the threshold. In two 100 m windows around Arran and Rannoch, cell-grown peat put about one in ten bog boundaries on kilometre lines, near the share expected from the grid alone. Both rules met the boundary mark. The working rule missed its mark for the largest change in any square's area, at about 0.05 against 0.04. This test kept the observed peat map closed. It ran with a rate for marsh clay that has since been mended (2.5). It measured the imprint of the grid, with accuracy of bog location and initiation still open. See `experiments/bog_by_cell.yaml`.

### 8.2 The coast through time

**Land is what stands above the sea of its day.** For each century, a square of 1 km is sea if its height is under the sea's level there and the sea can reach it from the edge of the map (`wold.history.coast`; `experiments/coast.yaml`).

- *Height* is that of the national store where there is land today, and of GEBCO's 2024 grid of the sea floor elsewhere.
- *The sea's level* by thousand years and place is that of Bradley et al. (2011), as the PALTIDE data give it (Scourse et al. 2024; CC BY 4.0), with straight lines between dates.
- *What is left out.* The sea floor is today's. No bank, mud or cliff has moved, so where the sea has laid mud since, the model floods the land too late or too early by an amount nobody has measured here.

Land nearer to Britain than to Ireland, Man or the Continent, against today's (`experiments/coast.py`):

| Years ago | 11,000 | 10,000 | 9,000 | 8,000 | 7,000 | 5,000 |
|---|---:|---:|---:|---:|---:|---:|
| Land, times today's | 1.29 | 1.21 | 1.16 | 1.09 | 1.04 | 1.02 |

![Land that is sea today, at four dates](figures/coast.png)

*Figure 8.3. The coast by this rule on the national map, which ends in the North Sea; land beyond its edge is not drawn. No dated shoreline has been set against it. Today's land: Contains OS data © Crown copyright and database right. Sea floor: GEBCO 2024. Sea level: PALTIDE (CC BY 4.0). Numbers: `figures/coast.csv`.*

**When Britain was last joined to its neighbours** was worked out on a wider map, as far east as Denmark (`experiments/frontier.py`). The range is for a sea 3 m lower to 3 m higher and at spring tide; the 3 m are assumed.

| Side | Last joined, years ago | Range |
|---|---:|---|
| south, Land's End to Dungeness | 10,400 | 10,100 to 10,900 |
| south-east, to Lowestoft | 10,300 | 10,100 to 10,700 |
| east, to Duncansby | 8,900 | 8,600 to 9,500 |
| west, to Ireland | not since 11,700, where the runs begin | |

*No dated shoreline or parting has been set against these.* The tide has cut the strait of Dover deeper since it opened, which would make the true parting later than this. Mud laid in the North Sea would make it earlier.

### 8.3 Land the sea has taken

**Some 65,000 squares of Britain at 11,700 years ago are sea today.** A run can start on them, by name. What they were like is a guess (`wold.history.drowned`; rule `land the sea has taken`):

1. *Height* is the sea floor's.
2. *Drift* is what the BGS map of the offshore Quaternary at 1:250,000 says of the uppermost unit laid before the ice was gone; else the material on BGS's offshore factor map; else that of the nearest square with a name. Mud and sand laid since the ice are passed over.
3. *Everything else* is borrowed whole from one square of today's lowland, under 100 m: habitat shares, slopes, soil, rock and heights over the stream. The lender is drawn from the 30 or so squares nearest in slope on the same drift. No lowland today is clay of ice lakes, so that borrows from any lowland but ground laid since the ice.
4. *Climate* is that of the nearest land.

**Between 13 and 28 % of the drowned land comes out as floodplain,** against 9 % of today's land. The range is for how far the sea has smoothed its floor: 28 % as the floor lies, 18 % if it was 0.1° steeper before, 13 % if 0.2° (`experiments/coast.yaml`).

**No river is known there.** Old channels were sought in the shape of the sea floor and not found (chapter 13). So water passes from each square to the lowest beside it.

*What it can and cannot carry.* It lets trees and beasts walk in over ground that is gone. Its woods, bogs and floods are not evidence of anything. It has never been scored, and stores that hold it stay on the machine that made them.

## 9. Under a forest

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

A wold test checks that the two ForClim one-layer buckets agree, in the average year, to a relative $10^{-12}$. Nothing checks the 0.3 m layer, the 0.4 open-ground demand or the PET against each other (`GAP 14`).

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

## 10. Does it work?

### 10.1 Every check

**The evidence is mixed.** Of 25 checks 11 pass, one passes in part and 13 fail. How much water rivers carry in a year, and where they run, mostly holds; their width, depth and level do not. The height of low ground holds and its slope does not. Runs of dry and cold years hold, as do gusts on German hills; gusts on British low ground do not. Water in the soil, wet ground, and what the soil is made of mostly fail.

**How to read the table.** Places were dealt by chance into a building part, a test part and, where there are enough, a sealed part that no one has opened. Rules were made on the building part. The scores are of the test part, or of all places where the check has no parts. *Looks before* says how often the same test part had been scored by earlier versions; it was then read once more, all sixteen checks that have one together, at the frozen evaluation version (Appendix D), and nothing was changed for what came out. The counts for 3.1 and 3.2 hold one look made outside the checks, for the rule of how a river's months are made. After a look a test part is no longer fresh, so a pass on it means that the rule still holds, not that it is proved. *Changed after a look* names what was. In one case, winter against summer flow, a pass followed two failures on the same gauges. In another, days over the bank, the test part itself chose the rule. The *simplest rule* is one number for all, the commonest class, or luck. The marks are the project's own, set before the first look but where the table says otherwise.

**The sealed part is still shut.** Where a check has 30 places or more, a tenth were put away, to be opened only for a release or a claim that is published, and the result kept whatever it says. None has been opened for version 0.1.0. Every score here is therefore of places already open, most of them looked at before, and a pass on a sealed part would be stronger evidence than any in this table. With 13 of 25 checks failing, the sealed places are worth more to a later version that mends them.

"Judged by" names what wold was measured against, not another model; section 1.1 says more, and why lidar is there.

| | Check | Judged by | Score | Asked | Simplest rule | Places | Looks before | Changed after a look | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | No water or soil bases go missing | its own sums | 2 in ten thousand million | to rounding |  |  |  |  | pass |
| 0.2 | The same run gives the same answer, alone, in a batch or cut in pieces | its own second run | exact on 80 made-up places | exact |  | 80 |  | rivers cut from a box have not been compared with the national run | in part |
| 0.4 | Every number has a source or is marked as assumed | its own records | none without a record; half of all assumed | all |  |  |  |  | pass |
| 0.5 | The licence follows from the data used | the licences of its sources | no source at fault | all |  |  |  |  | pass |
| 1.1 | Height of low ground, on pixels of 50 m | lidar, England | 94 % of pixels within 1 m | 90 % |  | 10,000 pixels | 2 |  | pass |
| 1.2 | Slope of the ground, on pixels of 50 m | lidar, England | slopes on low ground come out 1.17 times too steep; within 2 % elsewhere | 1.10 on every kind of ground |  | 125 squares | 2 |  | **fails** |
| 1.6 | How high the ground beside a river stands over its water | lidar, England | 0.78 m out in the middle | 0.5 m | 1.23 m | 986 pixels | 5 | which way rivers run. After the frozen run, what the check scores: 0.66 m by the evened beds that cuts use; it fails either way | **fails** |
| 2.2 | Which squares are peat today, as wold tells it from the geology map | the peat maps of England, Scotland and Wales | finds 32 %; 83 % of those named are right | 80 and 70 % | 18 and 47 % | 16,357 squares of peat | 5 | nothing that is in use | **fails** |
| 2.4 | How deep the water lies in summer, in three classes | wells dipped by hand, England | 72 % right | better than always saying deep | 75 % | 330 wells | 7 | the mark; and a fault in the check | **fails** |
| 2.5 | Depth of peat where there is some, as wold tells it from maps | peat probed in the field, England | 1.65 times out in the middle | 2, and better than one depth for all | 1.79 | 1,229 squares | 3 |  | pass |
| 3.1 | Yearly flow of rivers | river gauges, Britain | 96 % within a factor of 2 | 95 % | 63 % | 197 gauges | 13 | which way rivers run; how months are made | pass |
| 3.2 | Winter flow over summer flow | river gauges, Britain | 1.19 times out in the middle | 1.3 | 1.25 | 197 gauges | 12 | the rule itself, twice, after failing at 1.68 and 1.35 on these gauges | pass |
| 3.3 | Width of rivers | river surveys, England | 64 % within a factor of 1.5 | 70 % | 33 % | 933 sites | 9 | the rule, after a first 32 % | **fails** |
| 3.4 | Depth of rivers in summer | river surveys, England | 46 % within a factor of 1.5 | 50 % | 40 % | 793 sites | 9 | the mark, from 70 %, after a first 32 % | **fails** |
| 3.7 | Days a year a river stands over its bank, by a rule of rock and season | river gauges, England | 1.51 times out | a fifth better than one number | 1.48 | 89 gauges | 4 | the rule was dropped for one number, 2.2 days, because it failed here | **fails** |
| 3.13 | Rivers in the right place, joined in the right order | the river map that wold is steered by | 96.4 % of length within 100 m | 95 % |  | 712,691 pixels |  | its rule, after a first score. Mapped rivers steer the routing, so this tests following and not finding | pass |
| 3.15 | Rivers run the way the map's arrows point | the river map that wold is steered by | 0.23 % of length against the arrows | 0.5 % |  | 82,327 links |  |  | pass |
| 4.1 | Soil as shallow, gleyed, peat or deep | soil profiles, Britain | deep and peat mostly right; none of 41 gleyed soils found | 2 in 3 of every class |  | 101 profiles | 3 | peat made a class of its own | **fails** |
| 4.2 | Topsoil as sandy, loamy or clayey | soil profiles, Britain | 35 % right in the worst class; 74 % over all | 2 in 3 of every class | 79 % over all, by always saying sandy | 241 profiles | 3 | texture now comes from the soil map; before, 17 % in the worst class | **fails** |
| 4.5a | How deep trees root | measured roots, north-west Europe | 39 % within a factor of 1.5 | 50 %, and 10 points over the species alone | 37 % | 137 trees | 3 | the mark, from two in three, after a first 39 % | **fails** |
| 5.2 | Runs of dry and cold years | English weather records since 1766 | 16 of 16 measures within wold's spread | all | 15 of 16 | 16 | 4 | measures were added after a first pass | pass |
| 5.4 | Strongest gust in ten and in fifty years, British low ground | the published gust curves of three weather stations | 13 % out at the worst of three stations | 10 % | 12 % | 3 stations |  | the spread between years was fitted to these stations | **fails** |
| 5.5 | Strongest gust on hills, in Germany | weather stations, Germany | 11 % out, typically | 12 % | 26 % | 14 hills | 6 |  | pass |
| 6.11 | Choke points for a walker stay put when pixels grow from 50 to 100 and 250 m | wold's own finer map | 13 and 11 of 20 found again | 15 of 20 | 0.5 by luck | 20 |  |  | **fails** |
| 6.12 | Choke points stay put when the box doubles | wold's own map of the smaller box | 9 of 20, 14 with 10 km of land counted round the box | 15 of 20 | 0.7 by luck | 20 |  |  | **fails** |

![Scores against their marks and the simplest rule](figures/scores.png)

*Figure 10.1. Thirteen checks whose score and mark are single numbers of one kind; three have no simplest rule and so no ring. Three do worse than their ring: wells, days over the bank and gusts. A fourth, topsoil, is left out as its mark is by class. wold passes where its point lies on the better side of the bar. Its distance from the open ring is what the model adds to a plain guess. Numbers: `figures/scores.csv`.*

**Rooting depth was fitted too closely.** It is within a factor of 1.5 at 63 % of the trees it was built on and at 39 % of the others.

`wold cards` runs them (chapter 14). Earlier scores, the forecasts and the list of looks are in `checks/test_halves.yaml`.

**Bogs grown through time** were scored once, on 94,235 squares held back, and tie with rain: 45.5 % of the squares named are right, for 47.1 % by taking as many of the rainiest (section 8.1).

**Gleyed soil** was also looked for in 2,531 pits of the National Soil Inventory of England and Wales, all from the building part. How much of a square wold has wet in winter tells them from other soils no better than luck, 0.51 where 0.5 is luck. The mean depth of its winter water gives 0.62, and flatness alone 0.61 (`experiments/pits_gley.yaml`).

### 10.2 What the test suite holds

The test suite checks these, on made-up data:

- Water balances to $10^{-7}$ mm. Over the 800-year runs with trees it is out by under $2 \times 10^{-7}$ mm (`experiments/switches.py`).
- Bases balance to $10^{-7}$ eq/m². Halving the step moves final pH by under 0.02.
- The one-store bucket equals weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain cut in pieces equals Britain cut whole, to the last bit.
- Bank and water strips have the area their rule says.
- The water table's rise agrees with a numerical integral within 2 %.
- Drawn weather has the mean of the average year.
- Every rule and number has a record of its source.

### 10.3 Other evidence

Soil moisture from the engine tracks the seasonal cycle at the 43 COSMOS-UK sites better than monthly departures. River widths work better on the three larger rivers checked than on the two upland streams. Also in the methods supplement are separate checks on acidity, fen and bog water, floodplains and gusts. They describe where the model falls short even when a rule improves an aggregate score.

<!-- supplement-only -->

**Channel width (not fitted).** Rule against mapped river (`experiments/river_width.py`):

| Place | Rule, m | Mapped, m |
|---|---|---|
| Newark, Trent | 63 | 63 |
| Glen Affric, river | 20 | 19 |
| Knepp | 5.6 | 6.3 |
| Carrifran | 3.6 | 6.2 |
| Moor House | 2.3 | 5.3 |

It is good for the three larger rivers and half the mapped width or a little more on two upland streams. Five places can show a gross error but not confirm the rule (`GAP 19`).

**Soil moisture (not fitted).** Against 43 COSMOS-UK sites, 2015 to 2022, median correlation is 0.94 for the yearly cycle, 0.61 for monthly departures and 0.75 for differences between summers. Organic soils do worse: 0.83, 0.40 and 0.61. This tests timing, not how many mm a soil holds. The three soil levels score nearly alike, so it cannot choose between them (`experiments/moisture_check.py`; water table off).

**Acidity fails in its level, and has some skill in ranking trees.**
- *Thirty years under 14 kinds of tree* in one garden in Poland (Reich et al. 2005). The run begins from 0.29 of the exchange sites held by bases, as the garden's own Scots pine plots have it, so that level is given and not foretold. How much acid came down is not known, so three guesses were run:

| Guess of acid, eq/m² a year | pH of the soil's water, less measured: mean, and by species | pH as measured in water, less measured | Base saturation, less measured, points |
|---:|---:|---:|---:|
| 0 | +1.08 (+0.45 to +1.41) | +1.73 | −6 |
| 0.1 | +0.56 (−0.05 to +0.87) | +1.24 | −16 |
| 0.2 | +0.10 (−0.45 to +0.41) | +0.77 | −25 |

- *No guess gets both right.* What Reich measured is pH in water, the harder of the two columns. Over the species the model follows base saturation with a correlation of 0.54 and pH with 0.63, and spreads them over 16 points of base saturation where 25 were measured.
- Wet, base-poor ground turns acid as it should: 4.0 to 4.8 at Ennerdale and Glen Affric, whichever tree stands there.
- **Lowland sand fails.** Thursley ends at 6.1 under pine. British heath soils measure 4 to 5 (`experiments/acidity.py`, `GAP 13`).

**A fen is as wet as its supply.** On low fen peat the ground has a tight floor, peat's storage, and up to a set amount of water a month from the stream (section 5.4). At Wicken's cell, under forest, 1950 on (`experiments/fens.py`), depth to water in m:

| Supply, mm a month | Winter | Summer mean | Lowest, median year |
|---:|---:|---:|---:|
| 0 | 1.50 | 1.50 | 1.50 |
| 10 (default) | 0.63 | 0.70 | 0.82 |
| 20 | 0.13 | 0.30 | 0.41 |
| 40 | 0.00 | 0.14 | 0.18 |

- *Consistent with other fens, not confirmed.* Chippenham Fen, 10 km away, has 0.05 in winter and 0.43 in summer, falling to 1.0 (Environment Agency, secondhand). That lies between supplies of 10 and 40, a wide gate. Spring- and river-fed fens have summer means of 0.07 to 0.23 (Wheeler et al. 2004).
- *Without a supply the fen never refills.* Rain is 557 mm a year and potential evaporation 649.
- *Wet ground does not make alder carr.* At 10 to 40 mm a month, lime, beech, elm and pine still lead and alder holds 1 to 3 % (`experiments/fens.yaml`). weald's wetness slows growth but kills no tree and stops no seedling. With every root in water all year, alder and willows reach only 12 %.
- *What sets a real fen's supply* is its springs, its river or outfall, and the land above it (`GAP 4`). The model has none of these.
- *Wicken's own levels* were foretold, then read once. Under open grass, April 2010 to March 2011, summer water stands at 0.53 m against 0.48 measured, and winter at 0.44 against 0.11. Winter fails (`experiments/wicken.yaml`).

**A floodplain not used in building.** Hunworth Meadow in Norfolk (Clilverd et al. 2013) was foretold with the options of section 13, a flood that soaks the soil and evaporation from sun and wind, and read once. Water in the one well with published depths, m under the ground:

| | 2007 | 2008 | 2009 |
|---|---:|---:|---:|
| June to September, measured | under 0.10 for most of it | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

The winters are read off a figure. All four marks were met, but they were on means of years: winters within 0.20 m, met at 0.12, and summers within 0.25, met at 0.22; a third was passed by the letter only. Single years miss by more, as the table shows. This does not prove the flood rule: the meadow was full by January 2010, before its one flood that winter. Without floods wold leaves it at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

**Correction to drainage.** The bog results below predate the correction in #63. For a strip from a channel to a divide, the mean distance to the channel is half the strip length $L$. The engine now uses the whole length in the mound term $\pi^2/(4L^2)$ for loose and deep bog peat and for soil over tight ground. Earlier runs used the mean there, giving four times the mound flow at the same water level. The slope term already used the whole length. The scores below stand as recorded.

**Bogs need more than a floor.** Six British bogs were chosen by a rule, in two sets. For each set the model's levels and a pass mark were fixed before the published levels were read (`experiments/bogs.yaml`). Depth of water below ground, m:

| Bog | Measured mean | Floor alone | Floor, loose peat and moss | Lowest of a year: measured | Floor alone | With loose peat and moss |
|---|---|---|---|---|---|---|
| *First set* | | | | | | |
| Whim, blanket | 0.11 | 0.19 | 0.09 | | 0.56 | 0.29 |
| Whitendale, blanket | 0.10 | 0.04 | 0.04 | | 0.19 | 0.13 |
| Whixall, raised | about 0.10 (middle) | 0.62 | 0.18 (middle; mean 0.23) | | 0.92 | 0.37 |
| *Second set* | | | | | | |
| Portmoak, raised | 0.22 | 0.22 | 0.15 | 0.33 | 0.59 | 0.31 |
| Cross Lochs, blanket | 0.08 | 0.11 | 0.07 | 0.18 | 0.46 | 0.25 |
| Auchencorth, blanket | 0.04 | 0.13 | 0.12 | 0.35 | 0.61 | 0.30 |

- *The floor alone fails.* It misses the raised bog Whixall by half a metre, and in summer its table falls about twice too far everywhere.
- *Two things were added.* **Loose surface peat** yields 0.40 at the surface, falling to that of the peat below at 0.15 m, and lets water run off sideways fast when the table is high (van der Schaaf 1999, Irish raised bogs). **Bog moss** evaporates 30 % less when water is more than 0.15 m down (Schouwenaars 1990, through van der Schaaf). No number was fitted, but both were chosen knowing how the floor missed the first set; only the second set tests them.
- *Together they pass on the second set:* means within 0.10 m and yearly lows within 0.15 m at all three.
- *The gain is in dry summers, not in the mean.* On the second set the mean error is 0.05 m with or without them, and 0.07 m for a guess of 0.10 m everywhere.
- *How well the numbers are known.* All that is said of loose peat comes from two raised bogs in the Irish Midlands. The 0.15 m is read off a figure that ends there. The side-flow was measured with water no deeper than some 0.2 m, and at the surface it runs from 16 to 160,000 m² a day between 35 sites, about a middle of 800, so one bog may be a hundred times off. The moss's 0.15 m and 30 % are of one kind, *Sphagnum papillosum*, in a tank in the Netherlands. Peat under the loose top lets $4.4 \times 10^{-10}$ m/s through (Morris et al. 2022, with their term for the wettest climates, which rests on three samples of blanket peat). Without that term it would be 28 times more; on 1,520 bog habitats that moves the mean water by under 0.1 mm at nine in ten (`experiments/bog_flow.py`).
- *The loose peat sheds too much near channels.* At Auchencorth water is within 0.04 m of the surface in 62 % of months and never in the model; at Whixall within 0.10 m 53 % of the time, and 2 % in the model. The head that drives the flow is probably too large. So the model should not be used to say how often water stands at a bog's surface.
- *All three are the default on open bog:* peat on the map where the average year has more rain than evaporation, with no trees, and with the water table on. They come with peat's own storage and conductivity, and need the land's mean distance to a channel. Under trees, on fens and with `bog=False`, peat is silt loam with nothing under it. The rain rule is an assumption; a fen in a wet place would be taken for a bog.
- *The measured side is uneven.* Auchencorth's 0.35 is the mean of only the three years with dry spells. Whixall's 0.10 is worked out from the share of wells within a depth and is not printed.
- *Limits.* At Cross Lochs the model does not tell dry years from wet ones. Whixall and Portmoak were drained and later dammed. Auchencorth is 3 km from Whim. The map gives Portmoak gravel and Auchencorth till; both were run as peat, and by default the model would not know them for bogs (`GAP 20`). Several levels are read off figures.
- *Sources:* Leeson et al. 2025, Heinemeyer 2023, Laing and Williams 2023, Levy and Gray 2015, Helfter et al. 2015, Portmoak Community Woodland (`bogs.py`, `bogs_score.py`, `bogs_second.py`).

**Yearly gusts, against three stations** (check 5.4). The size of the gusts is not fitted to them; the spread from year to year is. Model figures are for the gust of ten years, and of fifty.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern England | 35 every 9 years, 42 every 90 | 12 and 12 % low |
| Eskdalemuir, a valley in the Southern Uplands | 35 every 4 years, 45 every 58 | 12 and 13 % low |
| Tiree, a low western island | 40 every 3 years, 49 every 31 | 11 and 10 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years where its figure shows about 9.

**Places already looked at.** Their measurements have been read, or a number of the model comes from them, so none can test wold again: the six bogs above; Hunworth, and the five floodplains of section 5.4; Wicken Fen, with Chippenham and Catfield Fens; two Irish raised bogs and West Sedgemoor, whose peat gave numbers; the paired streams of Balquhidder; and one more bog, whose published share of time near the surface was seen when the floor was made. No water level of the Irish bogs or of West Sedgemoor has set or judged anything in wold, and none may.

**Not evaluated:** habitat areas, and drainage in mm (`GAP 15`).
<!-- end-supplement-only -->

<!-- supplement-only -->

### 10.4 Why the checks of ground, rivers and crossings fail

Scores are of the test parts at the freeze, where a check has parts. Causes marked *likely* have not been tested.

**Slope on low ground (1.2).** The 50 m map makes low ground 1.17 times too steep. On chalk valleys, other river valleys, hills and all other ground it is right within 2 %. The cause is errors of the survey, which show as slope where the land has almost none: on 25 building squares of low ground the map misses lidar by 0.48 m once each square's mean is taken off, and the land there slopes by 0.49 degrees. It is not that the map gives heights to 0.1 m, which adds 0.4 %. Fourteen mends were tried. None mended low ground and left the other kinds within 1 % of what they were (`experiments/flat_slope.yaml`). *What it touches:* slope wetness and the fifths of a square, on flat land. A square of low ground is also smoother than a foot would find it: at 50 m only 0.65 of the slope seen at 10 m is left.

**Level of the river (1.6).** The check scored each river pixel's own ground, and the water came out 0.78 m off in the middle. The cuts use beds evened along the river, which gave 0.66 m in the same run; the check was put right after it. Either way it fails, and it leans high, by 0.39 m with evened beds. Most of the miss comes with the pixel: lidar averaged to the same 50 m is 0.54 m out by the same rule. With evened beds chalk rivers are best, 0.42 m, and hill rivers worst, 2.12 m. Hill rivers did better here on their own ground, 1.32 m, though on the building part evening had helped them. That is a finding and no ground for changing the rule, until squares not yet read can judge it. *What it touches:* how far roots and floods stand from the water. Within 250 m of a river the height of the land over it is 0.69 m out in the middle.

**Width (3.3).** 64 % of surveyed sites are within a factor of 1.5, against 70 % asked. The rule does not lean, at 1.05 times the survey in the middle: single rivers scatter about it. The flow on the day of the survey is not known, and the check takes the month's mean. Drained area alone gives 51 %.

**Summer depth (3.4).** 46 % are within a factor of 1.5, against 50 % asked. The survey measures one cross-section, and the model gives the mean of a stretch. Two surveys of the same site agree this well on only 63 % of depths, so a rule can hardly be asked for more than that. Drained area alone gives 40 %.

**Flood days (3.7).** A rule by rock and season did better than one number on the building part and worse on the test part, 1.51 times out for 1.48. It gives chalk rivers 8.8 days a year over their banks where gauges have 2.9. It was dropped, and wold gives every floodplain 2.2 days. That number is within a factor of 2 at 76 % of the test gauges.

**Narrow places (6.11, 6.12).** Of the 20 costliest gates found on pixels of 50 m, 13 are found again at 100 m and 11 at 250 m, where 15 were asked and luck gives fewer than one. When the box about them doubles, 9 are found again, and 14 if 10 km of land round the box is counted in. A likely cause is that a river that can be waded and one that cannot fall into one pixel. **Gates should be read as places to look at and not as findings,** and worked on 50 m pixels with at least 10 km of land about the box.

<!-- end-supplement-only -->

<!-- supplement-only -->

### 10.5 Why the checks of water, soil and gusts fail

**Water in the ground (2.4, 4.1).** wold has one water table for each square kilometre, drained by its stream. In chalk and sandstone the true table lies deep under hills and swings with the rock; in clay country rain stands on tight subsoil far above any table. wold has neither, so it says less than the plain guess of "deep" about wells, and finds none of 41 gleyed soils, those wet long enough each year to lose their rust colour. Two repairs were tried and are off: a table by rock, and water perched on subsoil (chapter 13). *Do not use wold for how wet a clay soil is, or for how deep a well stands.*

**Where peat is today (2.2).** The rule reads peat from the geology map, which shows only thick peat. What it names is right five times in six, and it misses two squares in three. Hill peat is missed most. On the building part about three fifths of the ground it misses is thinner than 0.4 to 0.5 m or holds no peat, mostly mineral soil under a peaty top; that rests on Scotland's soil map and, for England, on probes in 13 squares only (`experiments/peat_missed.yaml`). A rule by rain and slope finds 60 % and is wrong a third of the time, so it stays off. *Do not take ground without mapped peat for dry ground in the hills.*

**Soil (4.2, 4.5a).** Texture is one name for a square kilometre, and most British topsoils in the check are sandy, so always saying sandy wins. The rooting rule takes the least of what the tree's kind, the soil's depth and the summer water allow. It did well on the trees it was made on and no better than the kind alone on others. The likely reason is that soil depth, one of the three, is itself a guess.

**Gusts on low ground (5.4).** All three stations are 10 to 13 % windier than wold has them, read from an old figure. Hills do better (5.5). A tenth more wind changes the years between damaging storms three- to fivefold.

**The same answer (0.2)** passes in the part tested, places alone, in a batch and in pieces. Rivers cut from a box have not been compared with the national run.

**Two in combination.** Ground without mapped peat, on clay, in the hills or by a flashy stream is where wold is least to be trusted: several of its failures meet there.

<!-- end-supplement-only -->

## 11. What matters and what does not

### 11.1 Parts of the water, dropped one at a time

**Nothing is free.** Every eighth square each way of all Britain, 3,748 squares, was run for a century 6,000 years ago with one part left out at a time, and crowns held at 0.7 of the ground. Two deals of the same weather differ by *luck*, and a change is told against that. *Dry years* are the ten driest of a hundred. The drought index runs from 0 to 1, and ground counts as moved when its index shifts by 0.05 or its water by 0.25 m (`experiments/water_drops.yaml`). In the table *cost* is time taken, of the whole; *drought* the change of the drought index, and *dry years* its change in them; *depth* that of the depth to water; *moved* the share of ground moved; *luck* the change over that of luck, at the worst measure.

| Left out | Cost | Drought | Dry years | Wetness | Depth, m | Moved | Luck |
|---|---:|---:|---:|---:|---:|---:|---:|
| the water table | 0.37 | −0.022 | −0.060 | −0.079 | +1.00 | 39.7 % | 75 |
| grown peat; today's map instead | 0.75 | −0.010 | −0.043 | −0.142 | +0.69 | 25.8 % | 68 |
| year-to-year weather; the average year always | 1.01 | +0.038 | +0.181 | +0.010 | −0.03 | 47.4 % | 25 |
| water held in floodplain soil | 0.93 | 0.000 | +0.001 | −0.020 | +0.08 | 7.7 % | 19 |
| three of the four steps a month | 0.38 | +0.003 | −0.002 | −0.026 | +0.02 | 0.3 % | 12 |
| the sea behind the rivers | 0.99 | 0.000 | 0.000 | −0.001 | 0.00 | 0.3 % | 7 |
| rivers as a limit on what is lent | 0.98 | +0.001 | +0.004 | 0.000 | −0.02 | 1.4 % | 6 |
| the climate of the time; today's instead | 1.06 | −0.002 | −0.001 | 0.000 | +0.02 | 2.2 % | 4 |
| two of the four steps a month | 0.68 | +0.002 | 0.000 | −0.004 | +0.01 | 0.0 % | 2 |
| *more steps: ten a month* | 1.87 | −0.001 | 0.000 | +0.004 | −0.01 | 0.0 % | 2 |

![What moves when a part is left out, and the time saved](figures/parts-dropped.png)

*Figure 11.1. Ground whose drought index shifts by 0.05 or whose water shifts by 0.25 m when one part is left out, and the time that saves. Numbers: `figures/parts-dropped.csv`.*

- **The water table and peat earn their cost.** Without the table four squares' ground in ten changes.
- **An average year hides drought.** It costs as much and makes the ten driest years nearly as mild as the rest.
- **Rivers, sea and floodplain soil matter on little ground, but there they are what matters.**
- **A century's climate hardly moves the water of a wood** 6,000 years ago. It moves where peat grows more (8.1), and warmth, which trees feel by themselves.
- *Limits.* One deal of weather for each part, one stretch of years, crowns held still at 0.7. One part is left out at a time, so what two do together is not seen. The order holds for 6,000 years ago, with peat grown and `shore` off, and may not hold today: on today's coasts and riverbanks the sea's floor and the river's level move summer water by 0.4 to 0.9 m (5.4.1).

**For quick looks** every fourth square each way can stand for the country: land and habitats keep their shares within 2 %, rain within 1 mm, at a sixteenth of the cost.

### 11.2 With trees

These runs grew forests with earlier versions of weald's tree rules, marked in the table, and of wold's water, so they tell which choices matter and not how much wood stands. The version of wold's water was not kept for each table: `experiments/storage.py`, `switches.py` and `bank_steps.py` hold how each was run.

In the 800-year comparisons, dry years changed species composition more than total basal area. In the sites tested, removing the water table or canopy feedback moved basal area most at low-lying Newark. Flood duration had a large effect on simulated banks at all three rivers, conditional on weald's assumed damage rule. The methods supplement gives the individual site results and spread across seeds.

<!-- supplement-only -->
**Do dry years change the forest?** Individual trees, 800 years, five seeds, real year-to-year weather against the average year. Change in basal area, with seed plentiful and scarce, and half the width of the 95 % range over seeds:

| Place | Plentiful | Scarce | Soil storage; weald |
|---|---:|---:|---|
| Knepp (clay) | +2 ± 4 % | -8 ± 9 % | measured; candidate-2 |
| Bradfield (dry east) | +2 ± 3 % | -8 ± 8 % | measured; candidate-2 |
| Martin Down (chalk) | -5 ± 1 % | -2 ± 12 % | measured; candidate-2 |
| Thursley | 0 ± 2 % | -4 ± 7 % | measured; candidate-2 |
| Newark | -11 ± 2 % | -6 ± 1 % | assumed; candidate-1 |
| Carrifran | -5 ± 2 % | -6 ± 9 % | assumed; candidate-1 |
| Glen Affric | -2 ± 6 % | -4 ± 6 % | assumed; candidate-1 |
| Ennerdale | 0 ± 3 % | +3 ± 3 % | assumed; candidate-1 |

The first four use two soil layers and a water table (`experiments/storage.py`). The others average over the other switches (`experiments/switches.py`).

**Dry years change which trees grow more than how much wood stands.** On dry ground drought stops the growth of oak and ash in a sixth to a quarter of years. The trees left standing make most of the wood up. On clay lime gains, and oak or elm loses, by 10 to 15 points of share. How much depends on the warmth each species needs, which weald is revising. Two limits:

- *Trees.* These figures depend on weald's rules for growth and thinning more than on wold's water.
- *Low ground.* Flood harm holds down the forest at Newark, and its size has no source.

**Water choices move basal area only on low ground** (`experiments/switches.py`):

| Choice | Newark | Six other places |
|---|---|---|
| Water table on or off | +27 % / +22 % | 6 % or less |
| Crown cover fed back | +17 % / +10 % | 6 % or less |
| Two layers or one | +3 % / +2 % | 2 % or less |
| Monthly or finer steps | 1 % or less | 2 % or less |

**Floods decide what grows by the river** (`experiments/bank_steps.py`; yearly weather, seed plentiful and scarce, m² a hectare). Harm to trees by the day is weald's rule, and has no source. Harm here grows from the first day; were it to begin at 20 days, 2 and 12 days would do none, as in the last row.

| Riverbank | Newark | Glen Affric | Carrifran |
|---|---:|---:|---:|
| 40 flood days, scour 0.003 a year | 3.6 / 4.8 | 1.5 / 2.9 | 2.3 / 3.5 |
| 12 flood days | 12.3 / 14.0 | 7.8 / 10.3 | 9.2 / 10.0 |
| 2 flood days | 29.7 / 31.6 | 22.4 / 26.1 | 26.6 / 28.8 |
| no flood harm | 37.0 / 38.1 | 36.4 / 44.2 | 37.3 / 42.7 |

Ten times less scour adds 1 to 2 m² a hectare while the bank floods 40 days a year.

<!-- end-supplement-only -->

### 11.3 The assumed numbers that matter most

Half of wold is assumed. These are the assumptions known to move a result, and by how much.

| Assumed | Value | What it moves |
|---|---|---|
| Water a soil holds | 150 mm a metre | How often drought stops growth, as much as the whole choice of soil model (`GAP 5`) |
| How deep soil is | 1.5 m, less with slope | Storage everywhere, roots, and where they meet water. Not tested (`GAP 8`) |
| What a stream lends, and how far | 25 to 60 m from the bank | Years too dry for alder, from none to 59 % at Wicken (`GAP 2`) |
| Harm to trees by a day of flood | weald's | The riverbank's wood, from 3 to 38 m² a hectare |
| Water a fen is fed | 10 mm a month, one site | Its winter level, by half a metre |
| Flood depth, which bounds the floodplain | $1.0\,A^{0.3}$ m | How much of the land is floodplain (`GAP 3`) |
| Nitrogen of a bog | 10 kg N/ha a year | Which trees can live on it (`GAP 24`) |
| Climate at seven dates of thirteen | borrowed correction | Bog 9,000 years ago, 23 or 27.5 % of squares |

## 12. Open, by name

**Past climate has faults that look like history.** wold uses one climate model's months, with a correction borrowed at seven of thirteen dates. It has a hot, dry 7,000 years ago, a cool, wet 11,000 and a wet summer in the south-east of England 9,000 years ago, and none of these may be told as events. On Breckland rain falls 119 mm short of evaporation from May to September at that date, and 255 mm short without the borrowed dates (8.1). No cold spell 8,200 years ago is in it. Any result for dry woods in the east before 6,000 years ago should be run on both.

**Which rules for bogs are right is not known.** The usual ones find where bogs are no better than rain does, begin them 5,130 years off and grow them too deep on hills. A second set can be had by name, never by default, and today's set must be shown beside it: it *fails for time, too late; nearer the mapped amount of bog; not shown to beat rain on where.* At 6,000 years ago the two differ by a factor of three in how much of the land is bog.

Warm summers may be part of what is missing. On the building squares the map has peat on 46 % of those whose warmest month is 14.5 °C or cooler and on 2.7 % of the warmer ones, though these hold a tenth of all the mapped peat and a third of England's. Where 600 mm of rain or more is left after evaporation it is 52 and 9 %, and wold's standard rules grow bog on 83 and 63 %. The 14.5 °C is a published limit of blanket bog. With it, a trial set of rules grows about the mapped amount and is right by 8 points more than the wettest ground (`experiments/thin_floor.yaml`).

*Growing the peat does not help the place.* Rain less evaporation and what the slope drains, kept to ground under the same limit and with no peat grown, is right by 1.4 to 1.6 points more than that trial set. Restoring a single measured hillside drainage speed (`HILL_K = 6.0` m a day everywhere, with native shut tight ground and no 200 m speed cliff) removes the trial set's flood of bog on steep cool slopes (over 20° falls from 62 % to 26 %, or 15 % with `double_slope`, for 14 % mapped) and still meets all three Britain marks in every seed (16.2 to 16.3 % bog, +8.0 to +8.3 over the wettest ground), yet still trails the simple rival as grown by 1.4 to 1.8 points and retains about 133 squares’ worth of peat on squares that are warmer than 14.5 °C today (`experiments/hill_drain.yaml`). On today’s cool squares alone a later look gives a lead of 1.0 to 1.5 points, too uncertain to call (−5.2 to +7.8). With a floor leaking 0.2 mm a day the estimates on all squares favour the model (+0.6 to +0.9, or +2.1 to +3.1 with `double_slope`) at the cost of falling under the mapped amount (11 to 14 %).

The set that can be had by name, `cool`, is not the trial set. It is the standard rules with the limit, without the trial's slow layer under hill soil, its washing away of peat or its five parts to a square. It beats the wettest ground by 3.5 to 4.0 points, but grows bog on 25 % of the ground where 17 % is mapped, and is 5 to 6 points behind the simple rule under the same limit. It is no default.

The limit was drawn from a world map with Britain in it, and warm flat ground is also farmed ground, so Britain cannot prove it. In southern Norway we froze predictions before opening NIBIO’s AR50 map of mires. On the 1,493 squares with at least 1,000 mm of rain a year, the trial with slow hillside drainage picked ground with 8.0 to 8.1 % mapped mire. That beats an equal area of the wettest ground by 5.2 percentage points in all three seeds (5th to 95th percentiles over 50 km blocks, +2.6 to +9.1 across seeds). Without the summer limit the share fell to 6.4 to 6.6 %.

The trial grew bog on 14.5 % of the wet ground where AR50 maps 6.8 % as mire. On the 427 drier squares it grew none by the scoring rule, where 5.3 % is mapped. The map counts all kinds of mire. This test of place is spent. The separate trial with 6.0 m a day everywhere was outside the one authorised score (`experiments/norway_bogs.yaml`).

**When a bog began cannot be told at 1 km.** Cores from one bog are 2,300 years apart, by dates of the building part. Only the share of bogs begun by a date can be asked, and wold has too many begun early.

**The rivers of the drowned land failed.** Where the sea now lies wold keeps today's sea floor as ground and draws rivers by its shape. A quarter of their length lies near a mapped old channel, for a fifth by luck and three fifths asked. *No river, lake or crossing in the drowned land should be believed.*

**Wet soils on clay are not there,** and the water table loses to a plain guess at wells (10.5).

**Floodplains go into winter too dry** (`GAP 25`). Ground water does not flow from square to square, and gravel or chalk under a floodplain lets nothing up.

**In map runs through time nothing holds water up to the sea's level or the river's.** Two rules that single places have do not act there. On today's ground they are the default since 26 December 2026 (`shore`), if the run is given the river lines; without them, by the model's own rules, tidal valley floors lie 0.9 m too deep in summer and riverbanks 0.4. No measured water level has judged this. In runs through time they would lift tidal valley floors by 0.2 m in summer, and change banks by 0.1 m or less but for tidal banks in old winters, 0.6 m drier (5.4.1).

**Ground stands still in runs of today.** Rivers do not move, soil does not form and terrain is today's at every date. Only peat, silt and the sea change, and only in runs through time.

**One height and one soil depth stand for each habitat in a square.** What either does to the woods is not known.

**Twelve squares, chosen by hand, carry most of the single-place results.** They cannot speak for Britain.

**No animals and no people**, by design. A Britain without people has no towns' waste water in its rivers, no drains, no banks and no embanked fens, while every measurement here comes from one that has.

### 12.1 Every numbered gap

| | Gap | Why it matters | What would settle it | How much it moves |
|---|---|---|---|---|
| **GAP 1** | **What level the river's water is measured from.** Bank heights are from the water on the day of survey, probably below mean flow. The surveys' dates and depths cannot say by how much. | Every height over the water may be too large. | River levels from gauges on the survey dates, at sites near gauges. | 5 to 7 % of a bank's height if surveys met half the mean flow, 14 to 20 % at a fifth (`bank_level.py`). |
| **GAP 2** | **How much water the stream lends.** Runs with trees limit it to what the stream carries. On a map that water may go to the whole square; in a single place to a share of it, which rests on two assumed numbers. | It holds up forest on low, dry ground: exactly where losses are smallest. | Water levels in wells at several distances from a lowland river, in a dry summer. | Reach moves floodplain water by 0.1 m on maps (`map_shore.py`). With trees, Wicken loses a third of its basal area with plentiful seed under the limit, Holkham and Newark under 5 % (`bank_steps.py`). |
| **GAP 3** | **Flood depth has no sourced coefficient.** $h = 1.0\,A^{0.3}$; the paper it comes from says only "in proportion". | It sets the floodplain's area, and so where trees meet flood water. For the Trent it gives 15 m. | Compare floodplain area with open maps. BGS alluvium is already an input, so it would be a consistency check, not a test. The Environment Agency's flood zones would be a test. | At Newark, 344 against 7,914 km² of drained land gives a floodplain of 72 against 84 % of the cell. |
| **GAP 4** | **What feeds a fen.** Open bogs and fens hold their water up by default; bog peat under trees does not. One number, 10 mm a month, stands for the water every fen gets. In truth it is a property of the place: chalk springs, the level of the river or outfall, the land draining into the fen. With the table limited, the fen also gets no more than the stream in its own cell carries, about 9 mm a month in summer at Wicken, though a real fen is fed by its whole feeding ground: the area of chalk or upland that drains to it, how much of that rain reaches it underground, and how steadily. No water levels held by people, no drains or pumps. | The supply decides whether a fen is wet: under forest, 10 mm a month leaves the summer table 0.7 m down at Wicken, 40 mm leaves it 0.14 m. Winters are 0.33 m too dry against Wicken's wells. Drained fenland is wrong. In bogs, water almost never stands at the surface near channels, as it really does. | A water level that can be set, and where that water comes from. For bogs: the slope that drives water through the loose peat, and a peat map that finds raised bogs. | Wicken: 0.70, 0.30 or 0.14 m down in summer at 10, 20 or 40 mm a month (`fens.py`); 1.36, 0.65 or 0.35 m when the stream limits it (`fen_wet.yaml`). Six more bogs: means within 0.09 m with all three switches, up to 0.52 m out with the floor alone (`bogs.py`). |
| **GAP 5** | Water a soil holds: default 150 mm a metre is assumed; the measured table has no scatter and no forest soils; stones unknown. | It moves how often drought stops growth as much as the choice of soil model. | Measured profiles under old woodland, with stones. | With measured storage no dry lowland place loses clearly more than 5 % of its basal area to dry years (`storage.py`). Stones not run. |
| GAP 6 | One height for each habitat in a cell, and one flat water table under them all. What this does to the drought index is not known. | Where the mean stands near the edge of the roots' reach, it gets the drought wrong. | Three or 20 bands on the four habitats that move, with trees; lidar terrain in England. | None at this version. |
| GAP 7 | The river under a bank does not move by default. A monthly level can be passed in. Flood days are one number for all rivers, 2 on the bank from Nixon (1959) and 2.2 on the floodplain from gauges. | High banks may be dry in summer. Bare-chalk streams stand over their natural 1.5-year bank for weeks while flashy rivers top it for a couple of days. | Summer flows that include deep groundwater; then trees. | Without trees, a moving river makes a third of years too dry for alder on Newark's 2.9 m bank, and changes six lower banks hardly at all (`river_stage.py`). An opt-in rule (`rivers.flood_days`) from bare chalk, basin runoff and capped floodplain share cuts spent-gauge median error from 1.51× (old bedrock-chalk rule) and 1.48× (one number) to 1.35× (0.75 of the absolute log error of one number, 90% area bootstrap 0.57–1.14 for the unrounded fit, building, `river_width_floods.yaml`). Dropping chalk wins on median error (0.70 against 0.76 unrounded) but loses on mean error (0.83 against 0.80). Within a factor of two the full rule slips to 75.3% from 76.4% for one number. |
| GAP 8 | Soil depth: 1.5 m falling with slope. No survey. Maps of the thickness of loose deposits do not tell it: they count deposits, not soil. | Sets storage everywhere, above all in the hills. | An open map of soil depth or stoniness. | Unknown. |
| GAP 9 | Texture from the parent material map, which names one soil for each square kilometre. Banks and floodplains are always silt loam. | Sets rise from the water table: from 1 m, silt loam lifts 8 mm a day, clay 2.5, sand 0.2. | The National Soil Map, now open, weighed by its borings. To judge it, the public build files have only eight fine profiles measured through 30 cm and labelled circa 100 m by one survey. Three may have coordinates rounded to minutes. At 20 cm the fine count is still eight (`texture_support.yaml`, `texture_depth.yaml`). Across three build surveys, fine topsoil identifies eight of 17 fine subsoils at 60 to 90 cm in separate samples, none of three in NSIS. Copying topsoil gets 28 of 41 classes right against 26 from survey alone, a gain of zero to five if one square is dropped from the scores (`texture_below.yaml`, `texture_blocks.yaml`). Even a match can hide a large difference in maximum rise. In one of 32 build profiles at a gap of 1 m, the model gives 8.45 mm a day for silt loam and 0.72 for the loam beneath it though both count as medium. Across those 32, copying topsoil predicts maximum rise about as well as the pooled median. With 2 mm a day left to meet, copying cuts mean absolute error in modelled supply from 0.66 to 0.33 mm a day (`texture_rise.yaml`, `texture_demand.yaml`). Restoring nine omitted pairs with every substitution of engine textures for the two missing classes keeps that gain positive. At half a metre all textures meet this demand. At 1.5 and 2 m the gain can reverse at high demand (`texture_missing.yaml`). At 1 m and 2 mm a day, using the median for the correct topsoil group instead of copying the detailed texture adds 0.19 to 0.58 mm a day of error across the 41 pairs, or 0.12 to 0.72 when one square is dropped (`texture_groups.yaml`). Using outside medians for both guesses, detailed topsoil names save 0.044 to 0.428 mm a day against three groups. Three names occur only once. Dropping a square shifts the range to −0.026 to 0.664 (`texture_detail.yaml`). | The right one of three groups at 74 % of measured topsoils; always saying coarse gives 79 %. Trees do not feel it, as every soil holds the same water. |
| GAP 10 | Rise never refills the soil, and waterlogging never slows evaporation. | Soils near water may dry too soon; wet ground may draw too much. | A two-way exchange between table and soil, against a groundwater site. | Unknown. |
| GAP 11 | **What a forest loses, against open ground.** Leaves catch 30 % of rain, for every tree and month. Moor loses what short grass would. | Too little or too much water in every wooded hill stream. | More pairs of forest and moor, with what grows at each height. | On one Scottish pair of streams, Balquhidder, the model has the forest losing more than the moor and the gauges have it losing less. A rule by type of tree did no better. |
| GAP 12 | Departures of one kind of evaporation (Penman-Monteith) on the mean of another (Thornthwaite). | Dry years may be too dry or not dry enough. | The FAO-56 form as mean and departures together; it is built and off. | Dry summers of the 1950s to 2020s differ by under 0.04 between the two records. The mean moves more: 80 to 140 mm a year too much on hills. Thornthwaite's is kept all the same, as bogs grown on the other spread over 35 % of ground for 28, where 17.2 is mapped (`evaporation_peat.yaml`). |
| GAP 13 | Acidity: dissolved organic carbon from a European fit; starting carbonate, dust and organic carbon assumed; one constant fixed at 8 °C; no podzols. | Lowland sand ends one to two pH units too high. | Measured dissolved carbon under heath or pine on sand. | 20 mg/l more carbon turns Thursley acid under pine (`acidity.py`). |
| GAP 14 | wold and weald each hold a copy of the same numbers. Only the one-store bucket is compared by a test. | The copies can drift apart unseen. | One more test, in wold. | Unknown. |
| GAP 15 | **The water table fails against wells.** One drainage time and yield by soil stand for every rock, and the table is flat across each square. Habitat areas are not compared with any measurement. | At Newark the table adds a quarter to the basal area; on other ground it matters little. | Shallow tubes in soil, not boreholes in rock, which are dug where water is deep and include confined artesian wells (9 of 19 build and 10 of 23 test wells under 1 m). | Class of depth right at 72 % of 330 wells, where always saying deep gives 75 %; yearly swings a quarter to three quarters of those measured. A sloped table by rock (`table_shape="sloped"`, off) brings depth class from 68 % (flat, by rock) to 71 % (74 % from mapped rivers), no better than the default, and puts chalk, limestone and sandstone swings within 1.5× (`sloped_table.yaml`). |
| GAP 16 | Only recorded years ever come, dealt in runs of five: 1950 to 2025 at single places, 1971 to 2010 on maps. | A drought or storm worse than the record never happens, though in centuries it would. | A longer record or a climate model's many years. | Unknown for trees. |
| GAP 17 | Assumed limits inside the code: rivers matched within 150 m, base status half rock and half cover, and the like. | Each is small; together unknown. | They are recorded in `tables/rules.md`; vary the ones that matter. | Unknown. |
| GAP 18 | Sources cited through other works, marked `unread` or `secondhand` in the tables. | A misquoted constant would pass every test. | Check the originals, first Gardner 1958, Brutsaert 2008, Hey and Thorne 1986. | Unknown. |
| GAP 19 | The width rule gives about half the mapped width on two upland streams. | Bank height goes with width, so banks there are up to a third too low. | Mapped width where there is mapped water, or measured British bankfull width. | Banks at Carrifran and Moor House: 0.85 and 0.70 m, against 1.07 and 1.00 from mapped width. An opt-in bankfull rule fitted to 983 RHS build sites (`rivers.bankfull_width`, `habitat.channel_width(..., rule="rhs")`) lifts bankfull within-1.5× from 50 % to 62 % (CV) and 66 % (spent), fixes small-stream (`<10 km²`) median bias from 0.51–0.55× to 0.96–1.03×, cuts Check 1.6 river-level miss on build lidar from 0.594 to 0.563 m, and puts those two upland banks at 1.06 and 0.95 m (`river_width_floods.yaml`). |
| GAP 20 | **Bogs the map misses.** The cover map calls Portmoak Moss gravel and Auchencorth Moss till, two of the six bogs tested. Rain above evaporation is all that tells bog from fen. | A missed bog is dry ground in the model, open to trees. | A second open peat map. Never landsim's peat-map holdout: it must not be used to mend or to judge this. | Without its bog water, Auchencorth's table is 19 m down, against 0.04 m measured. |
| GAP 21 | **Wind has no shelter.** Hills raise the wind but never lower it. Open coasts and direction are left out. | Glens are too windy and exposed coasts too calm, so storms fell the wrong trees. | A rule from the skyline's height (the Forestry Commission's DAMS score) to gusts; the one found scores mean wind and prints no gust. | Three British stations are 10 to 13 % windier than the model; the outer Atlantic coast perhaps 10 %. Shelter: unknown. |
| GAP 22 | One storm a year strikes the whole map alike. | On a map of Britain every wood would meet its worst storm in the same year. | Footprints of past storms (XWS, 24 km). | None within one district. |
| GAP 23 | **Water that stays after a flood.** The floodplain floods only on the days the river tops its bank. Hollows hold water for longer, and embanked land may not flood at all. | Flood-tolerant trees have too little ground in the model. | Flood length by height at a gauged river reach with a surveyed floodplain. | Unknown. |
| GAP 24 | **Nitrogen is mostly guessed.** A fixed low, middle and high for each kind of ground. Of ten kinds, only sand and hard rock rest on two or more measured woods, all abroad or at second hand. pH, humus and the trees themselves change nothing. | It can hold back growth, and ash, elm and lime most. | A year of mineralisation measured in the field under old British woods on chalk, clay, till and alluvium. | The middles run from 60 to 120 except on bog (10), while each low and high lie a factor of three apart. So the range within a kind of ground is wider than the differences between them. |
| **GAP 25** | **Floodplains go into winter too dry.** By default the ground under a floodplain is shut: no water comes up from gravel or chalk below, and floods wet the trees but not the soil. | Riverside woods stand on drier ground than they should, and the options that mend it could each be hiding the other. | Test the chalk spring rule on a held-back chalk floodplain. A separate rule is needed for gravel. | At Hunworth in October 2009 water at 1.42 m, where the well was never under 0.73 m. At four of five places winter rain gives half to two thirds of what the ground lacks; the hill beside gives much at one (`refill.yaml`). Allowing water up over chalk cuts seasonal depth error from 0.410 to 0.253 m on six already read plains. All the gain comes from Hunworth and Boxford. Opening gravel and sandstone as well thins two model woods by 19 and 28 % with seed everywhere (`upward_wood.yaml`). At Boxford in 2012 to 2014, the model raises winter stage too quickly with flow at three wells and too slowly at the fourth. At the same estimated daily flow the bare river stands 0.18 to 0.28 m too low in summer. Measured summer stages stand 0.14 to 0.19 m above the winter stage–discharge curve. Stage fell by an average of 0.17 m across six weed cuts. Changes in flow could explain some or all of that fall. Gravel stands 0.15 to 0.17 m above the river only in winter. Doubling summer channel roughness on chalk cuts the six-site error by a further 11 to 17 mm while keeping alder at Upavon (`boxford_stage.yaml`). |
| **GAP 26** | **The soil under trees takes four steps a month.** Rain and drying of a week fall at once. | Fens and floodplains come out a little too dry. | More steps, where the cost allows. | On 153 squares four steps put the level 0.02 m from that of 20 steps at the middle place and up to 0.11 m at one in ten; one step 0.12 and 0.8 (`month_steps.yaml`). With four, weald's woods at Wicken stand at 14 m²/ha, thin for a fen wood, and Carrifran's hill goes to beech before pine (`bench_floor.yaml`). |
| **GAP 27** | **On a map a river is one square wide.** Its water is handed down from square to square, but not out over a wide plain. | Squares beside a great lowland river run short: the Fens' floodplain is near the surface in winter on 4 % of its ground, for 21 % when nothing limits the river. | A river's reach over flat ground at its own level. | 53 % of the Fens' floodplain is in squares that drain less than 5 km². Where the sea holds rivers up no limit is set, which covers half of it 3,000 years ago and none 7,000 years ago. The runs of single places have no net: there a stream still lends the same water in every square it passes, 5.9 m³/s from June to September in the Fens, where the largest river carries 7.9 (`lent_water.yaml`). |
| GAP 28 | **Map runs through time have no floor at the sea's level and no river level under the bank,** unless asked for by name (`shore`). Single places have both, and so have runs of today's ground that are given the river lines. | Without the river lines, tidal low ground and riverbanks lie too deep on today's ground. In runs through time little changes. | Through time, woods grown both ways on a tidal and a riverside box. | Five boxes, 9,587 squares. Today's ground: the floor lifts summer water by 0.4 m on tidal floodplain and 0.9 on tidal valley floor, the river's level by 0.4 m under banks. Runs through time: 0.0 and 0.2 m by the floor; by the river's level 0.0 to 0.1 m off the tide, and tidal banks 0.1 to 0.6 m drier in winter (`map_shore.yaml`). |
| **GAP 29** | **Hill soil does not drain to its streams.** Only bogs use the distance to a stream. Mineral soil lets water down into the rock, or sheds it at once; none runs sideways through the soil to a burn, and none stands on a pan or a tight subsoil. | Hillsides show no wet foot and dry shoulder within a square, and peat cannot start on moors of open sandstone. | Flow by depth in British hill podzols, and wells along one hillside. | Of 23 dated peats lost when streams are put where the map has them, 17 lie on sandstone or conglomerate with no drift (`north_bogs.yaml`). On one slope in Sweden summer water stood 0.34 m down near the stream and 0.95 m further than 60 m from it (Seibert 2003). On Scotland's soil map, squares held back, rain and slope tell which hill soils are held wet (rank 0.69); the rock or drift under them has not been shown to add to that (`hill_ground.yaml`). As a leaking layer it adds 1 to 2 points of bog on building squares and does not put bogs in better places (`pan_nation.yaml`). Where tight ground leaks too, hills are held as often as pits find on driftless ground in England and Wales and the soil sheds water at the speed measured in Wales, bog covers 16.7 to 17.5 % of the building squares for 17.2 mapped and beats the wettest ground over all by 4.5 to 5.9 points (from -0.3 at the lowest over blocks of ground), but not in every seed in England and Wales; a harder rival, rain less evaporation and what slope drains, is level with it over all and ahead in England and Wales (`hill_side.yaml`). England's hills grow half of the peat of any depth that is mapped, and 0.80 to 0.85 of the peat over 0.4 m; the net shortfall lies on hills with under 1,300 mm of rain. In one seed examined afterwards, treating each square as wholly on one soil, letting 0.2 mm a day through the floor cut deep peat cover on the 41 dry squares mapped as deep peat from 53 % to 10 %. By that depth England and Wales together still fail to beat rain (`peat_deep.yaml`). A layer under hill soil is now in the library as a spread of leaks fitted to those held soils, off by default: on made-up squares peat starts through it on open rock at 3 to 6 degrees and not at 11 (`perched_bogs.yaml`). |
| GAP 30 | **Fine grids share square-scale water.** Water is passed to fine habitats by the square's run. | Fine terrain and a cell-level peat boundary can show where ground differs while fine-scale water depths still inherit a coarser balance. | An observed cross-section of water levels over several fine habitats. | The grid-line test of cell-grown bog measures its shape. Accuracy of fine-scale water remains open. |
| GAP 31 | **Root water below soil is poorly constrained outside chalk.** The clay and sand stores have low and high scenarios. Limestone has no rock store. | Thin limestone can give too many dry years. Differences across rock boundaries partly reflect which stores are represented. | Independent measurements of water taken below the soil, with annual flow and seasonal drought checks by rock. | Nine chalk build gauges favoured the added store for annual runoff. They do not separate use by roots from underground losses from the surface catchment. |

## 13. Rules tried and dropped

None of these is a default. A name in brackets with two dashes is an option of `experiments/switches.py`, which runs single places; one without is an argument of the Python function. The rest live in `experiments/`.

| Rule | What it gave | Why it is off |
|---|---|---|
| **Evaporation from sun, damp, wind and warmth** (FAO-56, `--evaporation sun`, `sun_soil`) | Yearly evaporation within 7 % at 50 weather stations at every height, where Thornthwaite is up to 18 % too high on hills. Yearly flow within a tenth at 48 % of building gauges, from 32 | Off, by peat: bogs grown on it spread too far. The usual rules put bog on 35 % of ground for 28, the working ones on 22.5 for 15.4, where 17.2 is mapped, nearly all of the rise in the north (`evaporation_peat.yaml`). Thornthwaite's excess hid a second fault: on northern hills wold's streams lie 408 m off in the middle, where mapped ones lie 132. The bogs' own loss to the air is not the cause. With both mended the working bogs cover 17.7 to 18.4 %, the right amount, but lie no better than on the wettest ground, which waits on water held in the soil over rock (`GAP 29`, `north_bogs.yaml`). Trees do not stand in the way: over 300 years and three seeds weald's woods moved past chance only at Rannoch, pine 6.4 to 5.1 m² a hectare, alder 0.7 to 2.4, oak 2.4 to 3.0. On the mended fen rule (5.4) the wells tie, and soil moisture at 43 stations follows the year better, 0.96 for 0.93 (`evaporation_again.yaml`). It can be had by name for water alone |
| **A flood that soaks the soil** (`--flood-soak`) | With 20 steps a month, winter water at Wicken 0.06 m from 0.32, measured 0.11; summer 0.27 from 0.48, measured 0.48 | Over an open floor it moves no season by more than 0.02 m, so on gravel it stands in for water from below. No fair run with trees yet: with one step a month a flood counts as a whole month at the surface (`flood_soak.yaml`, `GAP 26`) |
| **An open floor over chalk, sand and gravel** (`through`), the river's height from bankfull flows measured at 141 gauges | With 20 steps a month, Hunworth's summers 0.26, 0.42 and 0.53 m, measured 0.10, 0.33 and 0.57; Boxford 0.49 in summer and 0.20 in winter, measured 0.18 and 0.11. Nearer than a shut floor at both, in both seasons | Under weald's trees the floodplain at Upavon, on chalk, goes from 15 m²/ha led by alder to 42 led by beech (`bench_floor.yaml`); its own test, at another meadow, is unread |
| **A water table by rock** (`rock_table`, and `table_shape="sloped"`) | The flat table gave the right swing on four rocks of five in the earlier trial. Sloped, three of five are within a factor of 1.5 on test. Pinning the table to the stream (`table_shape="sloped"`, `ROCK_WATER_SLOPED`) wins back depth class (+4.3 points on build, +3.6 with its yields fitted elsewhere, +2.7 on test to 71 %, 74 % from mapped rivers, 71.5 % on test even with the old yields), puts chalk's specific yield inside Allen et al. 1997 (0.024), and takes back the wetness the flat table by rock adds to chalk valley floors (0.44 to 0.06, default 0.07), which no measurement has judged (`sloped_table.yaml`) | Flat `rock_table` dropped depth class to 68 % (from 72 at the freeze, `rock_water.yaml`). Sloped, it is still below always saying deep (75 %); depth at shallow test wells is no nearer than with the flat one (middle summer error 1.67 m for 1.53, mean 0.03 less, within chance); clay rocks swing 2.0× on test, and 10 of 23 test wells under 1 m are artesian; needs shallow soil dipwells before changing the default |
| **Water perched on tight subsoil** (`perch`) | Little more than the share of tight ground says by itself, without any water worked | Makes rivers no better; the leak it needs is 100 to 1,000 times under those measured near the surface (`perched.yaml`) |
| **Peat on wet hills** (`--peat hill`) | Finds 60 % of mapped peat from 32; 68 % right from 83 | Short of its marks, 80 and 70 % |
| **Snow by drawn days** (`snow="drawn_days"`) | Days of lying snow right to 400 m | Coldest rivers worse, 1.29 times out from 1.27 (`snow_days.yaml`) |
| **Wider swings of rain** (`--rain-swing`) | Mends TerraClimate's spread at gauges | Not needed with the Met Office's grid; up to a fifth too wide where the swing was right (`rain_swing.yaml`) |
| **Hollows on floodplains** | Closed hollows are 8 % of floodplain, 0.21 m deep, by 10 m terrain | Not run with trees (`backswamps.yaml`) |
| **Seepage at the foot of slopes** | Places wet ground worse: 3.3 times better than chance at finding fen, from 4.2 | Dropped (`seepage.yaml`) |
| **Forest water by type of tree**: rain caught and water breathed told apart for needles and broad leaves | Neither of two rules was nearer the paired streams at Balquhidder, one forested and one moor, than one share of rain for all | Dropped |
| **Flood days by rock and season** | No better than one number on gauges held back | Dropped (`floods.yaml`) |
| **Season of floods by size of basin** | Winter has 0.91 of flood days under 50 km² and 0.90 over 1,000 | One number stays (`flood_season.yaml`) |
| **Peat that creeps over its neighbours** | Starts nearer the dates; no better map, order or depth | Kept as an experiment (`bog_history.yaml`) |
| **Texture rules for water held** | Five rules miss by 44 to 60 mm a metre; 150 mm everywhere misses by 40 | 150 mm stays (`water_held.yaml`) |
| **Heights from lidar** for cells under 1 km in England (`ea_lidar`) | Mends crags: slope in the Lakes nearer the truth | Shows today's drained and banked plain: on the Humber floodplain falls from 81 to 52 % of the box and wetness rises by 21 % (`lidar_cells.yaml`) |
| **A light blur of flat ground** before slope is taken: a bell of half a pixel, fading out by 3 degrees | Low ground from 1.23 to 1.06 times lidar's slope, and a pixel's middle miss from 0.149 to 0.123 degrees, on 65 building squares | Moves the other kinds of ground by up to 2.4 %, for 1 allowed, on chalk away from lidar. The squares kept to judge it are unread. To be taken up again only if Britain is cut anew for another reason (`flat_slope.yaml`) |
| **Great floods that back up side streams** (branch `backwater`) | By the Thames finds 77 % of mapped river silt, from 62 | Calls 23 % of that land floodplain, and only 27 % of it is silt (`store_recut.yaml`) |
| **Rivers as the terrain lets them run** (`follow="terrain"`) | A better floodplain by the Thames, 71 % of its silt | Great rivers ran backwards: 2.9 % of length against the map's arrows where flow is over 10 m³/s (`river_arrows.yaml`) |
| **Rivers of the drowned land from the shape of the sea floor** | 27 % of their length near a mapped old channel; shifted at random, 21 % | Mark was 60 %. Old channels of the North Sea are buried (`drowned_rivers.yaml`) |
| **Valley floors under dammed lakes** by rule | The middle reservoir gets 0.37 of its known volume | Mark was 0.67 to 1.5; the ground there stays flat (`drowned_valleys.yaml`) |

## 14. Using it

**The code runs on macOS and Linux with Python 3.12 or later.** This describes version 0.1.0:

```sh
uv add wold-ground   # or: pip install wold-ground; in Python it is `import wold`
```

**The ground of any box of Great Britain** then takes one call and nothing cut beforehand:

```python
import wold

ground = wold.britain((520_000, 270_000, 540_000, 290_000))  # whole kilometres on the National Grid
fields = ground.forcing(range(1))
```

It reads the published data, `fergusfettes/wold-gb` on Hugging Face, and only the blocks that the box touches. It asks for the release that this wold was made with, `v1`, so the same wold gives the same ground; `version="main"` is the newest. The river lines are fetched once and kept.

**To cut ground of one's own** takes a copy of the source and [uv](https://docs.astral.sh/uv/). This needs no account and no large file:

```sh
git clone https://github.com/FergusFettes/wold && cd wold
uv sync
uv run wold cut --crs EPSG:32632 --bbox 575000 5180000 585000 5190000 --res 500 --habitats mosaic --use water= --out out/first
uv run --with matplotlib python scripts/picture.py out/first out/first.png
```

This fetches about 80 MB for ten kilometres round Davos, cuts it, and draws its heights, habitats and water. `docs/first-picture.md` goes on to a piece of Britain.

### 14.1 The commands

| Command | What it does |
|---|---|
| `wold raw` | lists every raw map, how large it is and how it is had; `wold raw britain` fetches what may be fetched, 2.8 GB |
| `wold sources` | lists sources, versions and licences |
| `wold cut` | writes a store for a box. `wold cut -h` names every option |
| `wold recut` | makes a store again from its own manifest, and says what differs |
| `wold peat` | grows Britain's peat through 11,700 years |
| `wold provenance` | writes the tables of rules and numbers |
| `wold cards` | runs the checks of chapter 10. `--build` leaves test halves shut |
| `wold release` | lays out, checks and describes a release of data |

`wold cards` needs the tables of measurements in `checks/data`, most of which are not in the public copy (appendix D). The tests need none.

HadUK-Grid needs a free account at CEDA. Without it, `--use climate=chelsa_v21` gives CHELSA's climate instead.

### 14.2 From Python

`import wold` gives everything that is promised to stay; `docs/public.md` has a line on each name. First cut a store, here ten kilometres of low ground south of the Humber, from maps that `wold raw britain` has fetched:

```sh
uv run wold cut --bbox 480000 418000 490000 428000 --res 500 --habitats mosaic --use climate=chelsa_v21 --out out/humber
```

Then read a box of it and run its water for an average year:

```python
import wold

tile = wold.fetch((480000, 418000, 490000, 428000), root="out/humber")
places, fields = wold.read_cells("out/humber", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]  # m under the ground: (runs, places, habitats, months)
```

In both squares the valley floor has its water 0.3 to 0.4 m down in January and 2.2 to 2.4 m in August. A habitat that a square does not have reads `nan`.

**A run over a map of today's ground** (`wold.MapGround`) should be given the national river lines as `rivers`: the river's level under the bank and the sea's under tidal ground then come by default (`shore`). Without them, by the model's own rules, summer water lies 0.4 to 0.9 m too deep on tidal floodplain and valley floor, and 0.4 m under riverbanks (section 5.4.1). Runs through time leave it off.

`wold.britain` does both by itself.

**With every axis named.** `wold.datasets` gives a store, its water in the average year or the output of a run as xarray datasets, and writes one field as a GeoTIFF for a map program:

```python
water = wold.datasets.average_water("out/humber")
water.water_depth.sel({"class": "floodplain", "month": 8})
wold.datasets.to_geotiff(water.water_depth, "depth.tif", water.crs)
```

**A model of one's own** stands on any `LivingGround` (9.3).

A store can also lie behind a web address: `fetch` then reads only the blocks it needs.

### 14.3 The licence follows from the data

**No licence is typed in.** Each source in the registry carries its own, read at the maker's page, with the day it was read. A cut works out what its output must carry from the sources it used, writes it into the store with the credits, and refuses a mix that no licence allows, such as share-alike with non-commercial (`wold.licence`).

- *The national store of this report* carries CC BY 4.0 with the credits of its ten sources, listed in Appendix C.
- *A source with unclear terms* counts as closed. It may be used on the machine that holds it, by name, and what is made with it says so.
- *The national river lines* carry CC BY 4.0 with the credits of six sources.
- *The code* is under Apache 2.0. That does not cover the data.

### 14.4 What is not given out

| What | Why |
|---|---|
| river gauges' flows (National River Flow Archive) | its terms do not let them be passed on. Scores and credits are given |
| single soil pits of LandIS, and tables of them | kept back by choice, not by its terms; the portal gives them. Scores and credit are given |
| soil profiles of the SPADE collection within WoSIS | for non-commercial use only. The rest of WoSIS is open, CC BY 3.0 or 4.0 by profile |
| stores with a depth to bedrock from the BGS thickness model | for non-commercial use only |
| stores with drowned land | a guess (section 8.3) |
| runs on two past climates whose makers state no terms | no permission. No figure from them is in this report |
| data kept back for tests not yet made | a test read beforehand is no test |

`wold release build` lays out one folder for each kind of licence and `wold release check` looks for closed sources, personal names, keys and home folders before anything may go. `wold release publish FOLDER OWNER/NAME v1` works only for a person at a keyboard; `--update` puts the next version into a repository that is there, and a version once given never changes.

## Appendix A. Every rule

Made from the records that the code is tested against, in the order of the code. `experiments/` and `checks/` name files that hold how a rule was made, with what was expected and what came out.

Readers for two climates whose makers state no terms are in the code and are not described here.

**synthetic hillslope drainage** (published; read: standard). `S dh/dt = d/dx (K(x) b dh/dx), h(0) = 0, dh/dx(L) = 0, slowest rate for uniform K = K b (pi / (2 L))² / S` *Source:* standard. finite volumes with half-cell resistances in series at each face, solved by mode expansion for uniform or varying conductivity.

**synthetic water pulse** (prior; read: own). `fraction up to x = (1 + u + sin(pi u)/pi)/2, u = (x - centre)/half-width clipped to [-1, 1]` *Source:* synthetic initial condition. the same volume at every resolution.

**slope** (published; read: standard). `slope = atan(sqrt((dz/dx)^2 + (dz/dy)^2)), central differences` *Source:* standard. slope of each fine pixel.

**soil depth by slope** (prior; read: source). `depth = soil_max_m * exp(-slope / soil_slope_deg)` *Source:* landsim, rule t0. shape from landsim, whose own scale differs; the largest depth is assumed. A mapped depth to bedrock caps it.

**yearly runoff** (published; read: secondhand). `Q = P - P / (1 + (P / PET)^n)^(1/n)` *Source:* Turc 1954 and Pike 1964, neither held. Turc is quoted as leaving the power open, n = 3 or may be 2; wold takes 2, and puts Thornthwaite evaporation in it. sizes rivers and wetness only; the engine has its own water balance.

**channel width** (adapted; read: secondhand). `W = width_coef * sqrt(bankfull_x_mean * Q_mean) (rule="hey", default); or W = bankfull_at_mean * Q_mean^bankfull_exp (rule="rhs", opt-in)` *Source:* Hey and Thorne 1986; opt-in rule fitted to 983 River Habitat Survey build sites (experiments/river_width_floods.yaml). default takes bankfull flow as a fixed multiple of the mean; opt-in rhs rule uses measured British bankfull width.

**bank height** (measured; read: source). `H = bank_top_coef * max(W, bank_top_min_width_m)^bank_top_exponent` *Source:* River Habitat Survey (Environment Agency). fitted in experiments/bank_height.py to half the least modified sites, tested on the rest.

**height over the water** (adapted; read: unread). `height = z - z(channel pixel) + H * max(1 - W / pixel, 0)` *Source:* height above nearest drainage: Nobre et al. 2011, doi 10.1016/j.jhydrol.2011.03.051. a channel narrower than its pixel lies one bank height below the pixel's ground; mapped water is at the terrain's height.

**where channels begin** (prior; read: none). `channel where the sum upstream of area / threshold(ground) reaches 1` *Source:* threshold on chalk measured on OS Open Rivers. chalk starts channels later than other rock.

**water follows mapped rivers** (prior; read: none). `z - river_carve_m on mapped courses, for routing only` keeps rivers on flat land in their beds.

**river beds evened** (prior; read: none). `level of a river pixel = median ground of its pixels up to bed_reach_m up and as far down` a pixel of a narrow river may hold a bank, a bridge or a slope; checked on 125 squares of lidar (experiments/ground.yaml).

**national rivers by the map's arrows** (prior; read: none). `a mapped river stands at the level of its end plus 2 mm a km, ten times that by canal, and 2 m to run against an arrow; other land 30 m higher. Each river pixel leads to the next of its own river, a shared one of the larger. Water stops at the open sea` for the national river lines only, and for routing, never as a height. Water takes the way of least rise, which is the shortest with the arrows (experiments/river_arrows.yaml).

**floodplain by flow path** (adapted; read: source). `only active channels draining at least floodplain_min_km2 seed floods. Dug links and dry valleys below the chalk channel threshold cannot seed them. Ground floods where height over the source <= area^floodplain_b` *Source:* Nardi et al. 2019 (GFPLAIN) eq. 1, through pyflwdir. the source gives h in proportion to A^b with b = 0.30 and names no coefficient; pyflwdir takes 1, in m and km2. That is 15 m for the Trent at Newark.

**floodplain by level** (prior; read: none). `z <= z(river) + area^floodplain_b, and joined to the river` an option; a ditch cannot divert it.

**wetness of a slope** (adapted; read: source). `w = min(R a / (T tan(slope)), 1)` *Source:* O'Loughlin 1986 eq. 1; Montgomery and Dietrich 1994 eq. 1. O'Loughlin uses the surface gradient, as here; Montgomery and Dietrich the sine of the slope, from which the tangent gives 1.5 % less at 10 degrees and 6 % at 20. transmissivities are assumed, so its level is too. Used by weald's tiles coupling as an option; the engine's water table replaces it.

**the stream of a small cell** (prior; read: none). `its own channel or water; else the cell where most of its pixels first meet one on their way down` experiments/cell_streams.yaml. The largest flow in a cell stands for it. A cell by a ditch names the ditch.

**five parts of a square** (adapted; read: source). `ground that is neither water, bank nor floodplain, sorted by slope over the way to a channel, in equal parts; a channel is mapped water, or drains hollow_m2 / slope^2` *Source:* Montgomery and Foufoula-Georgiou 1993. the threshold is from one valley in California; the floor on slope is a guess (experiments/five_parts.yaml). The optional requirement that drained area peak along a row or column is a prior. On oblique spurs it can still give mean distances that differ by over 10% between pixel sizes (experiments/steep_hollows.yaml). The valleys option places inferred channels at local minima of slope on ground bending upwards, within valley_search_m along each axis of such a peak meeting the threshold. This prior passed on smooth artificial spurs only. It can miss a steep valley with no local slope minimum.

**strips of water and bank** (prior; read: none). `bank strip = clip(bank_widths * W, bank_min_m, bank_max_m) on each side` for channels drawn as lines we fit the direction from connected pixels within two steps (sigma^2 = 2 pixels). We count the area of each pixel inside each strip, clipping both strips half a grid step beyond the terminal centres..

**habitat classes** (prior; read: unread). `steep, else floodplain, else by height over the stream in band_edges_m` *Source:* bands follow the idea of Swenson et al. 2019. classes use the terrain's height over the stream, not its height over the water.

**narrow mapped water** (prior; read: none). `banks only beside water under river_max_width_m wide that a channel meets` lakes and estuaries get no riverbank.

**cell means by class** (prior; read: none). `area-weighted mean over the pixels of a class` a class has one condition per cell; the spread inside it is lost.

**water without what people dug** (prior; read: source). `keep water on a natural river link, a natural lake, or a compact pool with a natural name or among hills` *Source:* OS VectorMap District, OS Open Rivers, OS Open Names, HydroLAKES. an option (water=natural), used for every experiment here.

**geology classes** (prior; read: source). `first keyword found in the BGS description` *Source:* landsim. ordered keyword rules.

**base status** (prior; read: source). `b = 0.5 bedrock + 0.5 cover; bedrock alone where there is no cover` *Source:* landsim. a 0 to 1 score by rock and cover, not a measurement.

**named soil textures** (adapted; read: source). `the first and the coarsest texture in the range the map names; peat and varied ground give none` *Source:* British Geological Survey, Soil Parent Material Model 1 km. the map names a range for what the soil forms from. Which end to use is a rule of the engine.

**gleyed share** (published; read: source). `sum over the unit's eight parts of the percentage that is Gleys` *Source:* Soil Survey of Scotland Staff 1981. 2013 classification. Scotland only, and only when asked for.

**transmissivity** (prior; read: none). `by cover, else bedrock: 100, 20, 10 or 5 m2 a day` only the order of the materials is argued for.

**smoothed heights** (measured; read: own). `cubic spline through heights 50 m apart, read at the middle of each pixel` against lidar at 25 m on two build squares nearer than the 50 m squares and than straight lines between them, but for flat ground, where nothing helps (experiments/fine_cuts.yaml).

**natural lakes that a dam changed** (adapted; read: secondhand). `today's reservoir, its shore moved in evenly until the surveyed area is left` *Source:* Murray and Pullar 1910. areas read by hand from the 1910 volume. The survey missed the mark set against today's map on other lochs, twice; good to about a quarter. Where the old shore lay is a guess (experiments/dammed_lakes.yaml).

**measured flows of the ground** (adapted; read: source). `drift: T = K * wet metres, and K downward; rock: T by unit` *Source:* MacDonald et al. 2012 (sandy drift); Klinck et al., Environment Agency W28, and Wealthall et al., W29 (clayey till, lake clay); Allen et al. 1997, Jones et al. 2000, Graham et al. 2009, BGS OR/15/028 (rock); Dixon et al. 2018, Chandler et al. 1990, Hobbs et al. 2002 RR/01/02 and the South East Strategic Reservoir report 2025, appendix 5.2 (solid clays). medians put on the units of the BGS 1:625,000 map; the wet thickness is assumed (experiments/tight_ground.yaml). Kimmeridge Clay and Gault stand in for all Jurassic and Cretaceous clays.

**potential evaporation** (published; read: secondhand). `PET = 16 (10 T / I)^a * day length / 12 * days / 30, I = sum (T / 5)^1.514` *Source:* Thornthwaite 1948; Thornthwaite and Mather 1957; Willmott et al. 1985 above 26.5 degC; FAO-56 eqs. 24, 25, 34. day length read in FAO-56; the formula and its constants in Willmott et al. 1985 eqs. 10 to 13. Thornthwaite 1948 and Mather 1957 not read.

**potential evaporation from the daily range** (published; read: source). `PET = 0.0023 (T + 17.8) sqrt(Tmax - Tmin) 0.408 Ra` *Source:* Hargreaves and Samani 1985; FAO-56 eqs. 21-25, 52. an option; eq. 52 is read in FAO-56. Hargreaves and Samani eq. 4 prints 0.00023, ten times less than FAO-56 gives.

**potential evaporation from sun, damp and wind** (published; read: source). `PET = (0.408 D (Rn - G) + g 900 / (T + 273) u2 (es - ea)) / (D + g (1 + 0.34 u2)), each month` *Source:* Allen et al. 1998, FAO Irrigation and Drainage Paper 56, eqs. 6 to 8, 11 to 13, 35, 37 to 40, 43 and 47. used for the national river lines (evaporation from sun, damp and wind); an option elsewhere. The paper's page shows its equations as pictures, so the numbers are checked by its worked example 17, which the code repeats. The share of clear sky is held over 0.3, for months with hardly any sun.

**averages of the air carried over land the sea has taken** (measured; read: data). `layer = sum(w layer_i) + rise (height - sum(w height_i)), w = 1 / distance squared over the 30 nearest squares under 200 m; rise by a plane through east, north and height fitted within 100 km` *Source:* own. tried by hiding belts of today's coast (experiments/drowned_air.yaml): the year's evaporation comes out 2.4 % off in the middle within 25 km of the sea, 3.2 % within 50 and 2.5 % in the east, for 4.0, 5.4 and 3.5 % by the nearest square. The numbers in it were chosen and not tuned.

**drawn weather** (adapted; read: source). `T = T_mean + dT(year); P = P_mean * rP(year); PET = PET_mean * rPET(year)` *Source:* TerraClimate (Abatzoglou et al. 2018). runs of five recorded years dealt out without repeats, each month's trend removed. TerraClimate's PET is Penman-Monteith; its ratios are put on a Thornthwaite mean.

**canopy, rain caught and demand** (adapted; read: source). `I = interception * c * P; D = d * max(PET - I, 0); d = open_demand + (1 - open_demand) c` *Source:* ForClim, Huber 2019 ch. 2; Bugmann 1996. the sources have a closed canopy; the share for open ground is ours. Rain caught is lost whether or not PET allows it.

**snow** (published; read: source). `snow <- snow + share * (P - I) - melt; share by the month's mean: all snow at -1 degC or below, all rain at 3 or above; melts what the melt rule allows` *Source:* ForClim, Huber 2019 ch. 2. ForClim's limits.

**snow by drawn days** (adapted; read: source). `share = E[f(T) (1 + rain_warmth (T - t))], f all snow at -1 degC and none at 3, T normal round the month with spread day_spread` *Source:* ForClim, Huber 2019 ch. 2. an option. The limits are ForClim's, laid on days. The spread and the rain are measured at stations; nothing is fitted to snow (experiments/snow_days.yaml).

**snow on exposed ground and in hollows** (prior; read: own). `Draw daily temperature spells (AR(1) persistence 0.77, spread 2.7 degC) and daily rain fractions by warmth (with optional wet-day spells). Scale wind exposure from (1 + gust_height z) max(1 + hill_shear hill_lift, 0) between flat-ground 200 and 400 m bounds (reducing to the elevation ramp when hill_lift is zero or absent). Move fresh snow from open ground into sheltered hollows (0.25 of area) up to a relief limit, suppressed under canopy cover; snow_patches also supports an experimental exposed-ground extra-thaw multiplier. Count snow-lying days on the exposed patch (>= 1 mm water).` *Source:* experiments/snow_drifts.yaml. Opt-in engine rules snow="drifts" and snow="drifts_wet" (off by default); release default remains snow="month_mean". Temperature persistence, rain-warmth table and wet-day chance bounds are measured at MIDAS build stations (experiments/day_spread.py, experiments/day_rain.py); altitude and terrain wind factors reuse gust_height (BS EN 1991-1-4) and hill_shear (Taylor & Lee 1984); area split, transfer, relief, wet-day persistence and flat-ground exposure bounds are priors..

**worse years than recorded** (prior; read: none). `a year in the worst twentieth in one of five ways has its departures multiplied by Q(p) / mean Q over its rank, Q a generalised extreme value curve with the record's L-moments` an option, off. It failed on build and test spans (experiments/worse_years.yaml).

**snowmelt** (published; read: source). `M = (melt_open - melt_shade * canopy) * days * E[max(T, 0)], T normal round the month with spread day_spread` *Source:* Kuusisto 1980. the old rule, melt="forclim": 0.5 mm a degree-day over -1 degC, and all that is left from 5.5 degC (Huber 2019).

**one soil store** (published; read: source). `E = min(supply_max_mm W / Wmax, D); W <- min(W + P - I - E, Wmax)` *Source:* Bugmann 1996 pp. 2060-2061; Huber 2019 ch. 2 eqs. 1-9. levels simple (a month at a step, as the source) and fine (20 steps).

**water from under the soil** (adapted; read: secondhand). `dW/dt = P - D until `free` mm are gone, then P - D W / (Wmax - free); what is over Wmax drains; rain P and demand D even over the step, solved exactly` *Source:* Wellings 1984; Wellings and Bell 1980; Roberts and Rosier 1994. option `deep`, off by default; on slopes of chalk bare of drift, and by name of clay and sand at two ends. Full use to 187 mm is measured under grass and barley; that use then falls in a straight line is assumed, and the authors found no rule. experiments/deep_store.yaml.

**rain past a soil not yet full** (prior; read: own). `drain = max(P - D, 0) (W / Wmax)^passes besides what is over Wmax; only the rest of the rain enters the store` *Source:* experiments/rain_passes.yaml. off by default (`passes`). GR4J's form for small rains, with 2 for the power (Perrin and others 2003, eq. 3; checked by the project's librarian). Foretold, then met on 96 English rivers with their own crops and towns; no gain on wells, and little at Wicken.

**two soil layers** (prior; read: secondhand). `each layer gives all that is asked until half empty, then in proportion to what is left; the top is asked first, for its share of roots` *Source:* shape as in FAO-56 (eq. 84 idea); root share from Jackson et al. 1996. level detailed, 20 steps a month; what the top cannot give is asked of the layer below.

**drought index** (adapted; read: source). `index = sum(E) / sum(D) over months of 5.5 degC or more` *Source:* Bugmann 1996 eq. 6, which gives the shortfall over the whole year; here the share met, in months of 5.5 degC or more, as Huber 2019. the water that rises from the table counts as drawn.

**water table** (adapted; read: secondhand). `dS/dt = gain - S / recession_days; level over the stream = S / (1000 Sy) (flat) or (S / (1000 Sy)) * (z / mean_z) for S > 0 (sloped)` *Source:* Brutsaert 2008. one store a place. By default flat; with table_shape="sloped" pinned at the stream (0) and rising proportionally with height over the stream so area-weighted mean equals S / (1000 Sy) and all habitats saturate together at S_top; under tidal ground only what stands over the sea rises so. Below stream level the stream feeds the ground, without limit unless the level is limited.

**stream lends what it carries** (prior; read: none). `lent = min(near S / recession_days, flow left this month), S below the stream; the bank takes its share of the flow first` level limited, not the default. The flow and the share of land near the stream come from outside.

**floor that holds water up** (prior; read: none). `held += drainage - rise - held (1 - exp(-days / seep_days)), at most 1000 Sy base; soil below its surface is refilled from it` only where a place gives a depth for the floor, or is open bog. What passes the ground surface runs off.

**loose surface peat** (adapted; read: source). `Sy = 0.40 at the surface, in a line to the peat below at 0.15 m; side-flow T = 10^(2.91 - 14.1 z) m2 a day, leaving as pi^2 T h / (4 L^2) + T s / L, where L is twice the mean distance to a channel and s the slope` *Source:* van der Schaaf 1999, sections 6.2 and 6.3, appendix D. only over a floor, and only where a place gives a mean distance. Measured on two Irish raised bogs.

**bog moss dries** (adapted; read: secondhand). `demand x 0.70 while water is more than 0.15 m down` *Source:* Schouwenaars 1990. only over a floor, and only where a place says its cover is moss. A single step, from a lysimeter test on Sphagnum papillosum.

**what counts as open bog** (prior; read: none). `peat on the map, and rain > potential evaporation in the average year; no trees, and a water table in every run` the default. It then gets a floor at the foot of the soil, loose surface peat, moss, and peat's own storage and conductivity.

**mean travel under uniform recharge** (prior; read: own). `double_slope uses 2s in the slope term for loose peat and slabs, keeping L in mound flow` integration only. Water travelling downslope from uniformly distributed starting points travels L/2 on average.

**soil over full ground** (adapted; read: own). `a floor at the foot of the soil; water over it leaves in Sy / (K (pi^2 D / (4 L^2) + s / S)), S the slope_length where given or L, L the local slab_length where given or twice the mean distance to a channel, D the soil, s the slope` only where a place says it is tight. The drainage time of a slab beside a stream, and Darcy's law down the same strip.

**tight layer in the subsoil** (adapted; read: own). `water stands on the layer; K_layer t sinks to the table, the rest leaves in Sy / (K (pi^2 D / (4 L^2) + s / S)), over the surface it runs off. D the soil over the layer, S the slope_length where given or L, L the local slab_length where given or twice the mean distance to a channel, s the slope` off unless a place names the layer, its depth and its leak (`engine.site.parted`). Darcy's law down through the layer at a gradient of one. With pressure_leak (off by default), add saturated thickness divided by D to that gradient. This assumes a freely draining layer of thickness D (prior, experiments/pressure_leak.yaml).

**slope feeds its foot** (prior; read: own). `what runs off over a floor, or sideways over a tight layer, goes in the same step to the next kind of ground down that the place has, over all its land; what the water table gives the stream is spread over floodplain, valley floor and lower slope, and floors there take what they have room for. With bypass_perch a tight layer takes none of this deep flow. All unused water goes to the stream` *Source:* experiments/slope_wells.yaml and experiments/bypass_perch.yaml. off by default (`downhill`). The kinds of ground stand for a slope from top to foot, each giving all it sheds to the one below. Tried on 12 wells of one hillside, of levels read before; not yet confirmed on another.

**fen** (prior; read: secondhand). `low ground on mapped peat that is not bog: a floor at the foot of the soil with no leak, and up to 10 mm a month from the stream while there is room` *Source:* Holman et al. 2026, lowland peat review pp. 23 to 31; Wheeler et al. 2004 pp. 40 to 61. the default; `fen=False` turns it off. Any cover, where a water table is on. Water over the surface runs off.

**nitrogen by ground** (prior; read: none). `low, middle and high for the surface layer, or for the rock where none is mapped; river-laid on banks and floodplains; peat by whether it is bog` offered to weald, which decides what it does to growth. wold follows no nitrogen.

**rise from the water table** (published; read: secondhand). `q = Ks (pi / (n sin(pi / n)) * hb / z)^n, n = 2 + 3 lambda, at most Ks` *Source:* Gardner 1958. the formula agrees with a numerical integral, in a test. Rise meets demand; it never refills the soil.

**river under the bank** (prior; read: none). `level = stage under the riverbank, 0 unless given` level river. The bank draws on and drains to the river. A monthly stage can be passed in; nothing does so by default.

**roots under water** (adapted; read: source). `wetness = root_beta^(100 z), z the depth to water` *Source:* Jackson et al. 1996 table 1. the share of roots below the water table stands for waterlogging; it does not slow evaporation.

**water a soil holds** (published; read: source). `mm = 10 (percent (1 - stones) + hard_stone stones) depth` *Source:* Agricultural Land Classification JP069, 2025, tables 14 and 15. used by the final drought runs. The engine's default is awc_mm_m.

**soil texture** (prior; read: none). `by cover, else rock; riverbank and floodplain silt loam` peat is given the texture of silt loam.

**rain that swings as gauges do** (measured; read: own). `r = max(1 + k (r - 1), 0), then each calendar month set back to its mean; k = 1.27 April to September, 1.23 October to March` an option, off. Set on 8 old Met Office stations; on 7 others the spread is 1.01 and 1.06 of the gauge, from 0.80 and 0.87 (experiments/rain_swing.yaml).

**held floodplain water** (adapted; read: own). `a floor at the foot of floodplain soil; water over it leaves to the river in 4 Sy L^2 / (pi^2 K D), L half the width of the floodplain, D the soil. The width is the share of floodplain in the 1 km square round the cell, one stream to a square` the default; `held_floodplain=False` turns it off. The drainage time of a slab beside a stream. Against soil tubes beside rivers it misses by 0.36 m on test, where the table alone misses by 2.0 (experiments/floodplain_level.yaml). With `through` set and `upward_floor=True` (off by default), water enters from `head` below when the floodplain drops under it and never drains down through the floor (experiments/bare_chalk_floor.yaml).

**winter rain held up by the subsoil** (prior; read: none). `share held = 1 - (1 - a)(1 - b): a the part of the conductivities measured in the subsoil that are under the spare rain of December to March, b the same for the drift below it, or the rock where no drift is mapped; each taken as log-normal` an option, off: a map of tight ground, not of wet winters. Checked, not fitted, on 2,531 building pits of the National Soil Inventory, England and Wales: ranks the gleyed at 0.650, where 0.5 is luck, and holds water on 0.25 of the ground at pits of which 0.42 are gleyed. It passes its mark on where and fails its mark on how much (experiments/winter_held.yaml).

**water held on a layer in hill soil** (measured; read: source). `share of the ground over a layer leaking under l mm a day = the normal curve of (log l - log middle - PERCH_SLOPE x tangent of slope) / PERCH_SPREAD, told at the leaks of PERCH_LEAKS; the layer at PERCH_DEPTH_M, and the water over it the engine's own` *Source:* the soil map of Scotland at 1:250,000; pits and borings over 200 m (experiments/hill_held.yaml). an option, off. Fitted to held hill soils, gleys and peaty gleyed podzols, on building squares and told on squares held back: rain and slope miss by 0.84 of one share's and rank at 0.685; the kind of ground adds 0.022 of the miss, -0.024 to 0.060, so none is read. The engine holds water within 0.4 m in winter up to a leak of 1.36 times the year's spare rain as printed, which reads low and is nearer 1.5, putting the map's half-held rain at a leak nearer 1.2 than 1 mm a day. On borings of England and Wales that level holds 0.09 to 0.18 too much ground, so the middle is carried as a band, which covers the 1.2 (experiments/hill_ground.yaml, hill_held.yaml). No peat map set it, and Scotland's cannot judge it, being drawn in part from the same soils.

**likely gleyed ground** (prior; read: none). `rank of the share held up (rule above) + rank of the spare rain of December to March over the tangent of the slope, both among all of Britain's mineral ground; wet from the cut up` an option, off, and read by no other rule. Short of its own mark on how much is wet, and Scotland's level is not known.

**fine cells by the square** (prior; read: none). `ground of each kind in a square is the mean of its cells by area, texture and rock the commonest; bog and fen that cover part of it are ground of their own; each cell has the water that its kind of ground has in the square` ground water passes between the kinds of ground of one square and not from place to place: worked by themselves, cells of 100 m dry a valley floor by 0.34 m (experiments/cell_rivers.yaml).

**hill peat** (measured; read: own). `share = clip((rain - evaporation - 800) / 400) * clip((16 - slope) / 8), on whole habitats, wettest first` an option, off. Chosen on build squares of the peat maps; as a step it finds 60 % and is 68 % right on test (experiments/peat_map.yaml).

**depth of peat** (measured; read: own). `1.6 m under 10 m above the sea, 0.65 m where the geology maps peat, 0.2 m elsewhere` stands apart: no store reads it yet. Middles of the build half of England's peat depth survey; on test off by a factor of 1.65 in the middle, 2.5 on low ground (check 2.5).

**soil texture as named** (measured; read: own). `the coarsest texture named where yearly rain > COARSE_RAIN_MM, else the first; the lookup where none is named` the default. Chosen on soil profiles; on others the right group for 0.74, the lookup 0.33 (check 4.2).

**organic acids** (published; read: source). `A = m DOC / (1 + 10^(pK - pH)), pK = a + b pH + c pH^2` *Source:* Mapping Manual eq. 5.47 after Oliver et al. 1983; or Santore et al. 1995. two sets of constants; oliver is the default.

**bases carried by water** (published; read: source). `BC = HCO3 + organic anions - H - Al, plus sea salt and strong acid` *Source:* VSD, Posch et al. 2003. the carbonic constant is for 8 degC at every place.

**exchange sites** (published; read: source). `BS = 1 / (1 + (K_H [H] + K_Al [Al]^(1/3)) / sqrt([BC]))  (Gapon)` *Source:* VSD, Posch et al. 2003. the pH at which held, leached and taken bases add up, by bisection.

**calcite** (published; read: source). `soil pH never passes that of water in balance with calcite` *Source:* Plummer and Busenberg 1982. the four constants read in Plummer and Busenberg 1982; they match PHREEQC's wateq4f.dat.

**soil chemistry of a texture** (published; read: source). `density and exchange capacity from clay and carbon; weathering = 500 (class - 0.5)` *Source:* Posch et al. 2003 eqs. 5.1 and 5.2 (density, exchange capacity); Mapping Manual tables 5.13, 5.14. carbon by layer is assumed.

**a year of soil chemistry** (adapted; read: source). `bases + litter + air + weathering + dissolved calcite = held + leached + taken` *Source:* VSD, Posch et al. 2003. litter, uptake, carbonate and two layers are added. Not coupled to the trees.

**pH a laboratory finds** (prior; read: none). `pH after diluting soil water to 2.5 l a kg, base saturation held` a sensitivity, for comparison with measured pH.

**strongest gust in 50 years** (adapted; read: source). `G50 = gust_factor * gust_rise * v_map(x, y) * on_hill(lift)` *Source:* SCI P394 (UK National Annex to BS EN 1991-1-4). a rule for buildings used for trees; the shape of the hill in place of its height rule. Shelter behind hills and open coasts are left out.

**strongest gust in 50 years, by altitude** (adapted; read: source). `G50 = gust_factor * v_map(x, y) * (1 + gust_height * height)` *Source:* SCI P394 (UK National Annex to BS EN 1991-1-4). an option. 28 % too strong above 700 m in Germany (experiments/hill_pairs.yaml).

**flood days of each year** (measured; read: own). `d = d_mean * F^flood_power / mean(F^flood_power), F the flow of October to March` an option. Fitted to 139 English gauges and not tested on others.

**flood days of each month** (adapted; read: own). `d(y, m) = d(y) (flood_winter w_m in October to March, 1 - flood_winter in the rest), w_m = F_m^flood_power over its sum in that half; y from October` an option. Days a year and winter's share are measured at 139 English gauges; that a month counts by the same power as a year is assumed.

**water a flood leaves in the soil** (prior; read: none). `in = min(K d, what soil and the water over the floor lack)` an option. K is the soil's own, wet through, under a head of 1. On riverbank and floodplain only. Booked as taken from the river.

**gust on a hill** (adapted; read: source). `gain = clip(hill_shear * ifft(fft(z) * mean((k.w)^2) / |k|), 0, hill_most); G / G_flat = (1 + gain + gust_shake) / (1 + gust_shake)` *Source:* Taylor and Lee 1984; Walmsley et al. 1989. their gain over single hills carried to any land by linear theory (Jackson and Hunt 1975, unread). Stores carry the lift of each habitat, on 200 m squares. Chosen on 13 German hills, right on average on 14 others (experiments/hill_pairs.yaml).

**strongest gust of a year** (measured; read: source). `G = G50 * (1 + gust_spread * (y(p) - y(0.98))), y(p) = -ln(-ln p), p uniform, one a year for the map` *Source:* Forestry Commission Bulletin 114, figure 2.12. a Gumbel curve fitted to three stations' curves read by eye.

**height of a habitat for wind** (prior; read: none). `height = elevation + h_over_stream - area mean of h_over_stream` takes a cell's streams to lie at one level.

**river lines** (published; read: standard). `flow(pixel) = sum of the runoff of all that drains to it, by month; a channel starts where that area, weighted by rock, passes the channel threshold` *Source:* flow accumulation on D8 directions, standard; the threshold is habitat.channel_share. flow by month on every channel pixel of the 50 m routing.

**directions of rivers** (adapted; read: standard). `terrain cut along mapped rivers, hollows filled, steepest of eight; then turned to follow the way the map says a river runs` *Source:* fill and D8 by pyflwdir; mapped rivers from OS Open Rivers. which way each pixel drains.

**bed along each stem** (adapted; read: source). `along the largest branch into each pixel, z(down) = min(z(down), z(here)) but no lower than the terrain there less carve_max_m; a smaller branch is lifted at its mouth to the bed it joins` *Source:* landsim rivers.py, bounded so a pit on a feeder or a line climbing a hill cannot set the bed below it (experiments/carve_pits.yaml). surface of the river along its line.

**river slope** (prior; read: source). `fall over a stretch of slope_widths bankfull widths, within slope_min_m and slope_max_m, and no less than slope_floor` *Source:* landsim rivers.py. slope used for depth and speed.

**river width** (adapted; read: source). `w = width_at_mean * Qm^width_exp * (Q / Qm)^station_width_exp` *Source:* form and exponents at a station: Leopold and Maddock 1953; along rivers: fitted to the River Habitat Survey (experiments/river_size.py). water width at any flow.

**survey water width** (measured; read: source). `w = exp(survey_intercept) * Qm^survey_flow_exp * (Qm / area_km2)^survey_specific_exp. With a matched polygon use mapped coefficients instead and multiply by mapped_m^mapped_width_exp. For median cross-sections use section coefficients and section_m^section_width_exp. With a line match and no section multiply the flow estimate by line_scale` *Source:* River Habitat Survey (Environment Agency, OGL v3, experiments/survey_width.yaml, experiments/reach_width.yaml and experiments/line_width.yaml). typical wetted width fitted by smoothed absolute log error on English build sites, with the median observed to predicted ratio for lines.

**bankfull river width** (measured; read: source). `W = bankfull_at_mean * Qm^bankfull_exp` *Source:* River Habitat Survey (Environment Agency, OGL v3; experiments/river_width_floods.yaml). bankfull width at mean flow fitted by L1 to 983 least-modified English build sites.

**flood days over the natural bank** (measured; read: own). `days = exp(flood_days_intercept + flood_days_bare_chalk * bare_chalk + flood_days_runoff_exp * log(max(runoff_mm, flood_days_runoff_floor)) + flood_days_floodplain * min(floodplain, flood_days_floodplain_cap)); longest, wet_year and winter are fixed shares or multiples` *Source:* Environment Agency Hydrology API (OGL v3) and BGS 625k; experiments/river_width_floods.yaml and experiments/floods.yaml. days a year over the 1.5-year annual maximum daily flood, fitted by L1 to 139 English build gauges; opt-in beside the pinned GAUGED_FLOOD_DAYS default.

**river depth** (adapted; read: source). `d = run_at_mean * Qm^depth_exp * S^depth_slope_exp * (Q / Qm)^station_depth_exp, times riffle_share on a riffle` *Source:* form and exponent at a station: Leopold and Maddock 1953; the rest fitted to the River Habitat Survey (experiments/river_size.py). water depth along a run or over a riffle, at any flow.

**river speed** (published; read: standard). `v = Q / (w d)` *Source:* continuity. mean speed of the water. No speed has been tested.

**runoff by month** (adapted; read: own). `months = what the engine passes below the soil under grass on silt loam 1 m deep, scaled to the yearly runoff of habitat.runoff` *Source:* own; the scaling keeps the year, which is nearer the gauges (experiments/two_balances.yaml). when in the year water leaves the land. One soil everywhere.

**water that waits in the rock** (measured; read: own). `Q = (1 - share) R + share * R after a store that empties by 1 - exp(-t / wait_days)` *Source:* a linear store, standard; shares and days fitted to 195 near-natural gauges (experiments/autumn_rise.py). Which rock is which: own grouping of BGS 625k classes. summer flow of rivers on chalk, sand and limestone.

**rivers end at the shore** (prior; read: none). `a kilometre or more at or under 0 m with no mapped river beside it is sea` takes the flat sea of the terrain off the ends of rivers. Drained land under the sea keeps its mapped rivers.

**ways across the land** (published; read: standard). `cost of a step = distance * cost of the ground, felt along its line, + climb * |h| + steep * h^2 / d; ways are the cheapest by Dijkstra` *Source:* Dijkstra 1959, standard; the weights of a line that crosses two pixels are own. cheapest way for a mover that hands in its own costs. Nothing here knows who moves.

**traffic and its places** (adapted; read: standard). `share of the ways between all pairs of places that pass a pixel, not counting a way within gate_m of its own ends` *Source:* betweenness, standard; places on a square lattice of spacing_m, own. where ways squeeze together.

**gates** (prior; read: none). `the gate is the spot whose shutting adds most to the cost of all ways; its stretch is where most of its ways pass one after the other` *Source:* own. choke points of a piece of land, for movers. No choke point has been checked against a record of movement.

**rooting depth** (adapted; read: own). `min(species, soil, summer water table)` *Source:* minimum of limits, own. how deep a tree roots, for a plant model that asks.

**what a run through history may read** (prior; read: none). `climate, rock, drift less what was laid since the ice, slope, aspect and land; any other layer is an error` *Source:* own. keeps today's peat, soil, silt and floodplain from the runs that should arrive at them.

**climate of each thousand years** (published; read: source). `today's averages + (T - T0), * P / P0, * E / E0, from model snapshots 1,000 years apart, straight lines between, smoothed over 60 km` *Source:* Beyer, Krapp and Manica 2020, HadCM3; the change laid on local averages is the usual delta method. warmth, rain and evaporation of any age, from the release under CC BY 4.0. Land under ice is blank at that date.

**climate of each century by a second model** (published; read: source). `today's averages + (T - T0), * P / P0, * E / E0, each century, T the middle of the least and most; damp, cloud and wind held at another model's year 0` *Source:* Karger et al. 2023, CHELSA-TraCE21k, CCSM3; the change laid on local averages is the usual delta method. the climate named trace, off unless asked for.

**from the early 1900s to now** (measured; read: source). `mean of 1901 to 1930 against 1981 to 2010, by month` *Source:* HadUK-Grid 5 km, Hollis et al. 2019. the model's year 0 is not today's averages.

**evaporation of another climate** (published; read: source). `FAO-56 Penman-Monteith at sea level, sunshine as 1 - cloud` *Source:* Allen et al. 1998. read only as a ratio of two climates.

**ground at the start** (adapted; read: source). `one flat piece a square on 0.5 m of soil, texture by drift or rock; tight where T tan(slope) / 2L is less than rain less evaporation` *Source:* Swinnen et al. 2019 for the soil; tight ground from Darcy's law, own. what bogs start on.

**distance to a channel** (adapted; read: own). `mean over 25 points of a square of the distance to the nearest mapped channel` *Source:* own. how far a bog's water runs. The rivers are today's.

**growth of peat** (adapted; read: source). `made = 0.06006 T^1.134; reaches the water: P exp(-k d z / P); rots by OXIC above the water and ROT in it, both with warmth` *Source:* Swinnen et al. 2019 for growth, rot in air and warmth; Frolking et al. 2010 for litter; Clymo 1984, secondhand, for rot in water. thickens peat between moves of the ground. Keeps too much litter where water stands within 5 cm of the surface (experiments/peat_nation.yaml).

**bog as a class of ground** (prior; read: none). `share of bog = n / parts x the share of the slopes, n the parts that hold peat; its peat and water are those of the n // 2 + 1th wet part, slowest to drain first` *Source:* own. joined runs with peat grown in parts of a square (experiments/bog_class.yaml). A part is bog from 0.1 m until under 0.01 m is left.

**bog by the cell** (prior; read: none). `a cell is bog, whole, while its own peat holds; it takes the peat grown on the 100 m cell it lies in` *Source:* own. joined runs on cells finer than 1 km (experiments/bog_by_cell.yaml).

**litter by plant** (adapted; read: source). `each part m of the litter rots by dm/dt = -k m^2 / m0; way z buried with it: z L / 50 = sum of a ln(1 + k t) / k, so what is left of each is 1 / (1 + k t)` *Source:* Frolking et al. 2010, table 1; Mao et al. 2018, p. 3; Moore et al. 2007, p. 3. option by_plant of a bog run, off. k follows warmth month by month over its sum at Mer Bleue, with no rot in frost.

**litter under water and as roots** (adapted; read: source). `litter kept: P exp(-k d (z + 0.3 x 0.3) / P); a root put x under the surface has z - x + 0.09 m still to go, or 0.09 exp(-(x - z) / 0.3) under the water` *Source:* Frolking et al. 2010, equations 7 and 9, tables 1 and 2, section 2.1. options of a peat run, off (experiments/peat_rules.yaml). Each litter is taken to be buried at the rate of the whole.

**tree anchorage on gley and bog** (adapted; read: source). `gleyed = mapped share on mineral ground, zero on bog. creg_soil = 156.7 / 162 on bog, 1 elsewhere` *Source:* weald processes.rates.CREG_SOIL (Nicoll et al. 2006). Mapped or grown bog stands for deep peat regardless of depth. Use the fine soil map first, then its square, then zero in gaps. Omit gleyed where the whole window lacks data..

**water for trees on a map** (adapted; read: source). `years of water worked with the crowns of the block before; warm and cold month, degree days over 5 and 5.5 degC` *Source:* weald's ground contract. ground for a tree model over a window of the national map.

**water of squares on finer cells** (prior; read: none). `a cell takes the water of its own kind of ground in its square; tas = its climate + LAPSE x (its height - the evened mean of its square); a square's parts that are bog lie on the cells that hold the same place in the order of slope` *Source:* own. a window on cells finer than 1 km, by name (experiments/arran_cells.yaml). Ground water passes between kinds of ground of a square and not between cells. Land from the sea comes with soil of no age, and grows a bog no sooner after than its square did from bare ground.

**land the sea has taken** (prior; read: none). `own height and drift; slopes, soil and rock of one of the 30 squares of the lowland nearest in slope on the same drift` *Source:* own. a guess by name, in a store of its own that is not passed on.

**water handed down the river** (prior; read: none). `what a square may take in a month = what those above it had, less what they took, plus what they gave, over its own land` *Source:* own. a month of water balance along the net of squares, with no days on the way.

**the sea behind the rivers** (adapted; read: source). `level = mean sea level + POND * SPRING * the moon's tide; a river stands at it where every bed between it and the sea lies below. Silt fills what it stands over at SILT_M * exp(-far / SILT_E_M) a year` *Source:* Bradley et al. 2011 and Ward et al. 2016 in PALTIDE, Scourse et al. 2024; the backing up is landsim hydro.coastal_stage. an option of the fens' run, off (experiments/peat_sea.yaml). Beds and ground are today's, the silt and peat laid since in them, unless `laid_since` takes them off. By the name `shore` a map run also takes the change of this level since today as that of the mean sea, any change of the tide in it.

**bogs and fens through time** (adapted; read: own). `every EVERY years: YEARS years of water on the ground as it stands, then the peat of that time` *Source:* own. peat from bare soil to today. Bogs start too early; fens lie where the caller says. With monthly_rot, off, old peat rots at each month’s warmth and exposure (experiments/monthly_rot.yaml). With bound_peat, an experimental prior, the loose litter path ends at the bog floor and months below it count as exposure of the whole column. With `warmest`, off, no litter is kept while the warmest month is over it. With `closes`, off, what a tight layer lets down falls evenly to nothing over so much peat; it did not help the place of bogs (experiments/thin_floor.yaml). With `clog_ratio`, off, young hillside conductivity relaxes asymptotically toward `side_k` instead of pure exponential decay; with `raw_k`, off, mineral soil before `BOG_M` uses that initial litter rot rate instead of `LITTER_K`; with `spread_parts`, off, bog spreads laterally across ordered terrain parts carrying only leftover interval time after a crossing. With `spread_timed`, off, linear net growth (a prior) also limits travel to time after local establishment.

**lateral spread of bog** (published; read: source). `m a year = exp(a + b_s * slope_deg + b_f * fines_pct + b_l * lat) / 100` *Source:* Juselius-Rajamaki et al. 2023, table 3 (27 mire margins in Finland, 61.8 to 69.3 N, CC BY). lateral paludification speed used when `spread_parts` couples ordered terrain parts inside a square (experiments/bog_starts.yaml).

**ground a stream feeds** (prior; read: none). `L = sqrt(K * DEEP_M * SEASON_D / yield); near = mean over 50 m pixels of exp(-distance to the nearest stream / L), less the riverbank share` *Source:* own; the reach of a change of level in ground of diffusivity K D / S after time t. the share of the land that may draw on its stream, at the levels limited and lent.

**seasons of a stream** (measured; read: own). `flow of a month = mean flow of the lines * runoff of 100 squares spread over the country that month / their mean, three years to settle` *Source:* experiments/dry_months.py. one swing for every stream, for its own land alone leaves a stream of the dry east too little in summer.

**bankfull flow by chalk, basin area and slope** (measured; read: own). `bankfull / mean flow = 1 + (R - 1) * (area / reference area)^a * (slope / reference slope)^b, where R varies linearly (or geometrically when `geometric` is true) with chalk share between the two supplied ratios` *Source:* experiments/gravel_floor.yaml, experiments/bankfull_shape.yaml and experiments/bare_chalk_floor.yaml. The first building trial used all-chalk bedrock ratios from gravel_floor and fitted the two powers on build gauges whose slope the map shows; slope came out at 0 and area did not help on areas left out, so neither power was adopted. Replacing all chalk with bare chalk (excluding confining drift, BARE_CHALK_BANKFULL = 7.7 to 1.95 from build medians) cuts mean error on 81 spent gauges from 0.336 to 0.299 (linear) or 0.303 (geometric) mean-flow depths, with 90% area-bootstrap deltas strictly below zero. Only three build gauges set the chalk end. Linear bare chalk improves five of fifteen spent areas and fares slightly worse on build. Neither bare rule beats all chalk on the six floodplains with upward flow at twenty steps..

**springs on chalk floodplains** (prior; read: own). `through = soil conductivity K on floodplain over local chalk and zero elsewhere. With tight cover and a limit use open_share * K + (1 - open_share) * min(K, tight_mm)` *Source:* experiments/upward_wood.yaml. An optional restriction on upward flow. The choice of chalk was fitted to building results. It retains support at Hunworth, Boxford and Upavon while excluding the gravel and sandstone where the simulated woods thinned. Local rock alone cannot tell us where springs rise. The optional limit uses the same cover classes as bare_chalk and a user-supplied conductivity. A user may leave a fraction of tight ground open in parallel under the same head. The fraction is assumed (experiments/bare_chalk_floor.yaml).

**ground water under a plain** (published; read: standard). `river below the plain = deep * (bankfull^b - (roughness * Q/Qm)^b); the ground water follows it by exp(-t / lag), lag = 4 S b2 / (pi2 T)` *Source:* the slowest term of drainage from a strip between two streams, standard; experiments/gravel_floor.yaml. For an open floor (off by default). The optional monthly mean integrates the exponential over each month at constant river stage and carries the end level into the next month (experiments/bare_chalk_floor.yaml). Optional seasonal channel roughness multiplies Manning's n relative to the bare winter channel (experiments/boxford_stage.yaml).

**warmth and rain on the coast that HadUK-Grid leaves out** (measured; read: data). `as averages of the air carried over land the sea has taken, for monthly warmth and rain; no rain under nil` *Source:* own. option `coast` of a cut, off by default. 4,880 hidden coastal squares miss the year's rain by 30 mm and its warmth by 0.06 K, for 149 and 0.36 by CHELSA (experiments/coast_rain.yaml). Squares with little land lie further out than any hidden one.

**thin soil on chalk and limestone** (prior; read: secondhand). `depth = THIN[class] exp(-slope / 20)` *Source:* own. option `thin`, off by default. The classes say what can be dug at 0.5 and 1 m; their middles are taken. 49,952 borings in England and Wales bear it out on chalk and limestone, and lean shallow; 1,962 pits did not, and lean deep (experiments/thin_soils.yaml).

**one value for a cell** (prior; read: none). `means of the fine terrain; geology by the commonest class of 200 m squares, the first of a tie; soil no deeper than a mapped depth to bedrock` *Source:* own. static fields of a cell.

## Appendix B. Every number

| Name | Value | Mark | Read | What it is, and its source |
|---|---|---|---|---|
| channel_min_km2 | 1.0 | prior | none | prior: smallest drained area that holds a channel |
| channel_chalk_km2 | 16.0 | measured | own | measured: median area drained by natural OS Open Rivers heads on bare chalk (17.2 km2 south, n=328; 9.2 north, n=30). Limestone and covered chalk are near 1 |
| wet_slope_floor | 0.001 | prior | none | prior: gentlest slope that still drains |
| wetness_rescale | 0.1967 | measured | own | measured: class wetness over per-cell wetness, both averaged over the land of Britain (0.105 / 0.535, natural water). One number for every cut, so a cell does not depend on its box |
| wetness_pixel_m | 50.0 | prior | none | chosen: a / tan(slope) depends on pixel size, so terrain is averaged to the nearest size that divides a cell |
| river_carve_m | 30.0 | prior | none | prior: depth mapped rivers are cut into the terrain for routing only, so flats drain along them |
| transmissivity_unknown | 10.0 | prior | none | prior: m2/day where there is no geology |
| river_burn_km2 | 10.0 | prior | none | prior: rivers at least this large take their course from the context terrain |
| bankfull_x_mean | 5.0 | prior | none | prior (landsim priors/rivers.yaml): bankfull over mean flow, British rivers |
| width_coef | 3.33 | published | secondhand | Hey and Thorne 1986: bankfull width = a Q^0.5, a = 4.33 grassy to 2.34 wooded banks |
| bank_top_coef | 0.497 | measured | source | measured: height of the bank top over the water = a W^b, m, on 1355 of the least modified River Habitat Survey sites; 70 to 89 % of the others fall within a factor of 2 (experiments/bank_height.py) |
| bank_top_exponent | 0.421 | measured | source | measured: as bank_top_coef |
| bed_reach_m | 250.0 | prior | none | prior: a river's level is the median ground of its pixels this far up and down it. On 125 squares of lidar the middle river pixel then misses by 0.63 m and not 0.76 (experiments/ground.yaml) |
| bank_top_min_width_m | 1.0 | prior | none | prior: a narrower channel has the banks of one this wide |
| bank_widths | 1.0 | prior | none | prior: riverbank strip as a multiple of channel width, each side |
| bank_min_m | 5.0 | prior | none | prior: narrowest strip, about one tree crown |
| bank_max_m | 30.0 | prior | none | prior: widest strip |
| river_max_width_m | 200.0 | prior | none | prior: mapped water wider than this is a lake or estuary and gets no riverbank |
| floodplain_min_km2 | 10.0 | prior | none | prior: smallest drained area with a floodplain |
| floodplain_b | 0.3 | published | source | Nardi et al. 2019 (GFPLAIN): flood depth in proportion to area^b; a coefficient of 1, in m and km2, is pyflwdir's |
| hollow_m2 | 2000.0 | published | source | Montgomery and Foufoula-Georgiou 1993, Tennessee Valley, California: a channel begins where area x slope squared passes this, m2 |
| valley_search_m | 50.0 | prior | none | prior: look this far along each axis for a channel near a valley bottom, one Terrain 50 pixel |
| hollow_far_m | 5000.0 | prior | none | prior: a longer way to a channel counts as this |
| hollow_slope_floor | 0.01 | prior | none | prior: gentler ground counts as this steep where channels begin |
| steep_deg | 30.0 | prior | none | prior: near the angle of repose of loose debris |
| band_edges_m | (2.0, 10.0, 40.0) | prior | none | prior: height above the nearest stream; bands follow the idea of Swenson et al. 2019 |
| evaporation_exponent | 2.0 | published | secondhand | Turc 1954, Pike 1964: yearly evaporation = P / (1 + (P / PET)^n)^(1/n), PET Thornthwaite and Mather |
| runoff_unknown_mm | 300.0 | prior | none | prior: yearly runoff where there is no climate |
| soil_max_m | 1.5 | prior | none | prior: deepest rooted soil |
| soil_slope_deg | 20.0 | prior | source | landsim t0 rule: depth falls as exp(-slope/20) |
| supply_max_mm | 120.0 | published | source | ForClim kCw: evaporation from a full store, mm a month |
| interception | 0.3 | published | source | ForClim kIcpt: share of rain and snow caught by a closed canopy |
| grow_t | 5.5 | published | source | ForClim kDTT: months at least this warm count in the soil-water index, degC |
| snow_t | -1.0 | published | source | ForClim: all snow at or below, degC |
| rain_t | 3.0 | published | source | ForClim: all rain at or above, degC |
| melt_mm_dd | 0.5 | published | source | ForClim, the old melt rule: mm a degree-day over snow_t on monthly means; fitted to western American snow on 1 April |
| melt_open | 3.51 | published | secondhand | Kuusisto 1980: snowmelt in the open, mm a degree-day over 0 degC, mean of 12 Finnish stations |
| melt_shade | 1.6 | published | secondhand | Kuusisto 1980: melt lost under a closed canopy, mm a degree-day; 0.16 for each tenth of cover |
| rain_warmth | 0.13 | measured | own | measured: a winter day's rain over the month's mean day, more for each degC over the month's mean; 19 MIDAS stations, 301 to 520 m (experiments/day_rain.py), per degC |
| day_spread | 2.7 | measured | own | measured: standard deviation of daily means within a month, November to February, central England 1961 on (HadCET), degC |
| awc_mm_m | 150.0 | prior | none | prior: water a metre of soil holds for plants, the value weald uses |
| top_m | 0.3 | prior | none | prior: thickness of the top layer, the value weald uses |
| root_beta | 0.966 | published | source | Jackson et al. 1996 table 1, temperate deciduous forest: share of roots above d cm is 1 - beta^d |
| easy_share | 0.5 | prior | none | prior: share of a layer's water drawn without stress (FAO-56 table 22 spans about 0.3 to 0.7) |
| recession_days | 45.0 | published | secondhand | Brutsaert 2008: storage time scale of low flows, 45 +- 15 days |
| loose_yield | 0.4 | published | source | van der Schaaf 1999 section 6.2.4: storage coefficient at the top of little humified peat, without pools |
| loose_m | 0.15 | published | source | van der Schaaf 1999 p. 158, read off figure 6.3, which ends there: depth by which it falls to that of the peat below |
| loose_flow | 2.91 | adapted | source | van der Schaaf 1999 table D.1 and D.2: log10 of side-flow with water at the surface, m2 a day, median of 35 sites on two Irish raised bogs, pp. 368 and 369; from 1.2 to 5.2 between sites, with water no deeper than some 0.2 m |
| loose_fade | 14.1 | adapted | source | the same: fall of that logarithm per m of depth to water, median |
| moss_dry_m | 0.15 | published | secondhand | Schouwenaars 1990, in van der Schaaf 1999 p. 15: depth to water beyond which one moss, Sphagnum papillosum, evaporated less in a Dutch lysimeter |
| moss_dry | 0.7 | adapted | secondhand | the same: 20 to 40 % less; the middle |
| bog_held | 0.33 | published | source | JP069 2025 table 14: water a humified peat holds for plants, share of its volume |
| bog_yield | 0.17 | published | source | van der Schaaf 1999 section 6.2.4: 0.15 to 0.20 below the loose peat |
| bog_k | 0.038016 | adapted | source | Morris et al. 2022 model 1 with its term for hyperoceanic climates, blanket peat at 0.5 m, on 3 samples of such peat; without the term 1.25e-8 m/s, 28 times more; 0.15 g/cm3 and von Post 7 are priors; mm a day |
| fen_yield | 0.12 | published | secondhand | Gilman et al. 1990 in Holman et al. 2026 p. 23: 0.10 to 0.14, peat of the Somerset Levels; secondhand |
| fen_supply_mm | 10.0 | published | source | Gilvear et al. 1997 table 5: groundwater into Catfield Fen, 9 to 13 mm a month December to May; one site; run 0 to 40 |
| open_demand | 0.4 | prior | none | prior: water demand of open ground over that of a closed canopy, weald's value |
| gust_factor | 1.52 | published | source | EN 1991-1-4 eqs. 4.7-4.8 at 10 m over open country (roughness 0.05 m): 3-second gust over 10-minute mean |
| gust_rise | 1.04 | measured | own | measured: ERA5 set right by 7 of 14 coastal stations asks for 1.04 times the UK map, 1.10 on the outer west coast (experiments/sea_wind.yaml) |
| gust_height | 0.001 | published | source | UK National Annex to BS EN 1991-1-4, as SCI P394 p. 20: share the wind gains with each metre above the sea |
| gust_shake | 0.566 | published | source | UK form of EN 1991-1-4, SCI P394: 3 / ln(10 / 0.05): what the 3-second gust adds to the mean wind, as a share of it, at 10 m on open flat ground |
| hill_shear | 2.0 | published | source | Taylor and Lee 1984, as revised by Walmsley et al. 1989 (Climatological Bulletin 23, table p. 7): 2 h / L gained at a ridge's crest, and 1.6 on a round hill |
| hill_most | 1.2 | published | source | Taylor and Lee 1984 (Climatological Bulletin 18(2), p. 8): probable upper bound of the share gained |
| gravel_yield | 0.2 | prior | none | prior: specific yield of sand and gravel under a floodplain |
| gravel_transmits | 300.0 | prior | none | prior: m2 a day, some 3 m of gravel at 100 m a day; 100 to 1,000 shown (experiments/gravel_floor.yaml) |
| flood_winter | 0.89 | measured | own | measured: share of the days over a natural bank that fall in October to March, 139 English gauges (experiments/floods.yaml) |
| flood_power | 3.0 | measured | own | measured: days over a natural bank go as the winter's flow over its mean to this power, 139 English gauges (experiments/floods_years.py) |
| gust_spread | 0.075 | measured | own | measured: fitted to Forestry Commission Bulletin 114 fig. 2.12, read by eye (Larkhill 0.074, Eskdalemuir 0.080, Tiree 0.071): Gumbel scale over the 50-year gust |
| top_m | 0.2 | published | source | the mineral layer Reich et al. 2005 sampled |
| k1kh | 0.02 | published | source | VSD eq. 3.9: carbonic acid at 8 degC, eq2/m6/atm |
| co2_air | 0.00028 | prior | none | carbon dioxide before 1750, atm (ice cores) |
| co2_top | 10.0 | published | secondhand | MM p. V-26, after Bouten et al. 1987: 5-15 times the air in the E layer |
| co2_sub | 17.5 | published | secondhand | MM p. V-26, after Bouten et al. 1987: 15-20 times the air in the B layer |
| weather_kelvin | 3600.0 | published | secondhand | MM eq. 5.39, after Sverdrup 1990 |
| uptake_half | 0.005 | adapted | source | MM p. V-23: plants take no calcium below 5 meq/m3; here half their fill at that (prior shape) |
| field_water | 0.2 | prior | none | prior: water in a field-moist soil, l/kg, for turning pH into its laboratory value |
| deposition | 0.01 | prior | none | prior: bases in rain and dust beyond sea salt, before industry, eq/m2 a year; Glensaugh had 0.015 in 1993-2007 (Stutter et al. 2011) |
| sea_salt | 0.02 | prior | none | prior: calcium, magnesium and potassium of sea salt in British rain, eq/m3; Glensaugh 0.019 |
| carbon_top | 3.0 | prior | none | prior: organic carbon of the top layer, % |
| carbon_sub | 0.7 | prior | none | prior: organic carbon below, % |
| carbon_peat | 40.0 | prior | none | prior: organic carbon of peat, % |
| ph_at_0 | 3.5 | prior | none | prior: pH where base status is 0, for the level `off` |
| ph_at_1 | 7.5 | prior | none | prior: pH where base status is 1, for the level `off` |
| station_width_exp | 0.26 | published | source | Leopold and Maddock 1953, USGS PP 252: width at one place grows as flow^0.26 |
| station_depth_exp | 0.4 | published | source | Leopold and Maddock 1953: and depth as flow^0.40 |
| width_at_mean | 8.04 | measured | source | measured: water width, m, at a mean flow of 1 m3/s. 984 of the least modified River Habitat Survey sites, England (Environment Agency, OGL v3; experiments/river_size.py). On land left out 62 % are within 1.5 |
| width_exp | 0.458 | measured | source | measured: as width_at_mean |
| survey_intercept | 2.251752 | measured | source | measured: log water width in metres at mean and specific flows of one in m3/s and m3/s/km2. River Habitat Survey, 983 English build sites (Environment Agency, OGL v3, experiments/survey_width.yaml) |
| survey_flow_exp | 0.450535 | measured | source | measured: as survey_intercept, slope on log mean flow |
| survey_specific_exp | 0.092735 | measured | source | measured: as survey_intercept, slope on log flow per square kilometre |
| line_scale | 0.790088 | measured | source | measured: median survey to flow width ratio on 95 English build reaches with a mapped line and no section (Environment Agency, OGL v3, experiments/line_width.yaml) |
| section_intercept | 1.630606 | measured | source | measured: log survey width intercept for mapped cross-sections, English River Habitat Survey build sites (Environment Agency, OGL v3, experiments/reach_width.yaml) |
| section_flow_exp | 0.322946 | measured | source | measured: as section_intercept, slope on log mean flow |
| section_specific_exp | 0.086836 | measured | source | measured: as section_intercept, slope on log specific flow |
| section_width_exp | 0.294807 | measured | source | measured: as section_intercept, slope on log median cross-section width |
| mapped_intercept | 1.722311 | measured | source | measured: log survey width intercept where a water polygon matches, experiments/survey_width.yaml |
| mapped_flow_exp | 0.336143 | measured | source | measured: as mapped_intercept, slope on log mean flow |
| mapped_specific_exp | 0.083784 | measured | source | measured: as mapped_intercept, slope on log specific flow |
| mapped_width_exp | 0.252319 | measured | source | measured: as mapped_intercept, slope on log polygon width |
| bankfull_at_mean | 9.596 | measured | own | measured: bankfull width, m, at a mean flow of 1 m3/s. 983 of the least modified River Habitat Survey build sites, England (Environment Agency, OGL v3; experiments/river_width_floods.yaml). On land left out 62 % are within 1.5 |
| bankfull_exp | 0.366 | measured | own | measured: as bankfull_at_mean |
| flood_days_intercept | 2.092 | measured | own | measured: log flood days a year over the 1.5-year natural bank, fitted by L1 to 139 English build gauges (Environment Agency Hydrology API, OGL v3; experiments/river_width_floods.yaml) |
| flood_days_bare_chalk | 2.815 | measured | own | measured: as flood_days_intercept; slope on basin bare chalk share |
| flood_days_runoff_exp | -0.263 | measured | own | measured: as flood_days_intercept; slope on log basin mean runoff, mm a year |
| flood_days_floodplain | 2.901 | measured | own | measured: as flood_days_intercept; slope on basin floodplain share, capped at flood_days_floodplain_cap |
| flood_days_floodplain_cap | 0.25 | prior | none | prior: cap on basin floodplain share in flood_days so flat fenland basins do not extrapolate beyond gauged rivers (experiments/river_width_floods.yaml) |
| flood_days_floodplain_default | 0.076 | measured | own | measured: median basin floodplain share of the 139 English build gauges, used when no floodplain share is supplied (experiments/river_width_floods.yaml) |
| flood_days_runoff_floor | 50.0 | prior | none | prior: minimum mean runoff, mm a year, used in flood_days (experiments/river_width_floods.yaml) |
| flood_longest_share | 0.51 | measured | own | measured: longest unbroken flood as a share of yearly flood days, 139 English build gauges (experiments/floods.yaml) |
| flood_wet_year_mult | 2.5 | measured | own | measured: flood days in the wettest year of ten as a multiple of the mean, 139 English build gauges (experiments/floods.yaml) |
| flood_winter_share | 0.89 | measured | own | measured: share of flood days in October to March, 139 English build gauges (experiments/floods.yaml) |
| run_at_mean | 0.273 | measured | source | measured: same sites, May to September. On land left out 41 % are within 1.5; two surveys of one site agree so on 63 % |
| depth_exp | 0.209 | measured | source | measured: as run_at_mean |
| depth_slope_exp | -0.12 | measured | source | measured: as run_at_mean |
| riffle_share | 0.5 | measured | source | measured: as run_at_mean; depth on a riffle over that of a run in a river of the same size and slope |
| slope_widths | 50.0 | prior | none | prior (landsim priors/rivers.yaml, 20 to 100): slope is taken over this many bankfull widths, several riffles and pools |
| slope_min_m | 1000.0 | prior | none | prior (landsim): and over no less than this, above the noise of OS Terrain 50 |
| slope_max_m | 10000.0 | prior | none | prior (landsim): and no more |
| slope_floor | 1e-05 | prior | none | prior (landsim): flat and tidal reaches |
| carve_max_m | 10.0 | prior | none | prior: deepest cut of a bed below the terrain of its own 50 m pixel. A deeper cut on the recorded network came from a pit on a feeder or a mapped line climbing a hill, not from a channel (experiments/carve_pits.yaml) |
| wait_days | 97.0 | measured | source | measured: with WAITS, fitted to winter over summer flow of 195 near-natural gauges, water waiting once (experiments/autumn_rise.py). On basins left out, the middle river is 1.26 times out, 69 % are within 1.5, and each month is 0.22 of the mean flow out |
| spacing_m | 2000.0 | prior | none | prior: one start place per square this wide |
| gate_m | 500.0 | prior | none | prior: gates closer than this are one, and shutting a gate shuts this far around it, half each way |
| stretch | 0.8 | prior | none | prior: a gate's stretch is the ground that this share of its ways pass one after the other |
| pass_m | 20.0 | prior | none | prior: a stretch whose highest ground stands this far over both its ends is a pass |
| same_ways | 0.5 | prior | none | prior: two gates are one if this share of the ways through either pass both |
| floodplain coefficient | 1.0 | prior | none | flood depth in m = 1.0 * area^0.3 in km2, as pyflwdir has it; Nardi et al. 2019 give no coefficient |

Lookup tables and single numbers in the modules:

| Name | Value | Mark | Read | What it is | Source |
|---|---|---|---|---|---|
| engine.water.SNOW_OFF | in the code | measured | own | daily temperature deviation bins (degC) around monthly mean at 19 MIDAS build stations | experiments/snow_days.yaml |
| engine.water.SNOW_SHARE | in the code | measured | own | ratio of daily rain to monthly mean day by temperature bin at 19 MIDAS build stations | experiments/snow_days.yaml |
| engine.water.SNOW_WET_CHANCE | in the code | measured | own | wet-day (>= 0.2 mm) probability at coldest and mildest temperature bins, MIDAS build stations | experiments/snow_days.yaml |
| engine.water.SNOW_PERSIST | 0.77 | measured | own | AR(1) day-to-day persistence leaving 0.70 within-month lag-1 correlation at 19 MIDAS build stations | experiments/snow_days.yaml |
| engine.water.SNOW_WET_PERSIST | 0.5 | prior | own | chance of repeating yesterday wetness rank within a month for snow="drifts_wet" | experiments/snow_drifts.yaml |
| engine.water.SNOW_LEAST_MM | 1.0 | prior | own | minimum exposed snow water equivalent (mm) counted as a snow-lying day (~1 cm at 120 kg/m3) | experiments/snow_days.yaml |
| engine.water.SNOW_SHELTER | 0.25 | prior | own | fraction of ground in sheltered hollows collecting wind-blown snow | experiments/snow_drifts.yaml |
| engine.water.SNOW_TRANSFER | 0.6 | prior | own | fraction of fresh snowfall moved from open exposed ground to hollows at full exposure | experiments/snow_drifts.yaml |
| engine.water.SNOW_RELIEF_MM | 240.0 | prior | own | maximum drift water-equivalent excess over exposed ground (mm, ~2 m at 120 kg/m3) | experiments/snow_drifts.yaml |
| engine.water.SNOW_EXPOSURE_M | in the code | prior | own | elevation ramp (m) from zero to full wind exposure matching check 5.7 height bands | experiments/snow_drifts.yaml |
| engine.params.SQUARE_M | 1000 | prior | none | m, side of the square of land that shares one stream |  |
| sources.climate.LENDERS | 30 | prior | none | squares of land that lend a drowned one its air. Chosen, not tuned (experiments/drowned_air.yaml) | own |
| sources.climate.LENDER_M | 200.0 | prior | none | m; only land lower than this lends its air | own |
| sources.climate.AROUND_KM | 100.0 | prior | none | km past the nearest land over which the air's change with height is fitted | own |
| sources.climate.BLOCK_KM | 10 | prior | none | km; places of one block share that fit | own |
| sources.climate.FITTED | 3000 | prior | none | squares or so that a fit takes, for speed | own |
| history.climate.KYR | in the code | published | source | thousands of years before 1950 of the snapshots | Beyer et al. 2020 |
| history.climate.FINE_KYR | in the code | published | source | thousands of years before 1950 of the finer model's runs | Beyer et al. 2020, Methods |
| history.climate.MODELS | in the code | prior | none | names of the climates through time | own |
| history.climate.EVAPORATION | in the code | prior | none | names of the two potential evaporations a map run may ask for | own |
| history.climate.LAST_BP | 12000 | published | standard | years before 1950 of the oldest date | start of the Holocene, rounded up |
| history.climate.TRACE | chelsa_trace21k | published | data | folder of the second model; changes no result | Karger et al. 2023 |
| history.climate.SHORE_M | 10000 | prior | none | m from today's land within which a pixel of the second model counts as land |  |
| history.climate.SMOOTH_M | 60000 | prior | none | m, how far the model's change is smoothed |  |
| history.climate.REACH_M | 200000 | prior | none | m, how far a point looks for the model |  |
| history.climate.COARSE_M | 20000 | prior | none | m between the points where the change is worked out |  |
| history.climate.MODEL | in the code | published | data | variables read from the snapshots | Beyer et al. 2020 |
| history.climate.SNAPSHOTS | in the code | prior | none | where the part of the snapshots around Britain is kept; changes no result |  |
| history.climate.MONTH_DAY | in the code | published | standard | day of the year | middle day of each month |
| history.guard.MAY | in the code | prior | none | layers a run through history may read | own |
| history.guard.LAID | in the code | prior | none | drift laid since the ice, taken off the map | own |
| history.peat.START | 11700 | published | none | years before 1950, about: 11,700 before AD 2000 (Walker et al. 2009) is 11,650 | start of the Holocene |
| history.peat.DENSITY | 128.0 | published | source | kg/m3 of peat, give or take 63 | 35 samples of the Dee, Swinnen et al. 2019 |
| history.peat.FRESH | 50.0 | published | source | kg/m3 of fresh litter, the least of theirs | Frolking et al. 2010 |
| history.peat.OXIC | 0.0215 | published | source | rot a year in air at 10 degC. The paper fits it together with 0.24 % a year in water, for which wold has ROT, 24 times slower: the pair is wold's own | Swinnen et al. 2019 |
| history.peat.DROWNED | 0.3 | published | source | rot of litter at the water, over its best rate | Frolking et al. 2010, table 2 |
| history.peat.FADE_M | 0.3 | published | source | m under the water in which that rot falls by e | Frolking et al. 2010, table 2 |
| history.peat.SEDGE_ROOTS | 0.8 | published | source | share of sedge growth under ground | Frolking et al. 2010, table 1 |
| history.peat.BOG_ROOTS | in the code | published | source | share of bog growth that is the roots of sedges, and of shrubs and forbs; its six plants weighted by growth | Frolking et al. 2010, table 1 |
| history.peat.ROOTS_E | 0.18640048036788354 | published | source | m in which sedge roots thin by e; 80 % in the top 0.3 m | Frolking et al. 2010, section 2.1 |
| history.peat.ROOTS_M | 0.2 | published | source | least depth other roots are spread over, m | Frolking et al. 2010, section 2.1 |
| history.peat.ROT | 0.0001 | published | source | rot a year in water, about; that it is at 10 degC is assumed | Clymo 1984, p. 606 |
| history.peat.LITTER_K | 0.22 | adapted | source | first rot of bog plants' litter, a year | mean of Frolking et al. 2010, table 1, by growth: 0.55 of moss at 0.09, 0.45 of other plants at 0.37 |
| history.peat.SEDGE_K | 0.57 | published | source | first rot of the litter of fen sedges, a year | Frolking et al. 2010, table 1 |
| history.peat.PLANTS | in the code | adapted | source | moss, and a bog's other plants: share of growth, first rot of their litter a year, times as fast for 10 degC; 2.1 is the middle of 1.84 to 2.35 | means of Frolking et al. 2010, table 1; Mao et al. 2018, p. 3 |
| history.peat.MER_BLEUE | in the code | adapted | source | degC by month at Mer Bleue, where those rots were set: a sine with its yearly mean and its swing, so January and July are each some 1 degC over the published | Moore et al. 2007, p. 3 |
| history.peat.SOIL_M | 0.5 | published | source | m of soil at the start, assumed by the paper's authors | Swinnen et al. 2019 |
| history.peat.LITTER_M | 0.3 | published | source | m, the depth litter gathers in | Swinnen et al. 2019 |
| history.peat.BOG_M | 0.1 | published | source | m of peat that makes a bog | Swinnen et al. 2019 |
| history.peat.DEEP_M | 2.0 | prior | none | m of water in which reeds and sedges still lay peat | landsim priors/water.yaml, 1 to 2.5 |
| settings.NAMED | in the code | measured | own | quick, standard and full: how finely a national run is worked (checks/SCORECARDS.md, 0.7) |  |
| settings.PROFILES | in the code | prior | none | release and integration: named bundles of ground rules a run is made with (docs/protocol.md, 2). Release is the default everywhere; integration, evaporation by the sun with no layer in hill soil, is for building on |  |
| finer.LAPSE | in the code | measured | own | K a metre higher, by month, within blocks of 10 km of the 1 km climate (experiments/cell_height.yaml) |  |
| finer.FORESHORE | 0.01 | prior | none | m a metre, the least fall of the sea floor off a shore: the 1 km sea floor map is too coarse near land | own |
| finer.MATURE | 1000.0 | prior | none | years after which soil on ground from the sea counts as old | own |
| history.coast.RES | 1000 | prior | none | m, a cell of the national map | own |
| history.coast.ABROAD_KM2 | 100 | prior | none | km2, the least dry land outside the store that counts as another country and not a bank | own |
| history.grown.ON_SILT | fen_on_silt | prior | none | name of the fens' peat in a file grown on the ground before peat and silt | own |
| history.grown.GONE_M | 0.01 | prior | none | m of peat under which a part of a square that was bog is one no more | own |
| history.grown.CENTURY | 100 | prior | none | years between moves of peat and sea under the trees | own |
| exchange.PEAT_BASE | 0.1 | prior | none | base status under mapped or grown bog: that of peat in SUPERFICIAL_BASE, with none of the rock below | landsim |
| exchange.NITROGEN_LEVELS | in the code | prior | none | names of the three figures in engine.params.NITROGEN | own |
| exchange.AMPLE | 1000000.0 | prior | none | stands for nitrogen not told, kg N/ha a year | own |
| exchange.CELL_M | 1000 | prior | none | m, a cell of the national map | own |
| exchange.LEVEL_YEARS | 10 | prior | none | years over which trees meet the mean water level | own |
| exchange.RECORD | in the code | prior | none | first and last recorded year dealt from | Met Office HadUK-Grid |
| exchange.OUTLIER_M | 150000.0 | prior | none | m, how far the outermost islands may take their good and bad years from | own |
| history.drowned.LOW_M | 100.0 | prior | none | m, the lowland that lends its slopes | own |
| history.drowned.NEAREST | 30 | prior | none | squares nearest in slope that a drowned one draws its lender from | own |
| history.drowned.SAID | in the code | prior | none | words by which a map sheet's description of a unit is read | own |
| history.drowned.SAID_ONE | in the code | prior | none | words read if there is none of the first kind | own |
| history.drowned.MATERIALS | in the code | prior | none | class of each material of the offshore factor map | own |
| history.drowned.SINCE | in the code | prior | none | ground laid since the ice | own |
| engine.core.PIECES | 8 | prior | none | pieces of work a thread; changes no result | own |
| engine.core.ALONE | 64 | prior | none | places that one thread works by itself; changes no result | own |
| engine.core.EMPTY_MM | 1e-06 | prior | none | mm over a floor that count as none | own |
| rivernet.PASSES | 2.0 | prior | none | a square whose largest stream drains so many times the land the net gives it is one the net misses | own |
| exchange.ROOTED_M | 1.5 | prior | none | m of soil that holds water for trees | weald |
| history.sea.KYR | in the code | published | data | thousands of years before 1950 of the sea levels | Scourse et al. 2024 |
| history.sea.SPRING | 1.34 | prior | none | half a spring tide over the height of the moon's tide | landsim, source not known |
| history.sea.SILT_M | 0.005 | prior | none | silt laid a year at a river's mouth, m | landsim priors/water.yaml, 2 to 10 mm |
| history.sea.SILT_E_M | 25000.0 | prior | none | how far up the river silt falls by e, m | landsim priors/water.yaml, the reach of its tide, 10 to 60 km |
| history.sea.LAID_M | in the code | measured | source | by drift, metres laid since the ice on ground under so many metres; middle squares of the Fens, a guess elsewhere | Payne et al. 2025, figure 4 |
| history.sea.POND | 0.5 | prior | none | where a fresh river stands at the coast, from mean sea level (0) to high water of springs (1) | landsim priors/water.yaml, 0 to 1 |
| history.peat.WASHED | 3.0 | measured | source | solid peat lost under whole vegetation, t/km2 a year: a round number for six catchments whose middle is 3.35; worn or ploughed bogs in the same tables lose 10 to 110 | Li et al. 2018, table 1; Pawson et al. 2008, table 2 |
| history.peat.REACH_M | 1.0 | prior | none | m of peat over which a fen lives on rain |  |
| history.peat.SHUT | 1e-12 | prior | none | mm a day, next to nothing: what a layer lets down once peat has shut it, for `closes` |  |
| history.peat.BLANKET_WARMEST | 14.5 | published | secondhand | degC, the warmest month over which no blanket bog lies; from a world map with Britain in it, so no map of Britain can confirm it | Gallego-Sala and Prentice 2013, p. 152 |
| history.peat.HILL_K | 6.0 | adapted | source | m a day, sideways conductivity of an old hillside mineral soil over a tight or perched floor | Seibert et al. 2003, Svartberget (8.6 m a day at 0.1 m, tenfold slower each 0.45 m, integrated over 0.35 m; experiments/hill_speed.yaml) |
| history.peat.CLOG_YR | 5000.0 | adapted | data | years in which young mineral soil sideways conductivity falls by e toward HILL_K | Maier and van Meerveld 2021 (10.5880/fidgeo.2021.011; 3,900 yr on granite and 6,700 on limestone moraines; experiments/peat_early.yaml) |
| history.peat.CLOG_RATIO | 11.66 | measured | data | ratio of fresh-moraine to mature subsurface conductivity for asymptotic clogging | Maier and van Meerveld 2021 (10.5880/fidgeo.2021.011, tables 5-6; pooled 5-40 cm subsurface fit with per-stratum intercepts, n=144; experiments/bog_starts.yaml) |
| history.peat.CLOG_ASYMP_YR | 2848.0 | measured | data | relaxation timescale (years) of asymptotic mineral-soil clogging toward HILL_K | Maier and van Meerveld 2021 (10.5880/fidgeo.2021.011, tables 5-6; same pooled 5-40 cm fit, dAIC=-12.3 over pure exponential; experiments/bog_starts.yaml) |
| history.peat.CORE_SCALE | 6.1 | published | source | ratio of hillslope sideways conductivity to small cores, kept on clayey drift that does not clog | Di Prima et al. 2017 (EGU2017-4710; middle of 5.8 and 6.4; experiments/peat_early.yaml) |
| history.peat.CREEP | in the code | published | source | regression coefficients for ln(cm a year) of lateral bog spread: intercept, slope (deg), fines (%), latitude (deg N) | Juselius-Rajamaki et al. 2023, table 3 (CC BY) |
| history.peat.CREEP_FLOOR_M | 50.0 | prior | none | m, minimum lateral step between adjacent terrain fifths (one 50 m pixel) | OS Terrain 50 |
| history.peat.SPREAD | 0.3 | prior | none | swing of a month's rain, of its log |  |
| history.peat.EVERY | 100 | measured | own | years between moves of the ground (experiments/peat_nation.yaml) |  |
| history.peat.YEARS | 20 | measured | own | years of water worked for each move (experiments/peat_nation.yaml) |  |
| rivers.RES | 50.0 | prior | none | m, pixel of the river routing | OS Terrain 50 |
| rivers.WAITS | in the code | measured | own | share of runoff that waits in the rock, with wait_days (experiments/autumn_rise.py) |  |
| rivers.RECORDED | in the code | measured | own | the same shares under thirty recorded years (experiments/river_recorded.yaml) |  |
| rivers.RECORDED_DAYS | 122.0 | measured | own | days of that wait (experiments/river_recorded.yaml) |  |
| rivers.TWICE | in the code | measured | own | the older rule, in which water waited twice |  |
| rivers.TWICE_DAYS | 47.0 | measured | own | days of that wait |  |
| sources.records.GRID_REACH_M | 15000 | prior | none | m, how far a point may take its rain from the 5 km grid |  |
| sources.records.ISLAND_REACH_M | 75000 | prior | none | m, how far an island may take the good and bad years of the coast |  |
| sources.records.REACH | 3 | prior | none | nodes to look outward for land when the nearest is sea |  |
| habitat.CLASSES | in the code | prior | none | wetness, flood days, soil depth and scour by class | bank scour: Janes et al. 2017; bank flood days: Nixon 1959, p. 162 |
| engine.core.DRY_GROUND | in the code | adapted | own | names of the wet-ground rules, all off, to go back to the ground of before 2026-12-23 |  |
| engine.core.FEN_GROUND | in the code | prior | none | habitats that count as fen where the map has fen peat |  |
| engine.core.DOWNHILL | in the code | prior | none | habitats from the foot of a slope up, for water that runs on from one to the next |  |
| engine.core.FOOT | 2 | prior | none | place in DOWNHILL of the highest ground over which the water table comes out: the lower slope |  |
| engine.core.FLOODED | in the code | prior | none | habitats a river in flood reaches |  |
| engine.params.DAYS | 30.5 | published | source | days a month in the engine | Huber 2019 ch. 2 |
| engine.params.THIN | in the code | prior | secondhand | m of soil on level ground by class: the middles of what can be dug at 0.5 and 1 m. Option `thin`, off (experiments/thin_soils.yaml) | BGS Soil Parent Material Model, its five classes of soil depth, the words of OR/14/025 by a search page |
| engine.params.THIN_ROCKS | in the code | measured | data | the rocks on which the building borings bear thin soil out (experiments/thin_borings.py) | own |
| engine.params.DEEP_ENDS | in the code | adapted | secondhand | clay and sand at a low and a high end, under crowns and under grass. Guesses: the high end of clay under wood, 360 mm; what sand gives in full; grass on clay at the low end, by Surrey share (experiments/deep_store.yaml) | Breda 1993, 1995 (100 mm in full, 180 in all, oaks under a roof in Lorraine); Roberts and Rosier 2005 III (302 mm gone under oak and 235 under grass, Surrey 1995); Ladekarl 1998 (180, sand, Jutland); Finch 2000 and Blyth 2002 (266 under wood, 124 under grass, sand, Berkshire) |
| engine.params.DEEP_CLAY | in the code | prior | none | which rock and drift are lent the numbers of clay; old hard shales are left out, for which nothing is known |  |
| engine.params.DEEP_SAND | in the code | prior | none | which are lent the numbers of sand |  |
| engine.params.DEEP | in the code | adapted | secondhand | mm that soil and rock hold for roots and the part given in full. The 370 mm held is worked out from the summer of 1976 at one farm in Hampshire (experiments/deep_store.py). Upper Chalk, lent to all chalk | Wellings 1984 (187 mm, the middle of 175 to 200, given in full); Wellings and Bell 1980 (305 mm gone in 1976) |
| engine.params.TEXTURES | in the code | adapted | secondhand | bubbling pressure, pore index, conductivity, specific yield | Rawls et al. 1992, secondhand; Rawls et al. 1983 table 2, whose conductivity is half the full one and is doubled here; Johnson 1967 table 29 |
| habitat.GAUGED_FLOOD_DAYS | 2.2 | measured | own | floodplain flood days a year, the middle of 139 English gauges (experiments/floods.yaml) |  |
| engine.params.PEAT_DEPTH | in the code | measured | own | depth of peat by kind of ground, m (experiments/peat_depth.yaml) |  |
| engine.params.PEAT_LOW | 10.0 | measured | own | height, m, under which peat is taken for deep lowland peat |  |
| engine.params.HILL_PEAT_MM | in the code | measured | own | rain over evaporation, mm a year, where hill peat begins and covers all |  |
| engine.params.HILL_PEAT_SLOPE | in the code | measured | own | mean slope, degrees, where hill peat starts to fail and ends |  |
| engine.params.COARSE_RAIN_MM | 800.0 | measured | own | yearly rain above which topsoil takes the coarsest texture named, mm |  |
| engine.weather.RAIN_SWING | in the code | measured | own | stretch of rain departures by half-year, an option (experiments/rain_stretch.py) |  |
| engine.weather.RUN_OF_YEARS | 5 | measured | own | recorded years dealt together; 1 was the default before 2026-12-23. Passes check 5.2 |  |
| engine.weather.TAIL_SHAPES | in the code | prior | none | low, working and high shape of the tail, for rain and for warmth |  |
| engine.weather.TAIL_SHARE | 0.05 | prior | none | share of years that may come back stronger |  |
| engine.params.COVER_TEXTURE | in the code | prior | none | texture of each cover |  |
| engine.params.ROCK_TEXTURE | in the code | prior | none | texture of each rock |  |
| engine.params.RIVER_LAID | silt_loam | prior | none | texture of banks and floodplains |  |
| engine.params.FIXED_INDEX | in the code | prior | none | drought index where soil water is off |  |
| engine.params.NITROGEN | in the code | prior | none | nitrogen plants can take up by ground, kg N/ha a year. Sand: four Dutch acid forest soils (26 to 71, abstract at second hand) and beech and spruce in the Ardennes (about 100 and 50); hard rock: the Ardennes, Morvan and Vosges (57 to 209, abstract), Aber (68 to 90, excerpt). Fen: one undrained alder wood in south Germany (84). Chalk, limestone, clay, till, river and bog: guesses, no year measured in the field was found |  |
| engine.params.ROCK_WATER | in the code | measured | data | memory and yield of each rock's ground water, fitted to 334 build wells; chalk's yield is two to three times that of Allen et al. 1997 | Environment Agency Hydrology API |
| engine.params.ROCK_WATER_SLOPED | in the code | measured | data | memory (as ROCK_WATER) and yield of each rock's ground water for table_shape='sloped'; yields fitted to the swing of build wells whose summer level lies under the ground (experiments/sloped_table.py fit), clay rocks held at Johnson 1967's 0.020; chalk and limestone lie inside Allen et al. 1997, sandstone at 0.052 falls below their 0.10 to 0.15 | Environment Agency Hydrology API |
| engine.params.NITROGEN_ROCK | in the code | prior | none | which ground a rock counts as for nitrogen |  |
| engine.params.NITROGEN_COVER | in the code | prior | none | which ground a surface layer counts as for nitrogen |  |
| engine.params.CANOPY | in the code | prior | none | cover and demand of fixed canopies |  |
| engine.params.ORGANIC | in the code | published | source | organic acid groups and strength | UBA 03/2021 section 3.2.3; Mapping Manual p. V-28, eq. 5.47 |
| engine.params.EXCHANGE | in the code | published | source | Gapon and aluminium constants by soil group | Posch et al. 2003 tables 4, 16, 17 |
| engine.params.EXCHANGE_SD | in the code | published | source | their scatter | Posch et al. 2003 tables 16, 17 |
| engine.params.SOIL_GROUP | in the code | prior | none | soil group of each texture |  |
| engine.params.TEXTURE_CLASS | in the code | published | source | texture class and clay | Posch et al. 2003 table 5 |
| engine.params.WEATHERING | in the code | adapted | source | weathering class by parent material | Mapping Manual tables 5.13, 5.14; which British rock falls in which class is our reading |
| engine.core.STEPS | in the code | prior | none | steps a month of each soil level: a choice between nearness and time. On 153 squares 4 steps put the water 0.02 m from that of 20 at the middle place, one step 0.12 m (experiments/month_steps.yaml) |  |
| engine.storage.TOPSOIL_M | 0.3 | prior | none | topsoil depth |  |
| engine.storage.TABLE | in the code | published | source | available water by texture and structure | JP069 table 14; for the two sands of poor structure, left blank there, the figure for moderate structure is repeated |
| engine.storage.COARSE | in the code | published | source | soils whose subsoil counts a fifth less | JP069 p. 52 |
| engine.storage.HARD_STONE | 1.0 | published | source | water in hard stone | JP069 table 15 |
| engine.storage.CHALK | 10.0 | published | source | water in chalk stone | JP069 table 15 |
| engine.weather.LEVELS | in the code | prior | none | what each weather level lets vary |  |
| engine.storm.WIND_MAP | in the code | published | none | 50-year 10-minute mean wind at sea level, m/s | SCI P394 figure 5.1, p. 19, read by eye to about 0.4 m/s |
| engine.storm.STORM_WINDS | in the code | prior | none | where storm winds come from, degrees: south through west to north-west |  |
| engine.storm.HILL_REACH_M | 25000 | prior | none | land needed round a place to work out how far it stands into the wind, m |  |
| engine.storm.GRID_M | 100000 | published | standard | spacing of the wind map, m | standard |
| engine.chemistry.STAGNANT | 0.01 | prior | none | drainage below which nothing leaves a layer, m a year |  |
| sources.ground.SPMM_NAMES | in the code | prior | none | the texture class each name on the map stands for |  |
| sources.ground.DUG | in the code | prior | none | names suggesting dug channels (River Leam excepted) |  |
| sources.ground.DUG_POOL | in the code | prior | none | names of dug pools |  |
| sources.ground.NATURAL_POOL | in the code | prior | none | names of natural pools |  |
| sources.ground.STRAIGHT | 1.02 | prior | none | length over distance below which an unnamed channel is dug |  |
| sources.ground.LINK_SHARE | 0.2 | prior | none | share of a water area's length on a natural river |  |
| sources.ground.RISE_M_KM | 0.002 | prior | none | rise of a mapped river from the sea, m a km, for the order of routing only |  |
| sources.ground.LIFT_M | 30.0 | prior | none | m that other land is raised over mapped rivers, for routing only |  |
| sources.ground.AGAINST_M | 2.0 | prior | none | m that running against an arrow of the map costs, a thousand kilometres of river |  |
| sources.ground.CANAL_WEIGHT | 10.0 | prior | none | times its length that a canal counts |  |
| sources.ground.GAP_M | 500.0 | prior | none | gap, m, that a river ending inland crosses to one that reaches the sea |  |
| sources.ground.SEA_WIDE_M | 500.0 | prior | none | width, m, over which low ground is sea and not tidal river |  |
| sources.ground.SEA_KM2 | 25.0 | prior | none | size, km2, over which such ground is sea |  |
| sources.ground.SEA_REACH_M | 3000.0 | prior | none | m from the sea within which a river that ends has reached it |  |
| sources.ground.FIRTH_REACH_M | 15000.0 | prior | none | the same for a tidal river whose way over low water 50 m pixels do not show |  |
| sources.ground.CUT_SHARE | 0.1 | prior | none | share of its channels upstream a river may lose at the edge of a cut before a warning; changes no field |  |
| sources.ground.NAME_REACH_M | 100.0 | prior | none | how near a name must be, m |  |
| sources.ground.DITCH_REACH_M | 20.0 | prior | none | reach of a mapped ditch, m |  |
| sources.ground.LINK_REACH_M | 75.0 | prior | none | reach of a dug river link, m |  |
| sources.ground.POOL_WIDTH_M | 15.0 | prior | none | width that tells a pool from a channel, m |  |
| sources.ground.CHANNEL_ASPECT | 20.0 | prior | none | length over width of a channel |  |
| sources.ground.TARN_RELIEF_M | 100.0 | prior | none | relief around a tarn, m |  |
| sources.ground.BEDROCK_RULES | in the code | prior | none | keywords of bedrock | landsim |
| sources.ground.SUPERFICIAL_RULES | in the code | prior | none | keywords of cover | landsim |
| sources.ground.BEDROCK_BASE | in the code | prior | none | base status of each rock | landsim |
| sources.ground.SUPERFICIAL_BASE | in the code | prior | none | base status of each cover | landsim |
| engine.squares.PEATS | in the code | prior | none | peats that are kept apart in a square |  |
| engine.squares.FLOOR | in the code | prior | none | depths that are 0 where there is none |  |
| engine.squares.HANGS | in the code | prior | none | what has a meaning only over such a depth |  |
| engine.gley.CUT | 1.162 | adapted | source | sum of two ranks from which 0.383 of the mineral ground of England and Wales is wet, the published share of gleys | Gregory et al. 2011, Defra SP1106 sub-project 3, table 2 |
| engine.gley.GENTLEST | 0.1 | prior | none | degrees, the least slope that sheds |  |
| engine.gley.KNOTS | 2000 | prior | none | steps in which a rank is kept |  |
| engine.held.WINTER | in the code | prior | none | December to March, the months of the soil surveyors' wetness |  |
| engine.held.QUARTER | 0.6744897501960817 | prior | none | a quarter of a normal spread from its middle |  |
| engine.held.LETS_DOWN | in the code | adapted | source | m a day down, quarter, half and three quarters. Quarters of clayey till and Mercia Mudstone guessed from the range; other mudstone, siltstone and coal rock as Mercia Mudstone, a guess; brickearth, head and alluvium guesses | MacDonald et al. 2012 (till, 13 tests); Klinck et al., W28 (clayey till, Essex, 16 tests); South East Strategic Reservoir appendix 5.2, 2025 (Kimmeridge Clay, 45 boreholes); Hobbs 2002, RR/01/02 (Mercia Mudstone) |
| engine.held.SUBSOIL | in the code | adapted | source | m a day, middle of tests 0.3 to 1 m down. Mudstone, coal rock and clays as the Devon clay, a guess | Lilly 1994, table 4 (fine subsoil on till, lowland Scotland, 94 tests); Armstrong and Garwood 1991, appendix (clay over shale, Devon) |
| engine.held.SPREAD | 1.2017335407903693 | adapted | source | deviation of the logarithm, from the lowest and highest of 94 tests; the same for every subsoil, a guess | Lilly 1994, table 4 |
| engine.held.SHUT | in the code | prior | none | lake clay, marsh clay and peat let down less than any winter's rain |  |
| engine.held.PERCH_DEPTH_M | 0.35 | measured | source | m, depth of the pan or tight layer: middles 0.35 for pans and 0.30 for tight layers, quarters 0.30 to 0.40 and 0.24 to 0.38 | pits and borings over 200 m (experiments/hill_held.yaml) |
| engine.held.PERCH_LEAKS | in the code | adapted | source | mm a day let down by each part of the ground: the two ends, 0.2 over till and 1 in podzol, with 5 for ground past holding | Cuthbert 2010 (tight till, 0.08 to 0.28 mm a day); Dusek & Vogel 2019 (podzol on granite, 0.44 to 0.95), by experiments/hill_speed.yaml |
| engine.held.PERCH_MIDDLE | in the code | measured | source | mm a day, low, middle and high: the leak at which half of flat hill soil is held wet, 0.75 on building squares and 0.82 on squares held back, as spare rain; 1.36 times that in the engine as printed, reading low towards 1.5, so the leak is nearer 1.2 mm a day, and too wet by 0.09 to 0.18 in England and Wales, so a band | the soil map of Scotland at 1:250,000, by experiments/hill_ground.yaml |
| engine.held.PERCH_SPREAD | 1.1 | measured | source | deviation of the log leak from soil to soil: half of one kind of ground within 2.2 times its middle either way, two in three within a third to three times | the soil map of Scotland at 1:250,000, by experiments/hill_ground.yaml |
| engine.held.PERCH_SLOPE | 4.0 | measured | source | a slope lets go exp(this x tangent) as much, down or sideways, the map cannot tell which: twice at 10 degrees, the fitted range 3 to 5 | the soil map of Scotland at 1:250,000, by experiments/hill_ground.yaml |
| sources.ground.LAID_ROCK | in the code | prior | none | classes that a unit named by age may come from |  |
| sources.ground.UNIT_RULES | in the code | prior | none | units of rock by the name and period BGS gives. Lower Devonian slate of the South West falls in with the Old Red Sandstone of Wales |  |
| sources.ground.ROCK_FLOW | in the code | adapted | source | m2 a day by unit. Assumed as before for chalk, limestone, other sandstone, mudstone, siltstone, coal, conglomerate and unknown. Clays by the tests of ROCK_RANGE, for the pumped 17.5 of Mercia Mudstone comes from its sandstone bands | Allen et al. 1997 (Permo-Triassic, 763 sites); Jones et al. 2000 (Millstone Grit, Old Red of Wales, older hard rock, igneous); Graham et al. 2009 (Old Red of Scotland); BGS OR/15/028 (Lewisian 3 tests, Moine 1, Dalradian 1, Torridonian 3) |
| sources.ground.DRIFT_FLOW | in the code | adapted | source | m a day, low, middle, high: till 13 sites, glacial gravel 8, raised beach 8. Clayey till: fresh, Shropshire, 17 tests (W29); not told apart, Essex, 16 (W28); weathered, East Anglia, 6 (W28). Lake clay sideways, 6 (W29). River terrace as glacial gravel, clay-with-flints as till; sea clay, alluvium, peat, landslip and brickearth assumed | MacDonald et al. 2012, table 1, quartiles; blown sand its three sites |
| sources.ground.DRIFT_DOWN | in the code | adapted | none | m a day down through banded lake clay, cores, Shropshire: the range given, and its geometric middle. Marsh clay before drainage: Cook and Moorby 1993 p. 67 (from Zuidema 1975) and North Kent, secondhand, and their geometric middle | Wealthall et al., Environment Agency W29, section 2.3.1 |
| sources.ground.WET_DRIFT_M | 10.0 | prior | none | m of drift that carry water, where THIN_DRIFT_M has none | experiments/tight_ground.yaml |
| sources.ground.THIN_DRIFT_M | in the code | prior | none | m of thin drift that carry water; peat is a guess | BGS London memoir, B06069 (head under 2 m, brickearth under 3 m) |
| sources.ground.ROCK_RANGE | in the code | adapted | source | m2 a day, low and high, of clays: conductivity over 8 m of weathered clay, 12 m of Mercia Mudstone | Dixon et al. 2018 and Chandler et al. 1990 (London Clay); South East Strategic Reservoir report 2025, appendix 5.2 (Kimmeridge Clay 45 boreholes, Gault 10); Hobbs et al. 2002, RR/01/02 (Mercia Mudstone) |
| sources.ground.TIGHT_COVER | in the code | prior | none | covers that drain slowly |  |
| engine.core.SHED_MM | 5.0 | prior | none | longest single move of water out of loose peat, mm; a numerical step | experiments/peat_speed.yaml |
| engine.stream.DEEP_M | 5.0 | prior | none | m of ground that water spreads through from a stream |  |
| engine.stream.SEASON_D | 183.0 | prior | none | days it spreads for |  |
| engine.stream.FAR_M | 5000 | prior | none | m, streams further off are not looked for |  |
| engine.stream.BARE_CHALK_BANKFULL | in the code | measured | own | bankfull over mean flow at <5% bare chalk (7.69, n=111) and >=40% bare chalk (1.95, n=3), build gauges | experiments/bare_chalk_floor.yaml |
| sources.ground.DAMMED | in the code | prior | none | names of how a lake was given back |  |
| sources.ground.SAME_LAKE | 0.9 | prior | none | share of today's reservoir over which a lake keeps today's outline |  |
| sources.ground.LAKE_BOX_M | 22000.0 | prior | none | m round a lake in which its reservoir is looked for whole; changes no result |  |
| sources.ground.LAKE_NEAR_M | 2500.0 | prior | none | m from its point within which a lake is looked for |  |
| cut.MARGIN_M | 1000 | prior | none | m of fine ground read about a box | own |
| cut.STREAMS_MARGIN_M | 5000 | measured | own | m of fine ground about a box that names streams: experiments/cell_streams.yaml, does it hang on where the box lies | own |
| cut.LIFT_M | 200.0 | prior | none | m, side of the squares on which the lift of wind over hills is worked out |  |
| cut.BAND_REACH_M | 100000.0 | prior | none | m more on either side when a box is cut in bands; checked against the rivers, so changes no result |  |
| cut.REGIONS | in the code | prior | none | which sources a box in Britain, or elsewhere, is cut from if not told | own |
| split.MARGIN_PX | 40 | prior | none | pixels of margin round a square of terrain; changes no result |  |
| split.GROUP_PX | 4096 | prior | none | pixels, basins that drain out within one such square go together; changes no result |  |
| grid.YEAR_S | 31556952.0 | published | standard | s in a year, for flow | the Gregorian year, 365.2425 days |
| grid.YEAR_DAYS | 365.25 | published | standard | days in a year, for rates by the day; 0.002 % from the other, and each stays where results rest on it | the Julian year |
| history.nation.BLOCK | 500 | prior | none | squares a process takes at once; changes no result |  |

The same tables, as CSV, are in `paper/tables/`.

## Appendix C. Every data source, with its licence and credit

| Name | What | Licence | Credit |
|---|---|---|---|
| os_terrain50 | OS Terrain 50 (ASCII grid, 10 km tiles) | Open Government Licence v3.0 | Contains OS data © Crown copyright and database right 2026 |
| os_terrain50_smooth | OS Terrain 50, smoothed by wold to pixels of 12.5 m | Open Government Licence v3.0 | Contains OS data © Crown copyright and database right 2026 |
| copernicus_glo30 | Copernicus DEM GLO-30 Public (1 arc-second DSM) | Licence for the use of the Copernicus WorldDEM-30 (free and open, ESA) | produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30. |
| bgs_spmm | BGS Soil Parent Material Model, 1 km | Open Government Licence v3 | Contains British Geological Survey materials (c) UKRI 2026 |
| bgs625k | BGS Geology 625k bedrock and superficial | Open Government Licence v3 | Contains British Geological Survey materials (c) UKRI 2026 |
| hadukgrid | HadUK-Grid v1.3.0.ceda 1 km monthly 30-year climatology 1981-2010 | Open Government Licence v3 | Met Office; Hollis, D. et al. (2019) HadUK-Grid - A new UK dataset of gridded climate observations. Geosci. Data J. 6, 151-159. Contains public sector information licensed under the Open Government Licence v3.0 |
| chelsa_v21 | CHELSA v2.1 monthly climatologies 1981-2010 (tas, tasmin, tasmax, pr, rsds) | CC0 1.0 | Karger, D.N. et al. (2017) Climatologies at high resolution for the earth's land surface areas. Sci. Data 4, 170122; Karger, D.N. et al. (2021) CHELSA V2.1, EnviDat doi:10.16904/envidat.228 |
| os_vmd | OS VectorMap District: surface water and tidal water areas | Open Government Licence v3.0 | Contains OS data © Crown copyright and database right 2026 |
| hydrolakes | HydroLAKES v1.0 lake polygons (10 ha and larger) | CC BY 4.0 | Messager, M.L. et al. (2016) Estimating the volume and age of water stored in global lakes using a geo-statistical approach. Nat. Commun. 7, 13603 |
| ea_lidar | Environment Agency LIDAR Composite DTM 2022, 1 m, averaged to 10 m | Open Government Licence v3.0 | © Environment Agency copyright and/or database right 2022. All rights reserved. |
| os_open_rivers | OS Open Rivers (watercourse links with form and name) | Open Government Licence v3.0 | Contains OS data © Crown copyright and database right 2026 |
| lochs_1910 | Bathymetrical Survey of the Scottish Fresh-Water Lochs, areas of lakes before their dams, read by hand | public domain | Murray, J. and Pullar, L. (1910) Bathymetrical Survey of the Scottish Fresh-Water Lochs, volume 2. Edinburgh, Challenger Office |
| os_open_names | OS Open Names (named places; here, names of water bodies) | Open Government Licence v3.0 | Contains OS data © Crown copyright and database right 2026. Contains Royal Mail data © Royal Mail copyright and database right 2026. Contains National Statistics data © Crown copyright and database right 2026 |
| hadukgrid_monthly | HadUK-Grid v1.3.2.ceda: monthly rain at 5 km, 1950 to 2025 | Open Government Licence v3 | Met Office: HadUK-Grid Gridded Climate Observations on a 5km grid over the UK, v1.3.2.ceda (1836-2025). NERC EDS Centre for Environmental Data Analysis. Contains public sector information licensed under the Open Government Licence v3.0 |
| terraclimate | TerraClimate v1.1: monthly climate, about 4 km, 1950 to last year | CC BY 4.0 | TerraClimate v1.1: Abatzoglou, Hegewisch, Yin and Kalashnikov 2026, Scientific Data; Abatzoglou et al. 2018, Scientific Data 5, 170191 |
| beyer2020 | Climate of the last 120,000 years by month, half a degree wide (Beyer, Krapp and Manica 2020), as released for pastclim | CC BY 4.0 | Beyer, R.M., Krapp, M. and Manica, A. (2020) High-resolution terrestrial climate, bioclimate and vegetation for the last 120,000 years. Sci. Data 7, 236; released by A. Manica as pastclim_Beyer2020 v1.1.0, doi:10.5281/zenodo.7062281 |
| cosmos_uk | COSMOS-UK: daily and sub-daily hydrometeorological and soil moisture data | Open Government Licence v3 | Contains data supplied by UK Centre for Ecology & Hydrology. Stanley et al. 2026, Daily and sub-daily hydrometeorological and soil moisture data (2013-2025) [COSMOS-UK], doi 10.5285/dde10e2b-ee1a-4b2b-a247-176db2f7bb31 |
| meteoswiss_normals | MeteoSwiss climate normals on a 1 km grid, temperature and precipitation, 1961-1990 and 1991-2020 | CC BY 4.0 | Source: MeteoSwiss |
| dhm25_200m | DHM25 / 200 m, height model of Switzerland | swisstopo terms of use for free geodata (OGD), 1.3.2021 | ©swisstopo |
| rhs | River Habitat Survey, survey details and summary results | Open Government Licence v3 | © Environment Agency copyright and/or database right. All rights reserved. |
| bgs_offshore_quaternary | BGS Offshore Quaternary 250K, uppermost units of the sea floor | Open Government Licence v3.0 | Contains British Geological Survey materials © UKRI 2026. BGS Offshore Quaternary 250K, doi:10.5285/e1f03873-9619-4c69-8190-371330274108, changed from the original |
| bgs_offshore_material | BGS offshore factor map, Quaternary deposits summary lithologies | Open Government Licence v3.0 | Contains British Geological Survey materials © UKRI 2026. Contains data supplied by permission of the Natural Environment Research Council 2026. doi:10.5285/a9832e62-4054-42ba-9251-bf48dd363ef6 |
| bgs_offshore_thickness | BGS offshore factor map, Quaternary thickness | Open Government Licence v3.0 | Contains British Geological Survey materials © UKRI 2026. Contains data supplied by permission of the Natural Environment Research Council 2026. doi:10.5285/0cc60652-c02c-4931-b5bf-def9299b68f2 |
| gebco2024 | GEBCO 2024 Grid, sea floor heights | public domain, with acknowledgement | GEBCO Compilation Group (2024) GEBCO 2024 Grid (doi:10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f) |
| paltide | PALTIDE, sea level and tides around Britain by thousand years since 21,000 years ago | CC BY 4.0 | Wilson, J. K. (2023) Raw Data for PALTIDE App (doi:10.5281/zenodo.10020211), Scourse et al. 2024: sea level of Bradley et al. 2011, tides of Ward et al. 2016. CC BY 4.0. Cut to the seas around Britain |
| landis_public | LandIS Portal, public data (soil map, pits and borings of England and Wales) | LandIS EULA of 1 March 2026, Open Licence (clauses 3.1 and 3.2) | Data originated from the Cranfield University, Land Information System LandIS® Portal, NSIsite, NSIfeatures, NSItopsoil1, AUGERsite, AUGERprofile and SOILSERIES, as Public Data 2026, subject to the Open Licence (https://tinyurl.com/2r7tcrnm) |

What the checks are scored on. None of it goes into a store.

| Check | Scored on |
|---|---|
| 1.1 | Open Government Licence v3 (Environment Agency lidar; Ordnance Survey Terrain 50) |
| 1.2 | Open Government Licence v3 (Environment Agency lidar; Ordnance Survey Terrain 50) |
| 1.6 | Open Government Licence v3 (Environment Agency lidar; Ordnance Survey Terrain 50, Open Rivers; HadUK-Grid) |
| 2.2 | Open Government Licence v3: Natural England 2025 (England Peat Map), NatureScot (Carbon and Peatland 2016, James Hutton Institute), Welsh Government (deep peat) |
| 2.4 | Open Government Licence v3, Environment Agency (levels) and Met Office HadUK-Grid (climate); TerraClimate, CC BY 4.0 (years) |
| 2.5 | Open Government Licence v3: Natural England, EPM Peat Depth Survey v1 |
| 3.13 | Open Government Licence v3 (OS Open Rivers, OS Terrain 50) |
| 3.15 | Open Government Licence v3 (Ordnance Survey Open Rivers, Terrain 50) |
| 3.1 | Data from the UK National River Flow Archive, under its own terms: not to be passed on; Open Government Licence v3 (land, rivers, weather) |
| 3.2 | Data from the UK National River Flow Archive, under its own terms: not to be passed on; Open Government Licence v3 (land, rivers, weather) |
| 3.3 | Open Government Licence v3 (River Habitat Survey, © Environment Agency copyright and/or database right 2025; land, rivers, weather) |
| 3.4 | Open Government Licence v3 (River Habitat Survey, © Environment Agency copyright and/or database right 2025; land, rivers, weather) |
| 3.7 | Open Government Licence v3, Environment Agency (flows) and British Geological Survey (rock) |
| 4.1 | WoSIS 2023-12 (ISRIC): GB-SCT-NSIS1, EU-FOREGS, EU-GEMAS, WD-ISIS CC BY 4.0; WD-WISE, WD-eSOTER CC BY 3.0; EU-SPADE CC BY-NC 4.0: scored here only, never an input, not to be shipped |
| 4.2 | WoSIS 2023-12 (ISRIC): CC BY 3.0/4.0 sets; EU-SPADE CC BY-NC 4.0: scored here only, never an input, not to be shipped |
| 4.5a | CC0 1.0, Tumber-Dávila et al. 2022, Rooting Systems of Individual Plants (Harvard Forest HF426) |
| 5.2 | Open Government Licence v3, Met Office Hadley Centre (HadCET, HadUKP) |
| 5.4 | numbers read from Forestry Commission Bulletin 114, figure 2.12 |
| 5.5 | CC BY 4.0, Deutscher Wetterdienst (gusts) and Copernicus GLO-90 (land) |
| 6.11 | Open Government Licence v3 (OS Terrain 50, Open Rivers, VectorMap; HadUK-Grid) |
| 6.12 | Open Government Licence v3 (OS Terrain 50, Open Rivers, VectorMap; HadUK-Grid) |

What else the text holds the model against.

| What | Held against | Licence or standing | Credit |
|---|---|---|---|
| Water levels at Boxford, House et al. 2016, doi 10.5285/f4b8ca09-31a7-4f20-9fc1-eb35744e28d6 | floodplain water (5.4) | Open Government Licence v3 | House, A.R. et al. (2016), copyright UK Centre for Ecology & Hydrology, doi 10.5285/f4b8ca09-31a7-4f20-9fc1-eb35744e28d6 |
| Riparian water tables, Stutter et al. 2026, doi 10.5285/70109fe8-a415-4aeb-8184-d82f7c334fe2 | floodplain water (5.4) | Open Government Licence v3 | Stutter, M.; Trojahn, S.; Lilly, A.; Baggaley, N.J.; Davies, J.; Gagkas, Z.; Haygarth, P.M.; Laudon, H.; Musolff, A.; Pihlblad, J.; Watson, H. |
| Hunworth Meadow, Clilverd et al. 2013, table and figure | floodplain water (10.3) | figures quoted from a paper, no data taken | Clilverd et al. 2013 |
| Water at Whim bog, Leeson et al. 2025, doi 10.5285/ba9ecad2-1740-41e6-8f73-b308340d49fe | bog water (10.3) | Open Government Licence v3 | Leeson, S.R. et al. (2025) |
| Five more bogs: Heinemeyer 2023; Laing and Williams 2023; Levy and Gray 2015; Helfter et al. 2015; Portmoak Community Woodland | bog water (10.3) | figures quoted from papers, no data taken | the authors |
| Soil moisture at 43 sites, COSMOS-UK, 2015 to 2022 | soil water (10.3) | Open Government Licence v3 | Contains data supplied by UK Centre for Ecology & Hydrology |
| Garden of 14 species, Reich et al. 2005, tables 1 and 2 | acidity (10.3) | figures quoted from a paper | Reich et al. 2005 |
| Rain at seven gauges and weather at 50 stations, MIDAS Open 202607 | rain's swing (6.1); evaporation (13) | Open Government Licence v3 | Met Office |
| Highest gusts at ten Dutch stations, KNMI daily data | wind by the sea (6.2) | CC0 | KNMI |
| Highest gusts at four Irish stations, Met Eireann daily data | wind by the sea (6.2) | CC BY 4.0 | Met Eireann, met.ie |
| Gusts at German stations, Deutscher Wetterdienst Climate Data Center | wind on hills (6.2) | CC BY 4.0 | Deutscher Wetterdienst |
| Highest daily gusts of ERA5, through Open-Meteo, whose service is free for non-commercial use | wind over the map (6.2) | CC BY 4.0 | Weather data by Open-Meteo.com. Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it |
| Oldest dates of peats, Payne et al. 2016, table; calibrated by Reimer et al. 2020 | spread of bog (8.1) | none stated for the table; no date is given out, and only counts are told | Payne et al. 2016 |
| Water levels at Wicken Fen, 2010 and 2011, Boreham 2017, figure 6d, doi 10.1007/s11273-017-9550-2 | fen water (5.4, 10.3) | figures read off a paper, no data taken | Boreham, S. |
| River flows and groundwater levels of England, Environment Agency Hydrology API | flood days (4.6), dry months (5.4), wells (10.5) | Open Government Licence v3 | Contains Environment Agency information |
| National Soil Map of Scotland, 1:250,000, v1.4 | thin peat (10.5) | James Hutton Institute Open Data Licence | National Soil Map of Scotland, 1:250,000, copyright and database right The James Hutton Institute 18 September 2024. Used with the permission of The James Hutton Institute. All rights reserved. Any public sector information contained in these data is licensed under the Open Government Licence v.2.0. |

wold can also read these, and nothing in this report rests on them: BGS Superficial Deposit Thickness Model (SDTM) Open V2, GB, CHELSA-TraCE21k v1.0 monthly tasmin/tasmax/pr, glacier extent and palaeo-DEM, Climate of each century of the last 21,000 years by month, 1 km (CHELSA-TraCE21k), EMODnet Geology, seabed substrate and sea-floor geology, SoilGrids250m 2017-03 absolute depth to bedrock (BDTICM). The code also holds readers for two climates whose makers state no terms; they are not described here.

## Appendix D. Versions, inputs and reproduction

| What | Where | Terms |
|---|---|---|
| code, version 0.1.0 | <https://github.com/FergusFettes/wold>; <https://pypi.org/project/wold-ground/> | Apache 2.0 |
| national tiles, 1 km | <https://huggingface.co/datasets/fergusfettes/wold-gb>, tag `v1`, folder `natural` | CC BY 4.0, with the credits of ten sources |
| national river lines | the same, folder `rivers` | CC BY 4.0, with the credits of six sources: OS Terrain 50, OS Open Rivers, HadUK-Grid averages and monthly rain, BGS Geology 625k, River Habitat Survey |
| this report and its supplement | `paper/` in the code's repository | CC BY 4.0; figures drawn from others' data keep the credits in their captions |

The credits in full are in Appendix C and in the `LICENSE` file beside the data. Peat grown through time and the runs with trees are not published as data; their numbers are in the figures' CSV files and the experiment records.

**Software described.** This report describes the wold 0.1.0 source tree shipped with it. The code, configuration and data versions of the individual runs matter more for a score than the report version.

**Frozen evaluation.** The scores in chapters 1 and 10 are the recorded evaluation of the earlier model tagged `report-1` (commit `e07dedc8e5e597a854ce7eddcc1e817ce8364e7c` in the rewritten history). The run record at `2fb40e4cbcf49905bea18aaa278af6b6663c5f35` has identical model source and the check-data changes. The public table of scores is `checks/freeze.yaml`. The internal `checks/test_halves.yaml` records the earlier looks and original commit IDs. The fine grid, deep and thin stores, and later defaults have their own evidence where discussed. The frozen scores do not measure them; section 2.5 lists each with its evidence. The tree results of 11.2 are older than the freeze. They are summaries kept from earlier versions of wold's water and of weald's tree rules, and cannot be made again from this version.

| Data | Name | Mark, the start of its sha256 |
|---|---|---|
| the store, 1 km squares of Great Britain | `gb-68f4a91/natural` | 88d0901fa0ea (`open/manifest.json`) |
| the river lines | `rivers/britain-recorded-3f8ee24f.npz` | 42889e6ad168 |
| peat grown through time | `peat-nation-68f4a91/nation-washes-3.0-lakes.npz` | 532feacf4929 |
| the ground and sea it grew on | `peat-nation-68f4a91/in-sea-open.npz` | 99314df84da7 |

| What to reproduce | Inputs and command | Access |
|---|---|---|
| This document and the provenance tables | `uv run --locked python scripts/paper.py` | Public source copy |
| Report PDF and supplementary files | See `paper/README.md` | Public source copy and the listed render tools |
| Software tests | `uv run --locked pytest -q` | Public source copy, made-up fixtures |
| Scores, parts dropped, bog spread figures | `uv run --with matplotlib python scripts/figures.py OUT scores dropped spread` | Frozen tables and experiment summaries in public source |
| Habitats, river lines, bogs through time figures | Run `scripts/figures.py OUT habitats rivers bogs` with Matplotlib | Matching national store, river lines and peat run named above |
| Coast and valley figures | Run `scripts/figures.py OUT coast valley` with Matplotlib | Matching national store and raw maps under `WOLD_RAW_PATH` |
| Store | `wold recut STORE --out NEW` | Store manifest and the raw maps it names |
| River lines | In Python, `wold.rivers.cut(raw, waits="recorded")` | Raw maps and recorded flow inputs |
| Building part of an observational check | `wold cards 2.4 --build`, for example | Required observations and splits, where access is available |

**What the public copy leaves out.** Some figures require inputs beyond the plotted PNGs and summary CSVs. In particular the CSV beside a map may give totals or a transect only. Individual soil pits, some historical climate runs, and the test and sealed observations stay outside the export. Published scores for those checks are evidence records. An experiment may refer to a withheld script or input. Its command and access are given in the source record when available.

Test parts are not to be scored again: this report has used its look at them. `--build` leaves them shut; the tag `report-1` has no such flag, and its plain `wold cards` opens them.

**One check was altered after the frozen run.** 1.6 scored the river's bed as each pixel has it, 0.78 m, which is the score in this report. The store has beds evened along the river, which gave 0.66 m in the same run, and the check now scores those. It fails either way.

## Appendix E. Words

| Word | Meaning here |
|---|---|
| base status | how limy the ground is, a score from 0, acid, to 1, chalk |
| bog, fen | peat fed by rain alone; peat fed by a river or springs |
| BP | years before 1950 |
| building part, test part, sealed part | places dealt by chance to make rules on, to score them on, and to leave shut |
| conductivity | how fast water moves through ground, m a day or m/s |
| drought index | water that roots drew over water they wanted, 0 to 1, in months of 5.5 °C or more; 1 is no drought |
| gleyed | of soil: wet long enough each year to lose its rust colour |
| judged by | what a check measures wold against: the yardstick |
| habitat | one of eight kinds of ground in a square, by height over the stream and slope |
| look | one scoring of a test part |
| middle | the median |
| peat on both rulers | how much of the mapped peat is found, and how much of what is named is right |
| potential evaporation | what well-watered short grass would lose, by a formula, mm |
| scour | a flood strips the ground and its trees |
| specific yield | the share of the ground's volume that drains when the water falls |
| store | the file that holds every square's ground and climate |
| transmissivity | how much water a metre's width of ground passes sideways, m² a day |
| trial places | twelve squares of 1 km used to try rules with trees |
| wetness | the share of roots that lie below the water |

## References

Works are listed by the name they go by in the text. *Read* says how: at the source, in part, as data, or only through another work. The list serves both the main report and the methods supplement; many of the works are cited only in the supplement, its tables or its gap register.

- **Abatzoglou et al. 2018**. Abatzoglou, John T.; Dobrowski, Solomon Z.; Parks, Sean A.; Hegewisch, Katherine C. (2018). TerraClimate, a high-resolution global dataset of monthly climate and climatic water balance from 1958–2015. Scientific Data 5, 170191. https://doi.org/10.1038/sdata.2017.191. *Read:* data.
- **Abatzoglou, Hegewisch, Yin and Kalashnikov 2026**. Abatzoglou, John T.; Hegewisch, Katherine C.; Yin, Cong; Kalashnikov, Dmitri A. (2026). TerraClimate v1.1: an updated high-resolution global monthly climate and climatic water balance dataset with pseudo-global warming scenarios. Scientific Data. *Read:* data; version 1.1 is archived as Zenodo 10.5281/zenodo.23961197; details not confirmed.
- **Agricultural Land Classification JP069 2025**. Welsh Government; Defra (2025). Agricultural Land Classification of England and Wales: guidelines for grading the quality of agricultural land. Joint Publication 069. *Read:* source.
- **Allen et al. 1997**. Allen, D J; Brewerton, L J; Coleby, L M; Gibbs, B R; Lewis, M A; MacDonald, A M; Wagstaff, S J; Williams, A T (1997). The physical properties of major aquifers in England and Wales. British Geological Survey Technical Report WD/97/34; Environment Agency R&D Publication 8. *Read:* part.
- **Allen et al. 1998, FAO-56**. Allen, R. G.; Pereira, L. S.; Raes, D.; Smith, M. (1998). Crop evapotranspiration: guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56. https://www.fao.org/4/x0490e/x0490e00.htm. *Read:* source, web chapters x0490e06 to 08.
- **Armstrong and Garwood 1991**. Armstrong, Adrian C.; Garwood, E. A. (1991). Hydrological consequences of artificial drainage of grassland. Hydrological Processes 5, 157-174. https://doi.org/10.1002/hyp.3360050204. *Read:* source.
- **Best et al. 2011**. Best, M. J.; Pryor, M.; Clark, D. B.; Rooney, G. G.; Essery, R. L. H.; Ménard, C. B.; Edwards, J. M.; Hendry, M. A.; Porson, A.; Gedney, N.; Mercado, L. M.; Sitch, S.; Blyth, E.; Boucher, O.; Cox, P. M.; Grimmond, C. S. B.; Harding, R. J. (2011). The Joint UK Land Environment Simulator (JULES), model description – Part 1: Energy and water fluxes. Geoscientific Model Development 4, 677-699. https://doi.org/10.5194/gmd-4-677-2011. *Read:* abstract.
- **Beven and Kirkby 1979**. Beven, Keith J.; Kirkby, Michael J. (1979). A physically based, variable contributing area model of basin hydrology. Hydrological Sciences Bulletin 24, 43-69. https://doi.org/10.1080/02626667909491834. *Read:* abstract.
- **Beyer, Krapp and Manica 2020**. Beyer, Robert M.; Krapp, Mario; Manica, Andrea (2020). High-resolution terrestrial climate, bioclimate and vegetation for the last 120,000 years. Scientific Data 7, 236. https://doi.org/10.1038/s41597-020-0552-1. *Read:* source.
- **BGS OR/15/028**. Ó Dochartaigh, B É; MacDonald, A M; Fitzsimons, V; Ward, R (2015). Scotland's aquifers and groundwater bodies. British Geological Survey Open Report OR/15/028. *Read:* part.
- **Blyth 2002**. Blyth, E. (2002). Modelling soil moisture for a grassland and a woodland site in south-east England. Hydrology and Earth System Sciences 6, 39-48. https://doi.org/10.5194/hess-6-39-2002. *Read:* secondhand.
- **Boreham 2017**. Boreham, Steve (2017). Variations in groundwater chemistry and hydrology at Wicken Fen, Cambridgeshire, UK. Wetlands Ecology and Management 26, 17-35. https://doi.org/10.1007/s11273-017-9550-2. *Read:* in part: figure 6d.
- **Bouten et al. 1987**.  (1987). *Read:* secondhand, through Mapping Manual 2004, p. V-26; details not confirmed.
- **Bradley et al. 2011**. Bradley, Sarah L.; Milne, Glenn A.; Shennan, Ian; Edwards, Robin (2011). An improved glacial isostatic adjustment model for the British Isles. Journal of Quaternary Science 26, 541-552. https://doi.org/10.1002/jqs.1481. *Read:* data, through Scourse et al. 2024.
- **Bréda et al. 1993**. Bréda, N.; Cochard, H.; Dreyer, E.; Granier, A. (1993). Water transfer in a mature oak stand (Quercus petraea): seasonal evolution and effects of a severe drought. Canadian Journal of Forest Research 23, 1136-1143. https://doi.org/10.1139/x93-144. *Read:* secondhand.
- **Bréda et al. 1995**. Bréda, N.; Granier, A.; Barataud, F.; Moyne, C. (1995). Soil water dynamics in an oak stand. Plant and Soil 172, 17-27. https://doi.org/10.1007/bf00020856. *Read:* secondhand.
- **Brutsaert 2008**. Brutsaert, Wilfried (2008). Long-term groundwater storage trends estimated from streamflow records: Climatic perspective. Water Resources Research 44, 2007WR006518. https://doi.org/10.1029/2007wr006518. *Read:* secondhand.
- **Bugmann 1996**. Bugmann, Harald K. M. (1996). A Simplified Forest Model to Study Species Composition Along Climate Gradients. Ecology 77, 2055-2074. https://doi.org/10.2307/2265700. *Read:* source.
- **Chandler et al. 1990**. Chandler, R. J.; Leroueil, S.; Trenter, N. A. (1990). Measurements of the permeability of London Clay using a self-boring permeameter. Géotechnique 40, 113-124. https://doi.org/10.1680/geot.1990.40.1.113. *Read:* part.
- **Clilverd et al. 2013**. Clilverd, H.M.; Thompson, J.R.; Heppell, C.M.; Sayer, C.D.; Axmacher, J.C. (2013). River–floodplain hydrology of an embanked lowland Chalk river and initial response to embankment removal. Hydrological Sciences Journal 58, 627-650. https://doi.org/10.1080/02626667.2013.774089. *Read:* source.
- **Clymo 1984**. Clymo, R. S. (1984). The limits to peat bog growth. Philosophical Transactions of the Royal Society of London. B, Biological Sciences 303, 605-654. https://doi.org/10.1098/rstb.1984.0002. *Read:* source for the summary, p. 606; the rest secondhand.
- **Cook and Moorby 1993**. Cook, Hadrian F.; Moorby, Hilary (1993). English Marshlands Reclaimed for Grazing: a Review of the Physical Environment. Journal of Environmental Management 38, 55-72. https://doi.org/10.1006/jema.1993.1029. *Read:* source for p. 67.
- **Dijkstra 1959**. Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. Numerische Mathematik 1, 269-271. https://doi.org/10.1007/bf01386390. *Read:* standard.
- **Dixon et al. 2018**. Dixon, N.; Crosby, C. J.; Stirling, R.; Hughes, P. N.; Smethurst, J.; Briggs, K.; Hughes, D.; Gunn, D.; Hobbs, P.; Loveridge, F.; Glendinning, S.; Dijkstra, T.; Hudson, A. (2018). In situ measurements of near-surface hydraulic conductivity in engineered clay slopes. Quarterly Journal of Engineering Geology and Hydrogeology 52, 123-135. https://doi.org/10.1144/qjegh2017-059. *Read:* part.
- **EN 1991-1-4**. European Committee for Standardization (2005). EN 1991-1-4: Eurocode 1: Actions on structures - Part 1-4: General actions - Wind actions. CEN. *Read:* source.
- **Finch 2000**. Finch, J. W. (2000). Modelling the soil moisture deficits developed under grass and deciduous woodland: the implications for water resources. Water and Environment Journal 14, 371-376. https://doi.org/10.1111/j.1747-6593.2000.tb00275.x. *Read:* secondhand.
- **Forestry Commission Bulletin 114**. Quine, Chris; Coutts, Mike; Gardiner, Barry; Pyatt, Graham (1995). Forests and Wind: Management to Minimise Damage. Forestry Commission Bulletin 114, HMSO, London. https://cdn.forestresearch.gov.uk/1995/03/fcbu114.pdf. *Read:* source.
- **Frolking et al. 2010**. Frolking, S.; Roulet, N. T.; Tuittila, E.; Bubier, J. L.; Quillet, A.; Talbot, J.; Richard, P. J. H. (2010). A new model of Holocene peatland net primary production, decomposition, water balance, and peat accumulation. Earth System Dynamics 1, 1-21. https://doi.org/10.5194/esd-1-1-2010. *Read:* source.
- **Gardner 1958**. Gardner, W. R. (1958). Some steady-state solutions of the unsaturated moisture flow equation with application to evaporation from a water table. Soil Science 85, 228-232. https://doi.org/10.1097/00010694-195804000-00006. *Read:* secondhand.
- **GEBCO 2024**. GEBCO Bathymetric Compilation Group (2024). The GEBCO_2024 Grid: a continuous terrain model of the global oceans and land. NERC EDS British Oceanographic Data Centre NOC. https://doi.org/10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f. *Read:* data.
- **Gilman et al. 1990**. Gilman, K.; Marshall, D.C.W.; Dixon, A.J. (1990). Hydrological studies of West Sedgemoor 1989-1990. Institute of Hydrology report for Wessex Region of the National Rivers Authority. *Read:* secondhand, through Holman et al. 2026, p. 23.
- **Gilvear et al. 1997**. Gilvear, D. J.; Sadler, P. J. K.; Tellam, J. H.; Lloyd, J. W. (1997). Surface water process and groundwater flow within a hydrologically complex floodplain wetland, Norfolk Broads, U.K. Hydrology and Earth System Sciences 1, 115-135. https://doi.org/10.5194/hess-1-115-1997. *Read:* source for table 5.
- **Graham et al. 2009**. Graham, M.T.; Ball, D.F.; Ó Dochartaigh, B.É.; MacDonald, A.M. (2009). Using transmissivity, specific capacity and borehole yield data to assess the productivity of Scottish aquifers. Quarterly Journal of Engineering Geology and Hydrogeology 42, 227-235. https://doi.org/10.1144/1470-9236/08-045. *Read:* part.
- **Gregory et al. 2011**.  (2011). Defra project SP1106, sub-project 3. *Read:* source for table 2; details not confirmed.
- **Hargreaves and Samani 1985**. Hargreaves, George H.; Samani, Zohrab A. (1985). Reference Crop Evapotranspiration from Temperature. Applied Engineering in Agriculture 1, 96-99. https://doi.org/10.13031/2013.26773. *Read:* source.
- **Heinemeyer 2023**. Heinemeyer, Andreas (2023). Restoration of heather-dominated blanket bog vegetation for biodiversity, carbon storage, greenhouse gas emissions and water regulation. Comparing burning to alternative mowing and uncut management. 10 year report. University of York. https://doi.org/10.15124/yao-2wtg-kb53. *Read:* source.
- **Helfter et al. 2015**. Helfter, C.; Campbell, C.; Dinsmore, K. J.; Drewer, J.; Coyle, M.; Anderson, M.; Skiba, U.; Nemitz, E.; Billett, M. F.; Sutton, M. A. (2015). Drivers of long-term variability in CO2 net ecosystem exchange in a temperate peatland. Biogeosciences 12, 1799-1811. https://doi.org/10.5194/bg-12-1799-2015. *Read:* source.
- **Hey and Thorne 1986**. Hey, Richard D.; Thorne, Colin R. (1986). Stable Channels with Mobile Gravel Beds. Journal of Hydraulic Engineering 112, 671-689. https://doi.org/10.1061/(asce)0733-9429(1986)112:8(671). *Read:* secondhand, through reviews; Soar and Thorne 2001 regroups its data.
- **Hobbs et al. 2002**. Hobbs, P R N; Hallam, J R; Forster, A; Entwisle, D C; Jones, L D; Cripps, A C; Northmore, K J; Self, S J; Meakin, J L (2002). Engineering geology of British rocks and soils: Mudstones of the Mercia Mudstone Group. British Geological Survey Research Report RR/01/02. *Read:* part.
- **Hobley et al. 2017**. Hobley, Daniel E. J.; Adams, Jordan M.; Nudurupati, Sai Siddhartha; Hutton, Eric W. H.; Gasparini, Nicole M.; Istanbulluoglu, Erkan; Tucker, Gregory E. (2017). Creative computing with Landlab: an open-source toolkit for building, coupling, and exploring two-dimensional numerical models of Earth-surface dynamics. Earth Surface Dynamics 5, 21-46. https://doi.org/10.5194/esurf-5-21-2017. *Read:* abstract.
- **Hollis et al. 2019**. Hollis, Dan; McCarthy, Mark; Kendon, Michael; Legg, Tim; Simpson, Ian (2019). HadUK-Grid – A new UK dataset of gridded climate observations. Geoscience Data Journal 6, 151-159. https://doi.org/10.1002/gdj3.78. *Read:* data.
- **Holman et al. 2026**. Holman, I. P.; Grabowski, R.; Momblanch, A. (2026). Lowland agricultural peat characteristics which influence peat hydrology: literature review. Environment Agency SC230026/R2. *Read:* source for pp. 23 to 31.
- **House et al. 2016**. House, A.R.; Roberts, C.; Stratford, C.J.; Old, G.H.; Hewitt, E.J.; Bell, R.; Manamsa, K.; Woods, I.; Williams, P.; Townsend, J.; Sorensen, J.; Thompson, J. (2016). Groundwater levels data for the CEH River Lambourn Observatory at Boxford (01/02/2012 to 16/01/2015). NERC Environmental Information Data Centre. https://doi.org/10.5285/f4b8ca09-31a7-4f20-9fc1-eb35744e28d6. *Read:* data.
- **Huber 2019**. Huber, Nica (2019). Towards robust projections of future forest dynamics: why there is no silver bullet to cope with complexity. ETH Zurich. https://doi.org/10.3929/ethz-b-000397310. *Read:* source.
- **Jackson and Hunt 1975**. Jackson, P. S.; Hunt, J. C. R. (1975). Turbulent wind flow over a low hill. Quarterly Journal of the Royal Meteorological Society 101, 929-955. https://doi.org/10.1002/qj.49710143015. *Read:* abstract.
- **Jackson et al. 1996**. Jackson, R. B.; Canadell, J.; Ehleringer, J. R.; Mooney, H. A.; Sala, O. E.; Schulze, E. D. (1996). A global analysis of root distributions for terrestrial biomes. Oecologia 108, 389-411. https://doi.org/10.1007/bf00333714. *Read:* source.
- **Janes et al. 2017**. Janes, V. J. J.; Nicholas, A. P.; Collins, A. L.; Quine, T. A. (2017). Analysis of fundamental physical factors influencing channel bank erosion: results for contrasting catchments in England and Wales. Environmental Earth Sciences 76. https://doi.org/10.1007/s12665-017-6593-x. *Read:* source.
- **Johnson 1967**. Johnson, A. I. (1967). Specific yield: compilation of specific yields for various materials. US Geological Survey Water-Supply Paper 1662-D. *Read:* source.
- **Jones et al. 2000**. Jones, H K; Morris, B L; Cheney, C S; Brewerton, L J; Merrin, P D; Lewis, M A; MacDonald, A M; Coleby, L M; Talbot, J C; McKenzie, A A; Bird, M J; Cunningham, J; Robinson, V K (2000). The physical properties of minor aquifers in England and Wales. British Geological Survey Technical Report WD/00/04; Environment Agency R&D Publication 68. *Read:* part.
- **Karger et al. 2017**. Karger, Dirk Nikolaus; Conrad, Olaf; Bohner, Jurgen; Kawohl, Tobias; Kreft, Holger; Soria-Auza, Rodrigo Wilber; Zimmermann, Niklaus E.; Linder, H. Peter; Kessler, Michael (2017). Climatologies at high resolution for the earth's land surface areas. Scientific Data 4, 170122. https://doi.org/10.1038/sdata.2017.122. *Read:* data.
- **Karger et al. 2021**. Karger, Dirk Nikolaus; Conrad, Olaf; Böhner, Jürgen; Kawohl, Tobias; Kreft, Holger; Soria-Auza, Rodrigo Wilber; Zimmermann, Niklaus E.; Linder, H. Peter; Kessler, Michael (2021). Climatologies at high resolution for the earth's land surface areas (CHELSA V2.1). EnviDat. https://doi.org/10.16904/envidat.228. *Read:* data.
- **Karger et al. 2023**. Karger, Dirk Nikolaus; Nobis, Michael P.; Normand, Signe; Graham, Catherine H.; Zimmermann, Niklaus E. (2023). CHELSA-TraCE21k – high-resolution (1 km) downscaled transient temperature and precipitation data since the Last Glacial Maximum. Climate of the Past 19, 439-456. https://doi.org/10.5194/cp-19-439-2023. *Read:* data.
- **Klinck et al., Environment Agency W28**. Klinck, B. A.; Hopson, P. N.; Morigi, A. N.; Bloodworth, A. J.; Inglethorpe, S. D. J.; Entwisle, D. C.; Wealthall, G. P. (1997). The Hydrogeological Classification of Superficial Clay: The hydrogeological characterisation of glacial till in East Anglia. Environment Agency R&D Technical Report W28. https://www.gov.uk/government/publications/the-hydrogeological-classification-of-superficial-clay. *Read:* part.
- **Kuusisto 1980**. Kuusisto, Esko (1980). On the Values and Variability of Degree-Day Melting Factor in Finland. Hydrology Research 11, 235-242. https://doi.org/10.2166/nh.1980.0011. *Read:* source.
- **Ladekarl 1998**. Ladekarl, Ulla Lyngs (1998). Estimation of the components of soil water balance in a Danish oak stand from measurements of soil moisture using TDR. Forest Ecology and Management 104, 227-238. https://doi.org/10.1016/s0378-1127(97)00266-1. *Read:* secondhand.
- **Laing and Williams 2023**. Laing, Sophie; Williams, Ellie (2023). Marches Mosses BogLIFE project: final monitoring report. Marches Mosses BogLIFE project. https://themeresandmosses.co.uk/wp-content/uploads/2023/04/Ecological-Monitoring-Report-Marches-Mosses-BogLIFE-Report-version-5-compressed.pdf. *Read:* source.
- **Leeson et al. 2025**. Leeson, S.R.; Deshpande, A.G.; Levy, P.E.; Harvey, D.; van Dijk, N.; Sheppard, L.J.; Leith, I.D.; Crossley, A.; Jones, M.R. (2025). Meteorological and soil data from Whim Bog, Scotland, UK, 2003–2023. NERC EDS Environmental Information Data Centre. https://doi.org/10.5285/ba9ecad2-1740-41e6-8f73-b308340d49fe. *Read:* data.
- **Leonardi et al. 2023**. Leonardi, Michela; Hallett, Emily Y.; Beyer, Robert; Krapp, Mario; Manica, Andrea (2023). pastclim 1.2: an R package to easily access and use paleoclimatic reconstructions. Ecography 2023, e06481. https://doi.org/10.1111/ecog.06481. *Read:* source.
- **Leopold and Maddock 1953**. Leopold, Luna Bergere; Maddock, Thomas (1953). The hydraulic geometry of stream channels and some physiographic implications. US Geological Survey. https://doi.org/10.3133/pp252. *Read:* source.
- **Levy and Gray 2015**. Levy, P E; Gray, A (2015). Greenhouse gas balance of a semi-natural peatbog in northern Scotland. Environmental Research Letters 10, 094019. https://doi.org/10.1088/1748-9326/10/9/094019. *Read:* source.
- **Li et al. 2018**. Li, Changjia; Grayson, Richard; Holden, Joseph; Li, Pengfei (2018). Erosion in peatlands: Recent research progress and future directions. Earth-Science Reviews 185, 870-886. https://doi.org/10.1016/j.earscirev.2018.08.005. *Read:* source.
- **Lilly 1994**. Lilly, A. (1994). The determination of field-saturated hydraulic conductivity in some Scottish soils using the Guelph permeameter. Soil Use and Management 10, 72-78. https://doi.org/10.1111/j.1475-2743.1994.tb00462.x. *Read:* source.
- **MacDonald et al. 2012**. MacDonald, A.M.; Maurice, L.; Dobbs, M.R.; Reeves, H.J.; Auton, C.A. (2012). Relating in situ hydraulic conductivity, particle size and relative density of superficial deposits in a heterogeneous catchment. Journal of Hydrology 434-435, 130-141. https://doi.org/10.1016/j.jhydrol.2012.01.018. *Read:* source.
- **Mao et al. 2018**. Mao, Rong; Zhang, Xinhou; Song, Changchun; Wang, Xianwei; Finnegan, Patrick M. (2018). Plant functional group controls litter decomposition rate and its temperature sensitivity: An incubation experiment on litters from a boreal peatland in northeast China. Science of The Total Environment 626, 678-683. https://doi.org/10.1016/j.scitotenv.2018.01.162. *Read:* source.
- **Mapping Manual 2004**. ICP Modelling and Mapping (2004). Mapping critical loads (Mapping Manual, chapter 5). ICP Modelling and Mapping. *Read:* source.
- **Messager et al. 2016**. Messager, Mathis Loïc; Lehner, Bernhard; Grill, Günther; Nedeva, Irena; Schmitt, Oliver (2016). Estimating the volume and age of water stored in global lakes using a geo-statistical approach. Nature Communications 7, 13603. https://doi.org/10.1038/ncomms13603. *Read:* data.
- **Montgomery and Dietrich 1994**. Montgomery, David R.; Dietrich, William E. (1994). A physically based model for the topographic control on shallow landsliding. Water Resources Research 30, 1153-1171. https://doi.org/10.1029/93wr02979. *Read:* source for eq. 1.
- **Montgomery and Foufoula-Georgiou 1993**. Montgomery, David R.; Foufoula-Georgiou, Efi (1993). Channel network source representation using digital elevation models. Water Resources Research 29, 3925-3934. https://doi.org/10.1029/93wr02463. *Read:* source.
- **Moore et al. 2007**. Moore, Tim R.; Bubier, Jill L.; Bledzki, Leszek (2007). Litter Decomposition in Temperate Peatland Ecosystems: The Effect of Substrate and Site. Ecosystems 10, 949-963. https://doi.org/10.1007/s10021-007-9064-5. *Read:* source.
- **Morris et al. 2022**. Morris, P. J.; Davies, M. L.; Baird, A. J.; Balliston, N.; Bourgault, M.-A.; Clymo, R. S.; Fewster, R. E.; Furukawa, A. K.; Holden, J.; Kessel, E.; Ketcheson, S. J.; Kløve, B.; Larocque, M.; Marttila, H.; Menberu, M. W.; Moore, P. A.; Price, J. S.; Ronkanen, A.-K.; Rosa, E.; Strack, M.; Surridge, B. W. J.; Waddington, J. M.; Whittington, P.; Wilkinson, S. L. (2022). Saturated Hydraulic Conductivity in Northern Peats Inferred From Other Measurements. Water Resources Research 58. https://doi.org/10.1029/2022wr033181. *Read:* source.
- **Murray and Pullar 1910**. Murray, John; Pullar, Laurence; Chumley, James. (1910). Bathymetrical survey of the Scottish fresh-water lochs. Challenger Office. https://doi.org/10.5962/bhl.title.28712. *Read:* data: areas of lochs.
- **Nardi et al. 2019**. Nardi, F.; Annis, A.; Di Baldassarre, G.; Vivoni, E. R.; Grimaldi, S. (2019). GFPLAIN250m, a global high-resolution dataset of Earth’s floodplains. Scientific Data 6, 180309. https://doi.org/10.1038/sdata.2018.309. *Read:* source.
- **Nixon 1959**. Nixon, M. (1959). A study of the bank-full discharges of rivers in England and Wales. Proceedings of the Institution of Civil Engineers 12, 157-174. https://doi.org/10.1680/iicep.1959.12123. *Read:* source.
- **Nobre et al. 2011**. Nobre, A.D.; Cuartas, L.A.; Hodnett, M.; Rennó, C.D.; Rodrigues, G.; Silveira, A.; Waterloo, M.; Saleska, S. (2011). Height Above the Nearest Drainage – a hydrologically relevant new terrain model. Journal of Hydrology 404, 13-29. https://doi.org/10.1016/j.jhydrol.2011.03.051. *Read:* abstract.
- **O'Loughlin 1986**. O'Loughlin, E. M. (1986). Prediction of Surface Saturation Zones in Natural Catchments by Topographic Analysis. Water Resources Research 22, 794-804. https://doi.org/10.1029/wr022i005p00794. *Read:* source for eq. 1.
- **Oliver et al. 1983**. Oliver, Barry G.; Thurman, Earl M.; Malcolm, Ronald L. (1983). The contribution of humic substances to the acidity of colored natural waters. Geochimica et Cosmochimica Acta 47, 2031-2035. https://doi.org/10.1016/0016-7037(83)90218-1. *Read:* source.
- **Pawson et al. 2008**. Pawson, R. R.; Lord, D. R.; Evans, M. G.; Allott, T. E. H. (2008). Fluvial organic carbon flux from an eroding peatland catchment, southern Pennines, UK. Hydrology and Earth System Sciences 12, 625-634. https://doi.org/10.5194/hess-12-625-2008. *Read:* source.
- **Payne et al. 2016**. Payne, Richard J.; Ratcliffe, Joshua; Andersen, Roxane; Flitcroft, Catherine E. (2016). A meta-database of peatland palaeoecology in Great Britain. Palaeogeography, Palaeoclimatology, Palaeoecology 457, 389-395. https://doi.org/10.1016/j.palaeo.2016.05.025. *Read:* data: its table of dates alone.
- **Payne et al. 2025**. Payne, Neal; Harry, Joshua; Ballantyne, Rachel; Brudenell, Matthew; Davies, Matthew; Stastney, Phil (2025). Fenscapes: archaeology, natural heritage and environmental change in the Fens of eastern England. Antiquity 100, e4. https://doi.org/10.15184/aqy.2025.10236. *Read:* source for figure 4; online in October 2025, in the volume of 2026.
- **Petit and Pauquet 1997**. Petit, F.; Pauquet, A. (1997). Bankfull Discharge Recurrence Interval in Gravel-bed Rivers. Earth Surface Processes and Landforms 22, 685-693. https://doi.org/10.1002/(sici)1096-9837(199707)22:7<685::aid-esp744>3.0.co;2-j. *Read:* source.
- **Pike 1964**. Pike, J.G. (1964). The estimation of annual run-off from meteorological data in a tropical climate. Journal of Hydrology 2, 116-123. https://doi.org/10.1016/0022-1694(64)90022-8. *Read:* secondhand; not held.
- **Plummer and Busenberg 1982**. Plummer, L.Niel; Busenberg, Eurybiades (1982). The solubilities of calcite, aragonite and vaterite in CO2-H2O solutions between 0 and 90°C, and an evaluation of the aqueous model for the system CaCO3-CO2-H2O. Geochimica et Cosmochimica Acta 46, 1011-1040. https://doi.org/10.1016/0016-7037(82)90056-4. *Read:* source.
- **Portmoak Community Woodland**. Portmoak Community Woodland. ecology page, water table graph. *Read:* source: a web page; details not confirmed.
- **Posch et al. 2003**. Posch, M.; Hettelingh, J.-P.; Slootweg, J. (2003). Manual for dynamic modelling of soil response to atmospheric deposition. RIVM report 259101012. *Read:* source.
- **Rawls et al. 1983**. Rawls, Walter J.; Brakensiek, Donald L.; Miller, Norman (1983). Green-ampt Infiltration Parameters from Soils Data. Journal of Hydraulic Engineering 109, 62-70. https://doi.org/10.1061/(asce)0733-9429(1983)109:1(62). *Read:* source.
- **Rawls et al. 1992**. Rawls, W. J.; Ahuja, L. R.; Brakensiek, D. L.; Shirmohammadi, A. (1992). Infiltration and soil water movement. Handbook of Hydrology, chapter 5, ed. D. R. Maidment, McGraw-Hill. *Read:* secondhand, as tabulated in Landlab, which says only Rawls et al. 1992; that it means this chapter is our reading; details not confirmed.
- **Reich et al. 2005**. Reich, Peter B.; Oleksyn, Jacek; Modrzynski, Jerzy; Mrozinski, Pawel; Hobbie, Sarah E.; Eissenstat, David M.; Chorover, Jon; Chadwick, Oliver A.; Hale, Cynthia M.; Tjoelker, Mark G. (2005). Linking litter calcium, earthworms and soil properties: a common garden test with 14 tree species. Ecology Letters 8, 811-818. https://doi.org/10.1111/j.1461-0248.2005.00779.x. *Read:* source.
- **Reimer et al. 2020**. Reimer, Paula J; Austin, William E N; Bard, Edouard; Bayliss, Alex; Blackwell, Paul G; Bronk Ramsey, Christopher; Butzin, Martin; Cheng, Hai; Edwards, R Lawrence; Friedrich, Michael; Grootes, Pieter M; Guilderson, Thomas P; Hajdas, Irka; Heaton, Timothy J; Hogg, Alan G; Hughen, Konrad A; Kromer, Bernd; Manning, Sturt W; Muscheler, Raimund; Palmer, Jonathan G; Pearson, Charlotte; van der Plicht, Johannes; Reimer, Ron W; Richards, David A; Scott, E Marian; Southon, John R; Turney, Christian S M; Wacker, Lukas; Adolphi, Florian; Büntgen, Ulf; Capano, Manuela; Fahrni, Simon M; Fogtmann-Schulz, Alexandra; Friedrich, Ronny; Köhler, Peter; Kudsk, Sabrina; Miyake, Fusa; Olsen, Jesper; Reinig, Frederick; Sakamoto, Minoru; Sookdeo, Adam; Talamo, Sahra (2020). The IntCal20 Northern Hemisphere Radiocarbon Age Calibration Curve (0–55 cal kBP). Radiocarbon 62, 725-757. https://doi.org/10.1017/rdc.2020.41. *Read:* data: the curve alone.
- **Roberts and Rosier 1994**. Roberts, John; Rosier, Paul T. W. (1994). Comparative estimates of transpiration of ash and beech forest at a chalk site in southern Britain. Journal of Hydrology 162, 229-245. https://doi.org/10.1016/0022-1694(94)90229-1. *Read:* secondhand.
- **Roberts and Rosier 2005**. Roberts, J.; Rosier, P. (2005). The impact of broadleaved woodland on water resources in lowland UK: III. The results from Black Wood and Bridgets Farm compared with those from other woodland and grassland sites. Hydrology and Earth System Sciences 9, 614-620. https://doi.org/10.5194/hess-9-614-2005. *Read:* secondhand.
- **Santore et al. 1995**. Santore, Robert C.; Driscoll, Charles T.; Aloi, Michael (1995). A Model of Soil Organic Matter and its Function in Temperate Forest Soil Development. ASA, CSSA, and SSSA Books, 275-298. https://doi.org/10.2136/1995.carbonforms.c13. *Read:* source for the site density; the pK through the Mapping Manual.
- **Schouwenaars 1990**. Schouwenaars, J. M. (1990). Problem-oriented studies on plant-soil-water relations. PhD thesis, Wageningen Agricultural University. *Read:* secondhand, through van der Schaaf 1999.
- **SCI P394**. Hughes, A. F. (2013). Wind actions to BS EN 1991-1-4. Steel Construction Institute P394. *Read:* source.
- **Scourse et al. 2024**. Scourse, James; Ward, Sophie; Wainwright, Adam; Bradley, Sarah; Wilson, Jerome Keaton; Guo, Jessica (2024). An interactive visualization and data portal tool (PALTIDE) for relative sea level and palaeotidal simulations of the northwest European shelf seas since the Last Glacial Maximum. Journal of Quaternary Science 39, 831-838. https://doi.org/10.1002/jqs.3615. *Read:* data.
- **Seibert 2003**. Seibert, Jan; Bishop, Kevin; Rodhe, Allan; McDonnell, Jeffrey J. (2003). Groundwater dynamics along a hillslope: a test of the steady state hypothesis. Water Resources Research 39, 2002WR001404. https://doi.org/10.1029/2002wr001404. *Read:* source for pp. 2-2 and 2-3 and table 1.
- **Soar and Thorne 2001**. Soar, Philip J.; Thorne, Colin R. (2001). Channel Restoration Design for Meandering Rivers. Defense Technical Information Center. https://doi.org/10.21236/ada397049. *Read:* source for p. 158 and table 5.9.
- **Soil Survey of Scotland Staff 1981**. Soil Survey of Scotland Staff (1981). Soil maps of Scotland at a scale of 1:250 000. Macaulay Institute for Soil Research, Aberdeen. *Read:* data.
- **SoilGrids250m 2017**. Hengl, Tomislav; Mendes de Jesus, Jorge; Heuvelink, Gerard B. M.; Ruiperez Gonzalez, Maria; Kilibarda, Milan; Blagotić, Aleksandar; Shangguan, Wei; Wright, Marvin N.; Geng, Xiaoyuan; Bauer-Marschallinger, Bernhard; Guevara, Mario Antonio; Vargas, Rodrigo; MacMillan, Robert A.; Batjes, Niels H.; Leenaars, Johan G. B.; Ribeiro, Eloi; Wheeler, Ichsani; Mantel, Stephan; Kempen, Bas (2017). SoilGrids250m: Global gridded soil information based on machine learning. PLOS ONE 12, e0169748. https://doi.org/10.1371/journal.pone.0169748. *Read:* data.
- **South East Strategic Reservoir report 2025**.  (2025). South East Strategic Reservoir, Preliminary Environmental Information, appendix 5.2. *Read:* part; details not confirmed.
- **Spencer 2016**. Spencer, Michael (2016). Reanalysis of Scottish mountain snow conditions. University of Edinburgh. *Read:* source.
- **Stanley et al. 2026**. Stanley, S.; Antoniou, V.; Askquith-Ellis, A.; Ball, L.; Bennett, E.S.; Blake, J.R.; Boorman, D.B.; Brooks, M.; Cirstet, V.; Clarke, M.A.; Cooper, H.M.; Cowan, N.J.; Cumming, A.; Evans, J.G.; Farrand, P.; Fry, M.; Harvey, D.; Houghton-Carr, H.; Howson, T.; Jiménez-Arranz, G.; Keen, Y.; Khamis, D.; Leeson, S.; Lord, W.D.; Morrison, R.; Nash, G.V.; O'Callaghan, F.; Retter, A.; Rylett, D.; Scarlett, P.M.; Smith, R.J.; St Quintin, P.; Swain, O.; Szczykulska, M.; Teagle, S.; Thornton, J.L.; Trill, E.J.; Vincent, P.; Ward, H.C.; Warwick, A.C.; Winterbourn, J.B. (2026). Daily and sub-daily hydrometeorological and soil moisture data (2013-2025) [COSMOS-UK]. NERC EDS Environmental Information Data Centre. https://doi.org/10.5285/dde10e2b-ee1a-4b2b-a247-176db2f7bb31. *Read:* data.
- **Stutter et al. 2011**. Stutter, M. I.; Lumsdon, D. G.; Rowland, A. P. (2011). Three representative UK moorland soils show differences in decadal release of dissolved organic carbon in response to environmental change. Biogeosciences 8, 3661-3675. https://doi.org/10.5194/bg-8-3661-2011. *Read:* source.
- **Stutter et al. 2026**. Stutter, M.; Trojahn, S.; Lilly, A.; Baggaley, N.J.; Davies, J.; Gagkas, Z.; Haygarth, P.M.; Laudon, H.; Musolff, A.; Pihlblad, J.; Watson, H. (2026). Soil water table and river hydrology data from six UK riparian observatories, 2023-2025. NERC EDS Environmental Information Data Centre. https://doi.org/10.5285/70109fe8-a415-4aeb-8184-d82f7c334fe2. *Read:* data.
- **Sutanudjaja et al. 2018**. Sutanudjaja, Edwin H.; van Beek, Rens; Wanders, Niko; Wada, Yoshihide; Bosmans, Joyce H. C.; Drost, Niels; van der Ent, Ruud J.; de Graaf, Inge E. M.; Hoch, Jannis M.; de Jong, Kor; Karssenberg, Derek; López López, Patricia; Peßenteiner, Stefanie; Schmitz, Oliver; Straatsma, Menno W.; Vannametee, Ekkamol; Wisser, Dominik; Bierkens, Marc F. P. (2018). PCR-GLOBWB 2: a 5 arcmin global hydrological and water resources model. Geoscientific Model Development 11, 2429-2453. https://doi.org/10.5194/gmd-11-2429-2018. *Read:* abstract.
- **Sverdrup 1990**. Sverdrup, H. U. (1990). The kinetics of base cation release due to chemical weathering. Lund University Press, Lund. *Read:* secondhand, through Mapping Manual 2004, eq. 5.39.
- **Swenson et al. 2019**. Swenson, Sean C.; Clark, Martyn; Fan, Ying; Lawrence, David M.; Perket, Justin (2019). Representing Intrahillslope Lateral Subsurface Flow in the Community Land Model. Journal of Advances in Modeling Earth Systems 11, 4044-4065. https://doi.org/10.1029/2019ms001833. *Read:* abstract.
- **Swinnen et al. 2019**. Swinnen, Ward; Broothaerts, Nils; Verstraeten, Gert (2019). Modelling long-term blanket peatland development in eastern Scotland. Biogeosciences 16, 3977-3996. https://doi.org/10.5194/bg-16-3977-2019. *Read:* source.
- **Taylor and Lee 1984**. Taylor, P.A.; Lee, R.J. (1984). Simple Guidelines for Estimating Wind Speed Variations due to Small Scale Topographic Features. Climatological Bulletin 18(2), 3-32. https://cmosarchives.ca/CB/cb1802.pdf. *Read:* source.
- **Thornthwaite 1948**. Thornthwaite, C. W. (1948). An approach toward a rational classification of climate. Geographical Review 38, 55-94. https://doi.org/10.2307/210739. *Read:* secondhand, search results.
- **Thornthwaite and Mather 1957**. Thornthwaite, C.W.; Mather, J.R. (1957). Instructions and tables for computing potential evapotranspiration and the water balance. Publications in Climatology 10, 183-311. *Read:* secondhand, search results.
- **Tumber-Dávila et al. 2022**. Tumber-Dávila, Shersingh Joseph; Schenk, H. Jochen; Du, Enzai; Jackson, Robert B. (2022). Plant sizes and shapes above and belowground and their interactions with climate. New Phytologist 235, 1032-1056. https://doi.org/10.1111/nph.18031. *Read:* data.
- **Turc 1954**. Turc, L. (1954). *Read:* secondhand; not held; details not confirmed.
- **UBA 03/2021**. Reinds, Gert Jan; Thomas, Daphne; Posch, Maximilian; Slootweg, Jaap (2021). Critical loads for eutrophication and acidification for European terrestrial ecosystems. German Environment Agency Dokumentationen 03/2021. https://www.umweltbundesamt.de/en/publikationen/critical-loads-for-eutrophication-acidification-for. *Read:* source.
- **van der Schaaf 1999**. van der Schaaf, S. (1999). Analysis of the hydrology of raised bogs in the Irish Midlands: a case study of Raheenmore Bog and Clara Bog. Doctoral thesis, Wageningen Agricultural University, ISBN 90-5808-062-5. *Read:* source, seven numbers on pp. 15, 158, 162, 368, 369.
- **Walker et al. 2009**. Walker, Mike; Johnsen, Sigfus; Rasmussen, Sune Olander; Popp, Trevor; Steffensen, Jørgen-Peder; Gibbard, Phil; Hoek, Wim; Lowe, John; Andrews, John; Björck, Svante; Cwynar, Les C.; Hughen, Konrad; Kershaw, Peter; Kromer, Bernd; Litt, Thomas; Lowe, David J.; Nakagawa, Takeshi; Newnham, Rewi; Schwander, Jakob (2009). Formal definition and dating of the GSSP (Global Stratotype Section and Point) for the base of the Holocene using the Greenland NGRIP ice core, and selected auxiliary records. Journal of Quaternary Science 24, 3-17. https://doi.org/10.1002/jqs.1227. *Read:* part.
- **Walmsley et al. 1989**. Walmsley, J.L.; Taylor, P.A.; Salmon, J.R. (1989). Simple Guidelines for Estimating Wind Speed Variations due to Small-scale Topographic Features - An Update. Climatological Bulletin 23(1), 3-14. https://cmosarchives.ca/CB/cb2301.pdf. *Read:* source.
- **Ward et al. 2016**. Ward, Sophie L.; Neill, Simon P.; Scourse, James D.; Bradley, Sarah L.; Uehara, Katsuto (2016). Sensitivity of palaeotidal models of the northwest European shelf seas to glacial isostatic adjustment since the Last Glacial Maximum. Quaternary Science Reviews 151, 198-211. https://doi.org/10.1016/j.quascirev.2016.08.034. *Read:* data, through Scourse et al. 2024.
- **Wealthall et al., Environment Agency W29**. Wealthall, G. P.; Brandon, A.; Inglethorpe, S. D. J.; Entwisle, D. C. (1997). The Hydrogeological Classification of Superficial Clay: The hydrogeological characterisation of glacial till and glacio-lacustrine sediments in Shropshire. Environment Agency R&D Technical Report W29. https://www.gov.uk/government/publications/the-hydrogeological-classification-of-superficial-clay. *Read:* part.
- **Wellings 1984**. Wellings, S. R. (1984). Recharge of the Upper Chalk aquifer at a site in Hampshire, England. Journal of Hydrology 69, 259-273. https://doi.org/10.1016/0022-1694(84)90166-5. *Read:* secondhand.
- **Wellings and Bell 1980**. Wellings, S. R.; Bell, J. P. (1980). Movement of water and nitrate in the unsaturated zone of Upper Chalk near Winchester, Hants., England. Journal of Hydrology 48, 119-136. https://doi.org/10.1016/0022-1694(80)90070-0. *Read:* secondhand.
- **Wheeler et al. 2004**. Wheeler, B.D.; Gowing, D.J.G.; Shaw, S.C.; Mountford, J.O.; Money, R.P. (2004). Ecohydrological guidelines for lowland wetland plant communities. Environment Agency. *Read:* source.
- **Willmott et al. 1985**. Willmott, Cort J.; Rowe, Clinton M.; Mintz, Yale (1985). Climatology of the terrestrial seasonal water cycle. Journal of Climatology 5, 589-606. https://doi.org/10.1002/joc.3370050602. *Read:* source for eqs. 10 to 13.
- **Wilson 2023**. Wilson, J. Keaton (2023). Raw Data for PALTIDE App. Zenodo. https://doi.org/10.5281/zenodo.10020211. *Read:* data.
- **WoSIS 2023**. Batjes, Niels; Calisto, Luis; de Sousa, Luis (2024). Readme file (WoSIS Snapshot, December 2023). ISRIC - World Soil Information. https://doi.org/10.17027/isric-wdc-rgkv-d111. *Read:* data.

*Code read:* landsim's recharge routine and weald's water, climate and ground interfaces.
