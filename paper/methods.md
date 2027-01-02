<!-- built from paper/chapters by scripts/paper.py; edit those -->

# wold: the ground, water and weather of Britain under a model forest

Fergus Fettes

### Abstract

A riverbank and a dry hillside can share a kilometre square but give trees very different water supplies. wold (version 0.1.0) is a Python library that turns maps of terrain, geology, rivers and climate into versioned tiles for Great Britain. It divides each square into up to eight terrain habitats and calculates snow, soil water, the water table and river supply through each month. A coupled ecological model can return canopy cover for the next year. Finer local grids can supply that model with terrain, coast and peat in more detail, while water is still calculated by the kilometre square. Runs through time use reconstructed climate and changing sea level to explore how the ground could have changed since the start of the Holocene, 11,700 years ago. The national tiles and river lines are published as open data under CC BY 4.0.

Every rule and number either has a recorded source or is marked as assumed; about half (c. 50 %) are assumed. This technical report documents equations, sources, data licences and evaluation against simple baseline rules. The evaluation, made on one fixed version of the model, showed that wold predicts the yearly flow and the location of rivers usefully well, but it gave weak results for shallow water tables and several soil properties. For the past, the peat rules we tested predicted when bogs began less well than giving every bog the same age, and a rule using rainfall alone located mapped bog just as well. These results limit how wold should be used: as environmental input to ecological simulations, and as a tool for comparing ground processes across places and scenarios.

## 1. What wold is, and what it must not be used for

**wold describes the ground under a forest, and how water moves through it from month to month.** It covers Great Britain in squares of one kilometre and can supply finer ground for local runs. It was built so that a separate model of trees, called weald, could be run on real ground, both today and since the end of the last ice age.

**Why the ground needs a model of its own.** In one square kilometre of Britain a river bank, a wet flat and a thin-soiled slope can lie side by side, and each suits different trees. Many forest models give each site one climate and one store of soil water. wold splits each square into as many as eight habitats and follows the water in each.

**What goes in:**
- open maps of terrain, rivers, lakes, rock, and the loose deposits that cover the rock;
- average temperature, rain and sunshine;
- recorded weather, from 1950 to 2025 for single places and from 1971 to 2010 for maps (6.1);
- for the past, monthly output from a climate model, at intervals of a thousand years.

**What comes out,** for each habitat in each square:
- how dry the growing season is: the water that plants got divided by the water they could have used, from 0 to 1;
- how deep the water table lies in each month, and how much of the rooted soil is below it;
- soil depth, texture and lime content; days under flood; the strongest gust of the year;
- for the past, where bog and fen peat lie and how deep they are, and where the coast runs.

wold has two parts. The *cutter* turns maps into squares and habitats (chapter 4). The *engine* calculates how water moves through them, month by month (chapter 5). Trees draw on this water, and their crowns in turn change it (chapter 9).

### Words used in this report

Some ordinary words have a fixed meaning here. Appendix E has a longer list.

| Word | What it means in this report |
|---|---|
| **square, cell** | one piece of the grid. The national grid has squares of 1 km |
| **habitat** | one of eight kinds of ground within a square, such as riverbank or upper slope |
| **store** | the published folder of map files that holds every square's ground and climate |
| **water table** | the level below which the ground is full of water |
| **median** | the middle value of a list put in order: half are larger, half smaller |
| **within a factor of 1.5** | no more than 1.5 times too high or too low |
| **simplest rule** | the plain guess that wold has to beat, such as one number for every place |
| **development, test and sealed sets** | measured places divided at random: one set to build the rules on, one to score them on, and one that nobody has looked at (chapter 3) |
| **default, optional** | a default rule runs unless told otherwise; an optional rule runs only if asked for |
| **assumed** | a number with no source: our own guess |
| **drought index** | the first item in the list above. 1 means no drought |
| **BP** | "before present": years before 1950, as used for radiocarbon dates |
| **HadCM3** | the climate model whose reconstruction of the past wold uses by default |
| **gap 6, `GAP 6`** and the like | an entry in the numbered list of known weaknesses, the gap register |

### Where it sits among other models

ForClim simulates forest succession and treats soil water as a single bucket (Bugmann 1996). wold keeps that bucket as a reference, and lets another model supply the canopy for several habitats in each square. TOPMODEL also uses topography to work out where ground is wet, and predicts runoff from the changing area of a basin that contributes to it (Beven and Kirkby 1979). wold passes monthly flow from square to square and supplies water, flood and terrain data for habitats from the bank to the slope. The `pastclim` package helps researchers obtain climate reconstructions (Leonardi et al. 2023). Those reconstructions can be used as input to wold, which adds simulated water and peat. When peat really began to form in the Holocene has to come from separate observations.

Four other kinds of model are related to it.

- *Toolkits.* Landlab gives grids and process components from which others build models of the land surface (Hobley et al. 2017). wold is one fixed sequence of steps for one country, with its data, and takes some soil numbers from Landlab's tables (5.4).
- *Large-scale water models.* PCR-GLOBWB 2 models the whole Earth's water, including people's use of it, in cells of 5 arc minutes (Sutanudjaja et al. 2018). JULES calculates the exchange of energy and water between land and air (Best et al. 2011). wold has no energy balance and no water use, and its time step is a fraction of a month. Its detail goes into the kinds of ground within a kilometre.
- *Hillslopes inside a land model.* Swenson et al. (2019) let water move sideways between the columns of a hillslope in the Community Land Model. wold's habitats share one water table and pass nothing to each other directly (`GAP 29`).
- *Peat at one place.* The Holocene Peat Model grows a column of peat from yearly layers of litter (Frolking et al. 2010), and Swinnen et al. (2019) grow blanket peat over a Scottish landscape. wold borrows rates from both and applies them to all of Britain. It does so more coarsely, and it is poor at predicting when bogs began (1.2).

None of these models was run beside wold, so this section says how they differ and not which is better.

### 1.1 How far it can be trusted for today

**wold is mostly reliable on how much water rivers carry in a year and on where they run. It is not reliable on their width, depth or level.** It gets the height of low ground right, but not its slope. It reproduces runs of dry and cold years, and gusts on German hills, but not gusts on British low ground. It mostly fails on water in the soil, on wet ground, and on what the soil is made of.

Each line of the table below is a check from chapter 10. "Read before" means that earlier versions had already been scored on the same places. A pass then shows that the rule still works, not that it has been proved on fresh ground.

**"Judged by" names what wold was measured against, not another model.** In most cases that is the best measurement available. A fail means that wold is too far from it. The column "Simplest rule" shows how well a plain guess does on the same places.

Lidar is ground height measured by laser from the air. wold does not start from it but from a coarser map, OS Terrain 50, which covers all of Britain. Lidar is available as an option in England. It is off by default because it shows today's ditches and embankments (chapter 13). The slope check fails on low ground only, where slopes come out 17 % too steep. On every other kind of ground they are right within 2 %.

| What wold says | Judged by | Score | Asked | Simplest rule | Verdict |
|---|---|---|---|---|---|
| Height of low ground, on pixels of 50 m | lidar, England | 94 % of pixels within 1 m | 90 % |  | still holds, read before |
| Depth of peat where there is some, as wold judges it from maps | peat probed in the field, England | median error a factor of 1.65 | 2, and better than one depth for all | 1.79 | still holds, read before |
| Yearly flow of rivers | river gauges, Britain | 96 % within a factor of 2 | 95 % | 63 % | still holds, read before |
| Winter flow over summer flow | river gauges, Britain | median error a factor of 1.19 | 1.3 | 1.25 | holds, after two fails on the same gauges |
| Rivers in the right place, joined in the right order | the river map that wold's routing follows | 96.4 % of length within 100 m | 95 % |  | pass |
| Runs of dry and cold years | English weather records since 1766 | 16 of 16 measures within wold's spread | all | 15 of 16 | still holds, read before |
| Strongest gust on hills, in Germany | weather stations, Germany | 11 % out, typically | 12 % | 26 % | still holds, read before |
| Slope of the ground, on pixels of 50 m | lidar, England | slopes on low ground come out 1.17 times too steep; within 2 % elsewhere | 1.10 on every kind of ground |  | **fails** |
| How high the ground beside a river stands over its water | lidar, England | median error 0.78 m | 0.5 m | 1.23 m | **fails** |
| Which squares are peat today, as wold judges it from the geology map | the peat maps of England, Scotland and Wales | finds 32 % of mapped peat; 83 % of what it calls peat is correct | 80 and 70 % | 18 and 47 % | **fails** |
| How deep the water lies in summer, in three classes | wells dipped by hand, England | 72 % right | better than always saying deep | 75 % | **fails** |
| Width of rivers | river surveys, England | 64 % within a factor of 1.5 | 70 % | 33 % | **fails** |
| Depth of rivers in summer | river surveys, England | 46 % within a factor of 1.5 | 50 % | 40 % | **fails** |
| Days a year a river stands over its bank, by a rule of rock and season | river gauges, England | wrong by a factor of 1.51 | a fifth better than one number | 1.48 | **fails** |
| Soil as shallow, gleyed, peat or deep | soil profiles, Britain | deep and peat mostly right; none of 41 gleyed soils found | 2 in 3 of every class |  | **fails** |
| Topsoil as sandy, loamy or clayey | soil profiles, Britain | 35 % right in the worst class; 74 % over all | 2 in 3 of every class | 79 % over all, by always saying sandy | **fails** |
| How deep trees root | measured roots, north-west Europe | 39 % within a factor of 1.5 | 50 %, and 10 percentage points over the species alone | 37 % | **fails** |
| Strongest gust in ten and in fifty years, British low ground | the published gust curves of three weather stations | 13 % out at the worst of three stations | 10 % | 12 % | **fails** |

**Compare each score with the simplest rule,** which is one number for every place, the commonest class, or chance.

Three of the passes beat it only narrowly:
- winter flow over summer flow: typically wrong by a factor of 1.19, against 1.25 for the simplest rule;
- peat depth: a factor of 1.65, against 1.79;
- runs of dry and cold years: 16 of 16 measures, against 15.

Four of the fails are worse than it:
- topsoil texture is right at 74 % of places, where always saying "sandy" is right at 79 %;
- depth to water in wells is right at 72 %, where always saying "deep" is right at 75 %;
- days of river flow over the bank are wrong by a factor of 1.51, against 1.48;
- gusts on low ground are 13 % out, against 12 %.

The pass for winter flow over summer flow came after the rule had failed twice on the same gauges and been rewritten.

So wold can be used to compare kinds of ground, or one choice of rule with another, over many squares. It cannot say what one field, wood or bog is like.

### 1.2 How far it can be trusted for the past

**wold is much less reliable for the past, and most of what it says about the past has not been tested at all.** A run through 11,700 years starts from bare ground, is driven by a climate model's monthly output, and ends at the present. Only that end point can be compared with maps.

| Question | What can be said | How far to trust it |
|---|---|---|
| Where is there bog today, after a run of 11,700 years? | wold finds 70.9 % of mapped peat, and 45.5 % of the squares it calls bog are mapped as peat. Picking the same number of the rainiest squares does as well: 73.3 % and 47.1 % | no better than rainfall |
| When did a bog begin? | Start dates miss the 27 dated peat bases of the development set by 5,130 years on average, and are mostly too early. Those dates had been looked at before. Giving every bog the same age misses by 2,030 years | do not use |
| How deep is the peat on hills? | The median is 0.98 m, against a measured median of 0.68 m | too deep |
| How much of Britain was bog 9,000 years ago? | 27.5 % or 23.0 % of squares, depending on which dates of the climate model are used. A second set of bog rules gives far less | quote a wide range, never one number |
| What was the climate? | One climate model's monthly output. At seven of its thirteen dates the correction is borrowed from other dates. It gives a wet summer in the south-east of England 9,000 years ago and a hot, dry climate 7,000 years ago. Neither should be treated as a real event | the broad trend only |
| What was the weather of a given century? | Recorded years (1971 to 2010 for maps), shifted to that century's average. There is no cold spell 8,200 years ago, and no drought worse than those on record | not known |
| Where were rivers, lakes and floodplains? | Where they are today, in every century | assumed |
| What was the ground before peat and river silt covered it? | Bare rock or a guess | assumed |

**For the past, use wold as a set of stated assumptions, and run every result under more than one of them:** with both sets of bog rules, and with the climate both with and without its seven borrowed dates. Where those runs disagree, wold has no answer. Where they agree, they may still all be wrong in the same way.

### 1.3 What it must not be used for

- **Flood risk or river levels.** The river's level in the engine does not change by default.
- **The state of a real field, farm or nature reserve.** Soil depth, texture and lime content come from rules, not from a survey of the place.
- **Drained, embanked or pumped land.** The model includes no drains, embankments or pumps ([`GAP 4`](gaps.md)).
- **Soil pH on lowland sand.** The model fails there: the site at Thursley ends at pH 6.1 under pine, where British heath soils measure 4 to 5 (`GAP 13`).
- **A forecast for a given year.** Weather is drawn at random from the record.
- **The age of a bog, or the presence of bog in a past century, as a fact** (section 8.1).

### 1.4 How much of it is assumed

About half the rules, numbers and lookup tables have no source and are assumed. Chapter 3 counts them and explains how each kind is marked. Every known gap has a number and is listed in [gaps.md](gaps.md).

## 2. The whole in one picture and one table

wold does two jobs, one after the other. The *cutter* (chapter 4) reads maps of terrain, rock and climate once, and sorts the land into habitats and rivers. The *engine* (chapters 5 to 8) then calculates water, weather and peat on that ground, year by year. A tree model can be run on top (chapter 9).

![The flow of maps and monthly water through wold. Historical runs supply century conditions. The living model returns crown cover for the next year.](figures/architecture.png)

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

## 3. How to read a rule

**Every rule and number that shapes a result has a record.** The record gives the rule's name, its equation, its numbers, where they come from and how well they are known. The names are the same in this text, in the tables of Appendices A and B and in the code, and an automatic test fails if a number in the code has no record. Each rule and number has one of five marks.

| Mark | Meaning |
|---|---|
| *measured* | fitted here, to data that is named |
| *fitted* | chosen after comparing model results with observations on the development set |
| *published* | taken unchanged from a source |
| *adapted* | taken from a source and changed for use here; the record says how |
| *prior*, in the text "assumed" | no source: our own guess |

| of | measured | published | adapted | prior | fitted |
|---|---|---|---|---|---|
| rules | 19 | 25 | 43 | 53 | 1 |
| constants | 49 | 34 | 5 | 50 | 0 |
| tables | 32 | 39 | 20 | 144 | 6 |

**So close to half of wold is assumed.** Chapter 11 looks at which of those assumptions matter. By chapter:

| Chapter | Rules, numbers and tables | Assumed | Share |
|---|---|---|---|
| 4, the maps | 198 | 106 | 54 % |
| 5, water | 168 | 71 | 42 % |
| 6, weather and storms | 31 | 12 | 39 % |
| 7, acidity and nitrogen | 24 | 12 | 50 % |
| 8, through time | 80 | 32 | 40 % |
| 9, under a forest | 19 | 14 | 74 % |
| all | 520 | 247 | 48 % |

**The record also says how each source was read.** *Source*: we read the passage itself. *Secondhand*: we read it as quoted in another work, and the text says so. *Unread*: we saw only an abstract or a search result. *Own*: our own rule or fit. *Standard*: found in any textbook. *Data*: a data set, not a claim. Relying on sources known only at second hand is a weakness in itself (`GAP 18`). Some rules were carried over from landsim, an earlier landscape model by the same author. A landsim rule with no source of its own counts as assumed.

**Rules can be default, optional or off.** A *default* rule runs unless told otherwise. An *optional* rule has to be asked for by its name; it is either unproven or needs something else to go with it. A rule that is *off* failed a test, or made something worse. It is kept so that anyone can try it again (chapter 13).

**How rules were tested.** Before a rule was made, the places with measurements were divided at random:

- the **development set**, on which rules may be fitted and compared;
- the **test set**, scored only when a rule is finished, with the pass mark and the expected result written down first;
- where there are enough places, a **sealed set** that no one has opened.

The code and the experiment records call these the building, test and sealed parts.

**Each time a test set is scored, it becomes weaker evidence.** The first scoring is the fairest. After it, whoever changes the rule has seen the result, so a later pass proves less. Chapter 10 therefore gives, beside each score, how often its test set had been scored before and what was changed afterward. Some data describe what a run through time should end with, such as today's peat, soil depth and river silt. Those runs never read such data.

**Pass marks were set before scoring.** A score that misses its mark is a fail, however near it comes. Most scores are shown beside the score of the *simplest rule*: one number for every place, the commonest class, or chance. A rule that does not beat it is not worth having, whether or not it passes.

**In the equations** symbols are explained under each. Water is in mm over the ground it lies on, heights are in m, flow is in m³/s, and months are numbered 1 to 12 from January. "Wrong by a factor of 1.3" means 1.3 times too high or too low. Where a typical value is given, it is the median unless the text says otherwise.

`GAP` followed by a number points to a list of known holes, given at the end of chapter 12.

## 4. The maps

**This chapter describes the ground before any water moves over it.** A program, `wold cut`, reads open maps and writes a *store*: for every square of land, its height, rock, soil, climate and the shares of eight habitats. The store used throughout this report covers Great Britain in squares of 1 km. It was made once, by commit 68f4a91, and is named `gb-68f4a91`. A second file holds the *river lines*, `britain-recorded-3f8ee24f`: 2,790,612 river pixels of 50 m with their flow in each month.

Counts and shares in this chapter come from `gb-68f4a91` itself (`scripts/store_numbers.py`). Limits called *assumed* have no source.

### 4.1 Input data

| Input | Source | Used for |
|---|---|---|
| height of the ground | OS Terrain 50, 50 m | everything that depends on the shape of the ground |
| water, rivers and their direction, names | OS VectorMap District, OS Open Rivers, OS Open Names | open water, river routing, finding what people dug |
| lakes and reservoirs | HydroLAKES 1.0 | which water is a reservoir |
| lakes before their dams | Murray and Pullar 1910, read by hand | 25 lakes under or beside reservoirs |
| rock and loose deposits | BGS Geology 625k | class of rock and deposit, base status, how the ground carries water |
| topsoil texture | BGS Soil Parent Material Model, 1 km | texture |
| average climate, 1981 to 2010 | HadUK-Grid, 1 km; CHELSA 2.1 where it has none | temperature, rain, daily range |
| sunshine | CHELSA 2.1 | sunshine only |

Every raw file is checked against a recorded sha256. `wold sources` lists versions and licences. Appendix C gives credits. Recorded years of weather are described in chapter 6, past climate and sea level in chapter 8.

**Ireland, the Isle of Man and the Channel Islands are not in the store.** It holds 239,559 squares with any land. Of these, 230,292 are at least half land, and the engine works on those.

### 4.2 Terrain

**Each square is made of 400 pixels of 50 m.** Slope is calculated for each pixel, by central differences, and then averaged. The slope of a square is therefore the mean steepness of its ground, not the fall from one square to the next (rule `slope`).

**Its known faults** were found by comparison with Environment Agency lidar on 125 squares of 1 km (scores in chapter 10) (`experiments/ground.yaml`):

- On low ground the 50 m map is about 1.2 times too steep, because of small errors in the survey.
- The pixel that holds a small river is mostly riverbank, so its ground stands 0.95 m above the water on chalk and 1.2 to 1.5 m elsewhere. Section 5.1 explains how this is handled.
- It shows today's ground, including ditches, embankments, quarries and the flat floor of a drained reservoir.

**Cells smaller than 1 km** are available as an option, down to 25 m, using OS Terrain 50 smoothed to pixels of 12.5 m by a cubic spline (rule `smoothed heights`). They passed seven of eight marks set beforehand, and missed the other by 0.04 percentage points (`experiments/fine_cuts.yaml`). They are meant for looking at the shape of the ground: the water on a valley floor comes out too low in them (`experiments/cell_rivers.yaml`).

### 4.3 Which way water runs

**Rivers follow the river map, in the direction its arrows point.** Terrain at 50 m is too coarse to show which way a river runs on flat land. So the routing uses the lines and arrows of OS Open Rivers, and uses the shape of the ground only between them (rule `national rivers by the map's arrows`) (`experiments/river_arrows.yaml`).

1. A mapped river is given a level that rises by 2 mm a km going upstream from the open sea. This level is for routing only and is never used as a height.
2. All other land is raised by 30 m, so that water drains to the nearest river and not across it.
3. Running against an arrow costs as much as 1,000 km of river. Water does so only where it has no other way out, which allows for the few arrows that are wrong.
4. A canal counts as ten times its length, so a river leaves by a canal only if its own way is ten times longer.
5. Where the map breaks a river off, it is joined to the nearest river within 500 m that reaches the sea. A tidal river that ends in a firth continues through the low-water channel to the open sea.
6. Each river pixel leads to the next pixel of its own river. Where two rivers share a pixel, it belongs to the larger, so a ditch beside a river, or an aqueduct over it, takes no water from it.
7. Closed hollows are filled, and each remaining pixel drains to the steepest of its eight neighbours.

All these numbers are assumed.

**A channel begins** where the area draining to it reaches 1 km² (assumed), or 16 km² on bare chalk. The chalk figure is measured. Natural rivers on bare chalk begin at a median drained area of 17.2 km² or less in the south of England (328 river heads) and 9.2 km² or less in the north (30 heads). On mixed ground each km² counts according to its own threshold (rule `where channels begin`).

**Cutting out only part of the country can lose water.** A river that rises outside the chosen box comes out too small, unless a wider box is given for the land upstream. `wold cut` warns when a mapped river loses more than a tenth of its channels upstream. No river in the national store does. The twelve trial sites of the runs with trees were cut in windows of 21 km with 1 km more around them. At two of them, Newark and Glen Affric, the window alone would lose most of the river, so their whole river basins were read (`experiments/cut_off.py`).

### 4.4 Runoff and the river lines

**Yearly runoff** is rain less evaporation, by a formula for whole years (rule `yearly runoff`):

$$Q = P - \frac{P}{\left(1 + (P/PET)^{2}\right)^{1/2}}$$

$Q$, $P$ and $PET$ are the year's runoff, rain and potential evaporation, in mm (Turc 1954; Pike 1964; we have read neither). Evaporation, the term subtracted, approaches $PET$ where rain is plentiful and approaches the rainfall where rain is scarce. **This formula is used only to work out the size of channels and rivers.** The engine has its own water balance (chapter 5). The two differ, and every time the river lines are made the program prints by how much.

**Two versions of potential evaporation (PET) are in use.** The water balance and the river lines use the Penman-Monteith formula, as the reference evapotranspiration $ET_0$ of FAO-56, calculated from the Met Office's averages of temperature, sunshine, humidity and wind for 1981 to 2010. The habitats' channels, and peat grown through time, use Thornthwaite's formula (1948).

**FAO-56 has been the default for the water balance since 31 December 2026.** Before that it was Thornthwaite's, and the results in chapters 10 and 11 were measured with Thornthwaite's unless they say otherwise. Peat keeps Thornthwaite's, as a stated exception, because bogs grown with FAO-56 spread too far: over 35 % of ground, against 28 % with Thornthwaite's, where 17.2 % is mapped (chapter 13). Outside Britain only Thornthwaite's can be used, and it has to be asked for. It gives too much evaporation on hills, by 17 to 18 % above 200 m:

$$PET_m = 16 \left(\frac{10\,T_m}{I}\right)^{a} \frac{L_m}{12}\frac{d_m}{30}, \qquad I = \sum_m \left(\frac{T_m}{5}\right)^{1.514}$$

$T_m$ is the month's mean temperature (°C, not below 0), $L_m$ day length in hours, $d_m$ days in the month, and $a$ a cubic in $I$. The formula takes no account of wind, humidity or sunshine.

**The flow of a river in each month** (rules `runoff by month` and `water that waits in the rock`). The engine runs each square under grass, on silt loam 1 m deep, through the thirty recorded years 1981 to 2010. The water that leaves the soil gives the pattern through the year, which is scaled to the yearly total above. Part of it is then held back in the ground, in a store that empties by $1 - e^{-t/122}$, with $t$ in days:

| Ground | Share held back |
|---|---:|
| bare or covered chalk | 1.00 |
| sandstone, sand and gravel | 0.52 |
| limestone | 0.51 |
| all other | 0.36 |

The shares and the 122 days are *measured*: fitted to the monthly flows of 168 river gauges (`experiments/river_recorded.yaml`). Each month's water enters the store at the start of the month, so it waits 107 days on average, not 122. The days cannot be compared with times read from how fast rivers fall. This is the option `waits="recorded"`, the default. An older rule, `waits="once"`, has one average year on evaporation by warmth, shares of 1.00, 0.86, 0.90 and 0.77, and 97 days.

*A doubt.* In the dry east, calculated flow from June to September is only 0.60 of what the gauges measure. Most of the difference is at gauges below towns, and we take it to be waste water, but the evidence comes from few rivers (`experiments/river_networks.yaml`).

**The flow of a river pixel** is the sum of the runoff of all the land that drains to it, month by month (rule `river lines`). The median river pixel carries a mean flow of 0.09 m³/s, one in ten carries more than 2.2, and the largest carries 240.

**Width, depth and speed** depend on the flow $q$ at the time and the river's mean flow $Q_m$, both in m³/s:

$$w = 8.04\,Q_m^{0.458}\left(\frac{q}{Q_m}\right)^{0.26}, \qquad d = 0.273\,Q_m^{0.209}\,S^{-0.12}\left(\frac{q}{Q_m}\right)^{0.40}, \qquad v = \frac{q}{w\,d}$$

$w$ is the width of the water and $d$ its depth along a run, both in m; over a riffle (a shallow, fast stretch) $d$ is half as much. $S$ is the slope of the river, taken over 50 channel widths, but over no less than 1 km and no more than 10 km (assumed). The exponents of $q$ are Leopold and Maddock's (1953). The rest is fitted to 984 of the least altered sites of the River Habitat Survey (rules `river width`, `river depth`, `river speed`) (`experiments/river_size.py`). The speeds have not been tested.

**Bankfull width**, the width of the river when it is full to the top of its banks, sets the size of the riverbank habitat. It has its own formula: $W = 3.33\,\sqrt{5\,Q_m}$, in m, with $Q_m$ in m³/s. The 5 is the ratio of bankfull flow to mean flow (assumed). The 3.33 lies between the values for grassy and wooded banks in Hey and Thorne (1986), secondhand. Their four classes of bank run from 4.33, grassy, to 2.34, the most wooded. Soar and Thorne (2001, table 5.9) sort the same data into two classes: 3.69 for 29 sites under grass and 2.45 for 33 under trees. *A known fault:* the banks in wold stand under forest, so wooded channels should be about a quarter narrower than they are here.

![Rivers of Britain by their mean flow](figures/rivers.png)

*Figure 4.1. River lines of the frozen file with a mean flow of 1 m³/s or more, 25,300 km in all: 14,800 km carry 1 to 5 m³/s, 7,200 km 5 to 20, 2,900 km 20 to 80 and 430 km more than 80. Flow is the model's and no gauge is drawn. Lines run through the lakes on their way. Contains OS data © Crown copyright and database right. Flow rests on HadUK-Grid (Met Office) and the British Geological Survey's 1:625,000 geology. Numbers: `figures/rivers.csv`.*

### 4.5 Open water, and the lakes under reservoirs

**The program can make one of three versions of the water map.** `present` is the map as it is. `natural` leaves out water that people made. `wild` is `natural`, and also restores natural lakes that a dam enlarged to their earlier size. The national store of this report is `wild`; the twelve trial sites were cut as `natural`.

**What counts as made by people** (rule `water without what people dug`; the limits are assumed):

- *River links* are left out if they are named as such (Drain, Dyke, Canal, Leat and the like), if the map calls them a canal, or if they are unnamed and straight, meaning that their length is under 1.02 times the distance between their ends.
- *Water areas* are kept if a natural link runs along at least a fifth of their length. They are also kept if they are compact pools with a natural name (Loch, Tarn, Mere), or if the land within 500 m rises by 100 m or more, which distinguishes a tarn from a gravel pit.
- *Reservoirs* are left out if HydroLAKES or a name within 100 m calls them that.

In the national store this left out 317 km² of reservoir, 444 km² of drain and canal, and 515 km² of pools. **The rule cannot restore what was there before.** Drained fens keep the shape of drained land, and a straightened river keeps its straight course.

**Dammed lakes.** HydroLAKES lists 25 natural lakes as reservoirs, because a dam raised them. For 24 of them the size before the dam is known, from the bathymetrical survey of 1902 to 1904, or for Haweswater from one of 1894. Today's reservoir is shrunk evenly from its shore until the surveyed area is left (rule `natural lakes that a dam changed`). The earlier size of Thirlmere was not found, so it keeps today's shore.

*How good this is.* We compared the old survey with today's map on other lochs that were never dammed, with pass marks set beforehand, and **it missed them twice**. The median loch agreed within 5 %, but only nine of twelve agreed within 15 %, where eleven were required (`experiments/dammed_lakes.yaml`). The restored sizes are good to about a quarter, and the position of the old shore is a guess. We keep the correction because a lake that is wrong by a quarter is nearer the truth than dry land. The field `dammed_lake` marks the 531 squares affected, and none of them may be used to score lakes or water.

### 4.6 Eight habitats

**A square contains more than one kind of ground.** Each of its pixels is divided between water, riverbank and one other habitat, and the square keeps the share of each and its average conditions (rules `strips of water and bank`, `habitat classes`, `cell means by class`). A pixel takes the first habitat in this list that fits:

| Habitat | Rule | Share of Britain |
|---|---|---:|
| open water | mapped water; or a channel, at its bankfull width | 1.95 % |
| riverbank | a strip on each side as wide as the channel, 5 to 30 m | 0.64 % |
| steep ground | slope of 30° or more | 0.96 % |
| floodplain | ground that a flood reaches, as explained below | 9.01 % |
| valley floor | less than 2 m above its stream | 4.69 % |
| lower slope | 2 to 10 m above | 16.96 % |
| middle slope | 10 to 40 m above | 33.77 % |
| upper slope | 40 m or more above | 32.02 % |

Shares are of the squares that are at least half land. **The limits are assumed.** The height bands follow an idea of Swenson et al. (2019), of which we read only the abstract. The habitat areas have not been compared with any measurement (check 1.3, not built).

**Height above the stream** is a pixel's height less that of the channel pixel it drains to. Hydrologists call it HAND, height above the nearest drainage (Nobre et al. 2011, abstract). The bands above use the ground height of that channel pixel. The height of roots above the water is a different figure, corrected for the height of the bank: section 5.1.

**Floodplain** (rule `floodplain by flow path`). Only channels that carry water in the model can start a flood. Dug channels that the map leaves out cannot, and nor can dry valleys on bare chalk that drain too little land to count as a channel. Low ground in either can still be flooded from a river downstream. Ground counts as floodplain if its height above its river is no more than

$$h = A^{0.3}$$

with $h$ in m and $A$ the drained area in km², for rivers that drain 10 km² or more (assumed). Nardi et al. (2019, eq. 1) say only that $h$ is *in proportion to* $A^{0.3}$ and give no coefficient. The coefficient of 1 is the one used in the program pyflwdir, and is assumed here. **It gives a flood 15 m deep for the Trent at Newark** (`GAP 3`). *A known fault:* land beside a great river is judged by the small stream it drains to, so the floodplains of great rivers come out too narrow. Beside the Thames, wold's floodplain covered 62 % of the mapped river silt before floods were limited to channels that carry water (`checks/LIMITS.md`).

**Riverbank.** The smallest and largest widths are assumed. For a channel drawn as a line, we fit its direction locally and count the part of each pixel that falls inside the water and bank strips. Both strips end half a grid step beyond the last channel centre, measured along the line. This gives the correct area for a straight strip even when it is narrower than a pixel and runs diagonally. The fitted direction is approximate on bends and stepped lines. Mapped water over 200 m wide counts as lake or estuary and has no bank (assumed).

An earlier version of this rule lost up to 29 % of the water and bank area on narrow channels running at 45°. The table above still comes from `gb-68f4a91`, which was cut with the earlier rule. Its floodplain share, 9.01 %, is also from before floods were limited to channels that carry water. We have yet to cut Britain again with the corrected one.

**A habitat has an area but no position** (`GAP 6`). The store does not say where in the square it lies.

**Conditions fixed for each habitat** (table `habitat.CLASSES`):

| Habitat | Flood days a year | Scour, chance a year | Soil depth | Basis |
|---|---:|---:|---|---|
| riverbank | 2 | 0.003 | 1.5 m | below |
| floodplain | 2.2 | 0.002 | 1.5 m | days measured, below; scour and depth assumed |
| steep | 0 | 0.005 | by slope | assumed |
| other land | 0 | 0 | by slope | assumed |

- *Bank scour.* Janes et al. (2017, table 5) mapped how much of a channel's width is worn away each year: 0.0023 to 0.0091, as means of seven groups of English and Welsh rivers. Spread over a strip one channel wide on both banks, that is a yearly chance of 0.0012 to 0.0046 of losing the trees at a given spot. Our value is near the middle of that range. Where the strip is held at 5 or 30 m instead of one channel width, the true chance differs.
- *Bank flood days.* 29 rivers of England and Wales flow over their banks 0.6 % of the time, just over two days a year (Nixon 1959, p. 162; `GAP 7`).
- *Floodplain flood days.* The land beside a river floods when the river overtops its bank. Gauges cannot show how high a natural bank stood, because most are placed where the river stays in its bed. We therefore define the bank by the flood level that is passed in two years out of three. That is close to the average for natural rivers, though rivers fed by groundwater overtop their banks less often (Petit and Pauquet 1997). Flow stood above this level on 2.2 days a year at the median of 139 English gauges, and on 2.4 at another 89, so the floodplain is given 2.2 days (`checks/c3_7_flood_days.py`). Runs with weald also let the number of days vary from year to year, with the cube of the flow in October to March and the same mean. That power is fitted to the first 139 gauges and not tested on others (`experiments/floods_years.py`). The flow used is that of the stream beside the place. Trees are affected by these flood days, but the soil gets no water from them (`GAP 25`). Days when water is left standing in hollows are not counted (`GAP 23`).

**Five parts.** The ground that is not water, bank or floodplain is also divided into five equal parts, sorted by how fast they drain: slope divided by the distance to the nearest channel (rule `five parts of a square`). Only the peat of section 8.1 uses them, as an option.

![Habitats of a valley, from above and in section](figures/valley.png)

*Figure 4.2. The rules applied to 50 m pixels in Wensleydale, 8 km by 8 km. The cross-section follows the dashed line. A pixel is drawn as water if water fills half of it, and as riverbank if it holds any bank; the store keeps the true shares. The habitats were not checked on the ground. Contains OS data © Crown copyright and database right. Channels rest on HadUK-Grid (Met Office) and the British Geological Survey's 1:625,000 geology. Numbers along the line: `figures/valley.csv`.*

![Where three groups of habitats lie in Britain](figures/habitats.png)

*Figure 4.3. Share of each square kilometre, for squares that are at least half land, in the store used for this report. Water, 2 %, is left out. Contains OS data © Crown copyright and database right. Channels as in figure 4.2. Numbers: `figures/habitats.csv`.*

### 4.7 Rock, soil and lime

**Rock and loose deposits** come from the BGS map at 1:625,000. Its descriptions are sorted into 16 classes of rock and 13 of deposit by the first keyword that fits (rule `geology classes`). A square takes the commonest class of 25 points 200 m apart. Finer divisions, which describe how the ground carries water, are explained in chapter 5.

**Base status** says how limy the ground is, from 0, acid, to 1, chalk (rule `base status`). It is the average of the values for the rock and for the deposit over it, or the rock's value alone where no deposit is mapped. **It is a score, not a measurement.** The values are assumed, and taken over from landsim, the earlier model:

| Rock | | Loose deposit | |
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

with $D$ in m and $s$ the slope in degrees. The shape of the curve is landsim's, and no survey supports it. Banks and floodplains have 1.5 m whatever their slope.

**Texture**, the mix of sand, silt and clay, comes from the BGS parent material map, which gives one range for each square kilometre (rule `named soil textures`; `GAP 9`). The store keeps the first texture named and the coarsest. Chapter 5 says which of the two the engine uses.

### 4.8 Climate today

**The climate is one average year, 1981 to 2010, by month.** Mean temperature, rain and daily temperature range come from the Met Office's HadUK-Grid at 1 km. CHELSA 2.1 is used on the 9,389 squares of shore that HadUK-Grid leaves out, 811 of them at least half land. The whole of a square has one temperature, whatever the height within it. Potential evaporation is calculated in both ways, as above; where the Met Office's grids leave land out, their temperature, sunshine, humidity and wind are carried from the nearest squares.

**Sunshine** comes from CHELSA for every square. For Britain it is about 4 % higher than the Met Office's hours of sunshine imply, 9.83 against 9.47 MJ/m² a day, and the difference is largest in spring (`experiments/sunshine_check.yaml`).

**Coastal climate.** By default, coastal squares that HadUK-Grid leaves out take their climate from the next source. The option `wold cut --coast carried` instead extends HadUK-Grid's own temperature and rain out to them. We tested it by hiding 4,880 coastal cells of the development set. Compared with HadUK-Grid, the mean error in yearly rain fell from 149 to 30 mm, and in temperature from 0.36 to 0.06 K. This tests only how well the same gridded product can be reconstructed. Headlands and slivers of land farther from the grid's edge had no equivalent test (`experiments/coast_rain.yaml`).

### 4.9 Crossings and narrow places

The cutter can find where routes through the terrain converge, such as narrow valleys and river crossings. This is a measure of terrain and does not predict settlement or traffic. The methods supplement gives the rules and the tests.

<!-- supplement-only -->

**wold can find the places where routes across a piece of land are squeezed together.** This is meant for modelling the movement of animals or people. Nothing in the water or the trees uses it (rule `gates`).

1. One starting place is set in each square of 2 km. The cheapest route between every pair is found, over a map of what each pixel costs to cross.
2. The busiest places are closed off one at a time, each 500 m across. The one that adds most to the total cost of all routes is the first *gate*.
3. The *stretch* of a gate is the ground that 0.8 of its routes pass through one after the other.

All these numbers are assumed. **The result is not stable:** on coarser pixels or in a larger box it finds too few of the same gates (checks 6.11 and 6.12, chapter 10). No gate has been compared with a record of movement.

<!-- end-supplement-only -->

### 4.10 The store

**A store is a folder that contains its own description.** It holds the map fields as GeoTIFF files, with a manifest, a licence and a description card. The national store is 80 map files, 190 MB. Any program that reads GeoTIFF and JSON can use it. The format is `wold-tiles/2`, set out in `docs/tile-format.md`.

- *The manifest* holds every option used to make the store, the commit that made it, and the sha256 of every raw file and of every block. For each field it gives the unit, the sources, and whether it is a rule or a measurement. `wold recut` makes the store again from its manifest and lists any differences.
- *Missing data are never filled in silently.* A field with no source is marked `missing` and has no data. The national store has no depth to bedrock and no share of gleyed (waterlogged) soil.
- *Fields that come from an assumed rule* carry `confidence: prior`. They include soil depth, base status, the restored lakes and the five parts.
- *The same input gives the same store.* A test (`scripts/same.py`) cuts small pieces and compares every field. At commit c4efd11, the version scored in this report, stores, rivers and gates come out as recorded, so the code that made the store and the code of this report agree.

Making the national store took 14 minutes and 9 GB of memory on a laptop (829 s and 8.8 GB, from the log of that run).

## 5. Water

The engine was tried out on twelve single squares of 1 km, called the trial sites: Newark on the Trent, Wicken Fen, Holkham on the Norfolk coast, Thursley on Surrey sand, Knepp on Sussex clay, Bradfield in dry Suffolk, Martin Down on chalk, Carrifran, Glen Affric, Ennerdale, Moor House and Ingleborough. The tables below refer to them by name.

### 5.1 Height above the water

**This sets how far roots are from the water table.** On 50 m terrain the pixel that holds a small stream is mostly bank, so its height is not the height of the water. The water is therefore taken to lie one bank height below that pixel's ground, and heights are measured from there.

**Bank height**, $H$ in m above the water, is a line fitted to the River Habitat Survey, with $W$ the width of the channel in m (`experiments/bank_height.py`). The survey itself says that its dimensions are context for habitat surveys and should not be used for other purposes, so this is a rough guide:

$$H = 0.497\,W^{0.421}, \qquad W \ge 1$$

- *Data:* 2,703 surveys where both bank tops are the point at which the river spills out, and where people have changed the channel little. The line is fitted to 1,355 of them.
- *Test:* on the other 1,348, 70 to 89 % lie within a factor of 2, in every class of width.
- *Why not use a published formula:* Nixon's, with flow at a fifth of bankfull, puts only 21 % within a factor of 2 for channels under 3 m wide, and 83 % above 50 m.
- *What "water" means:* the level on the day of the survey. 92 % of the surveys were made between May and October, and the manual asks for low, clear water, so $H$ is probably too large if measured from mean flow.
- *No correction is made*, because the surveys cannot provide one. If the season controlled the water level, depth would increase with the flow expected for the month, with a slope near 0.4 (Leopold and Maddock 1953). Across 17,500 surveys the slope is 0.01 ± 0.01. At 452 sites surveyed more than once it is 0.07 ± 0.06.
- *The error is limited.* If the surveys were made at half the mean flow, $H$ would be 5 to 7 % too large; at a fifth of it, 14 to 20 % (`experiments/bank_level.py`, `GAP 1`).

**Other ground.** For a pixel at height $z$ whose water runs to a channel pixel at $z_c$, with pixel size $r$:

$$\text{height} = z - z_c + H\,\max(1 - W/r,\ 0)$$

Mapped water keeps the terrain's own height. The class limits in 4.6 use $z - z_c$.

**What this leaves out:** each habitat has one mean height, though its ground varies. One flat water table lies under all the habitats, where a real one rises under higher ground. The effect of this on the drought index is not known (`GAP 6`).

### 5.2 Canopy, rain and snow

**Leaves catch a share of the rain, and open ground needs less water than forest.** For crown cover $c$ from 0 to 1:

$$I = 0.3\,c\,P, \qquad D = \left[0.4 + 0.6\,c\right]\max(PET - I,\,0)$$

$I$ is the rain caught by leaves, which is lost at once, and $D$ is the water that plants could use. The 0.3 is ForClim's. The 0.4 is assumed, and weald uses the same value. The canopy has three levels: closed, with $c = 1$ (`off`); weald's crown cover with bare ground between the crowns (`bare`); and the same with grass between them, which draws as much water as a closed canopy but catches no rain (`on`). Runs with trees use `on`.

*What this leaves out:* the calculated amount caught can be more than the air could evaporate. At the four wettest places it is, by 280 to 335 mm a year (`experiments/water_budget.py`, `GAP 11`).

**Snow.** All precipitation falls as snow when the month's mean temperature is −1 °C or below, none at 3 °C or above, and a proportion in between (ForClim; Huber 2019). The engine uses this rule, `snow="month_mean"`. An option that applies the same limits to single days, `drawn_days`, failed its test (chapter 13), though the function `snow_share` uses it when called on its own.

The daily drift options move fresh snow from exposed open ground into sheltered hollows until the hollows fill. The share moved rises with height and local wind exposure. One option groups wet days into spells (`drifts_wet`). Moving up to 65% of fresh snow brought all three height bands within a quarter of observed days with snow on the development grid. We chose 70% after seeing the grid results. At 16 upland stations the median depth on snowy days fell to 4.5–5.2 cm against 7.3 cm measured. With the usual river model, the median error factor for winter flow relative to summer flow in the coldest 20 basins rose from 1.246 to 1.253–1.258. The option `drifts_drawn` lays rain on days by each place's own month, which is nearer to the gauges, but leaves snow lying on uplands for 12 to 13 days a year where 19 were seen and the earlier rule gives 14 to 16. Most of that loss comes from its stronger link between rain and mild winter days, which matches the gauges. Ten upland and two Highland stations have winter months in which every day of temperature, rain and snow was read. On those months alone, using the measured days did not bring the missing snow back: the uplands got 10.6 days a year where 15.6 were seen, against 12 to 14 with drawn days. Gauges miss some falling snow, which makes the run with measured days lean low, and the cause of the shortfall is not known (`experiments/drawn_days.yaml`). These options remain experimental (check 5.7, `experiments/snow_build.yaml`).

In the open, 3.51 mm melts for each degree-day above 0 °C, and 0.16 mm less for each tenth of canopy cover, as measured at 12 Finnish stations (Kuusisto 1980). Models fitted to Scottish snow surveys use 2 to 4.5 mm (Spencer 2016). Daily temperatures are assumed to vary around the month's mean by 2.7 °C, as winter days do in central England, so some snow still melts in a month that averages 0 °C.

ForClim's own melting rule, 0.5 mm above −1 °C on monthly means, is kept as an option. It was fitted to American snow on 1 April, and it kept snow in the Scottish hills a month too long: on one river of the eastern Highlands the model gave no more water in winter than in summer. With the present rule winter flow there is 2.4 times summer flow, close to what the gauge shows (`experiments/snow.yaml`).

### 5.3 Soil water

**One store** is ForClim's rule. It is used at level `simple` (once a month, or in four steps under weald's trees) and `fine` (in 20 steps):

$$E = \min\!\left(120\,\frac{W_s}{W_{max}},\ D\right), \qquad W_s \leftarrow \min(W_s + P - I - E,\ W_{max})$$

$W_s$ is water in the soil, $W_{max}$ the most it can hold, and $E$ what roots draw, in mm a month. Roots draw from what was held before the step's rain; the excess then drains. Source: Bugmann (1996, pp. 2060 to 2061). An automatic test checks that this agrees with weald's own copy to 1 part in 10¹².

**Two layers** (`detailed`, 20 steps) divide the store at a depth of 0.3 m. Rain fills the layers and drains through before roots draw. The top layer is asked for a share of the demand equal to its share of the roots. The lower layer is asked for whatever is still needed. Each layer gives all that is asked until it is half empty, then less, in proportion to what is left. For a layer of capacity $K$ holding $w$, asked for $d$:

$$w' = \begin{cases} w - d & \text{if } w - d \ge K/2 \\ w\,\dfrac{K/2}{K/2 + d} & \text{otherwise} \end{cases}$$

The layer thickness, the half and the order of drawing are assumed. The share of roots above depth $z$ cm is $1 - 0.966^{z}$ (Jackson et al. 1996, table 1, temperate deciduous forest).

**How much water a soil holds** for plants is its available water capacity (AWC). The default is 150 mm for each metre of depth (assumed). Most runs in chapter 11 instead use measured values for each texture (Agricultural Land Classification JP069, 2025, table 14), at moderate structure and without stones (`GAP 5`).

**Soil depth** is assumed: 1.5 m on the flat and less on slopes (section 4.7, `GAP 8`).

**Drought index**, passed to weald: the water roots drew divided by the water plants could have used, over months of 5.5 °C or more. It is adapted from Bugmann (1996, eq. 6), who gives the shortfall instead of the share met, and covers the whole year. weald stops a tree's growth when the index falls to a limit set for its species: 0.75 for oak and ash, 0.92 for alder.

**Water drawn from rock and deep soil** is an option. With `deep=True`, roots on bare chalk may draw on water held in the rock, using measured storage. `deep="low"` and `deep="high"` do the same for clay and sand, using the lower and upper limits in `DEEP_ENDS`, with separate capacities under crowns and grass. Let $w$ be the water held in this deep store, $W_*$ the level above which supply is full, and $i$ and $d$ the rates of inflow and demand. Roots draw $d$ above $W_*$, and $d\,w/W_*$ below it. The equations for this store are solved exactly for steady rates within a step, and any overflow goes to drainage. Other processes can still depend on the number of steps.

`thin=True`, another option, sets soil depth on bare chalk and limestone from mapped depth classes and slope. It needs a store with the field `depth_class`. In the chalk runs we tried, soil depth had little effect on drought when the rock store was on. Limestone has no measured rock store, so drought there can be exaggerated. With the deep store, errors in yearly flow were smaller at nine chalk gauges of the development set. These checks cover selected ground only, and may not hold for other rocks and regions (`experiments/deep_store.yaml`, `GAP 31`).

### 5.4 Water table

#### The basic rule

**Each cell has one groundwater store, drained by its stream.** The store empties at a rate proportional to what it holds, with a time constant of 45 days. With $S$ the water held above stream level in mm, and $G$ the net gain from all habitats:

$$\frac{dS}{dt} = G - \frac{S}{45\ \text{days}}, \qquad \text{level} = \frac{S}{1000\,S_y}$$

$S_y$ is specific yield, the share of the ground's volume that drains (Johnson 1967, table 29). The 45 days is from Brutsaert (2008), who gives 45 ± 15. Each step is solved exactly.

**The water table has an upper limit**, reached when the whole cell would be saturated: $S \le 1000\,S_y \sum_h a_h z_h$, with $a_h$ a habitat's share of the land and $z_h$ its height above the stream. Any further water goes to the stream in the same step. The limit uses the mean height, so low ground can be under water while the water table is still below the limit.

**The water table can also fall below the stream. The stream then feeds the ground, without limit in the basic rule.** At Wicken Fen the ground takes more from the stream than it returns in 92 % of 76 recorded years, by 111 mm a year on average under closed forest. At Newark this happens in 82 % of years, with 42 mm, and on the coast in 68 %, with 46 mm (`experiments/water_budget.py`).

#### Limiting what the stream can supply

A real stream cannot give more water than it carries. The water table has five named levels of detail. Two are simple: `off`, and `simple`, which is the basic rule above. The other three treat the river in more detail:

- `river`: the riverbank follows the river's own level, and the stream supplies whatever is asked.
- `limited`: the same, but the stream supplies no more than it carries that month.
- `lent`: the stream again supplies no more than it carries, but the riverbank has no level of its own and draws on the shared water table. The name means that the ground can only borrow water that the stream really has.

A fourth case is a map run with the option `shore`. It works like `limited`, except that water from the stream can reach the whole square.

| Level | Where it is used | What the stream supplies | Riverbank follows the river's level | Water table kept at or above sea level near the coast |
|---|---|---|---|---|
| `river` | single places | all that is asked | yes | yes |
| `limited` | single places, with trees | what it carries that month, to the share of the land it reaches; the bank takes first | yes | yes |
| `limited`, by `shore` | maps of today's ground with river lines, since 26 December 2026 | what it carries that month, after the squares upstream have taken theirs, to the whole square; the bank takes first | yes | yes |
| `lent` | **other maps, and so every national run in this report** | what it carries that month, after the squares upstream have taken theirs, to the whole square | **no** | **no** |

**What `lent` means for the national runs.** The riverbank is watered from the shared water table like other ground, a stream reaches all of its square, and the water table near the coast can fall below sea level. Section 5.4.1 measures how much these simplifications matter.

There is one exception. In runs that include peat grown through time (8.1), some squares have rivers held up by the sea. These take water without limit, and their floodplain exchanges water with the river at the river's level. In a run of today's ground no square is treated this way.

Since 26 December 2026, `shore` is on by default for runs of today's ground that are given the river lines. Runs made before then do not use it unless they say so.

**On a map, water is passed downstream.** Squares are calculated from the hills to the sea, month by month. The water that reaches a square, less what it took, plus what it gave, goes to the next square downstream, which is set by the largest stream in each square. Over 15 recorded years this cuts what the Fens take from their rivers in summer from 11.5 to 1.7 m³/s, and changes nothing in Wales or the Highlands (`experiments/river_pass.py`). There is no travel time in days, and a river is one square wide (`GAP 27`).

That run, and all runs with trees quoted in this report, used an earlier file of river lines, `britain-280331b6`. It has the same rivers and differs only in their monthly flows. Such a run uses those flows only for rivers that enter over the edge of its box. On a box that cuts the four great rivers of the Fens, the two files gave summer water levels within 0.0002 m of each other (`experiments/fens_networks.yaml`).

At single places in level `limited`, the stream's supply fades with distance $x$ from it as $e^{-x/L}$. Here $L = \sqrt{K_s D t / S_y}$ is 25 to 60 m, for assumed $D = 5$ m and $t$ = half a year (`GAP 2`).

The flow a stream carries varies with the year's weather, by the same proportion as in the country as a whole. In the driest month in twenty it is 0.20 of the mean, where 36 gauges have 0.16 to 0.19 (`experiments/dry_months.py`).

#### Near the sea

**Near the coast the water table cannot fall below mean sea level** (`sea_floor`), at levels `river` and `limited`. Mean sea level is taken as 0 m on the Ordnance Datum, and the sea supplies whatever water that needs. The tide is assumed to reach squares that hold tidal water, and squares whose ground is on average below the sea, as if there were no walls or pumps. That is 8.8 % of the squares with land (`experiments/sea_squares.py`). At Holkham, under grass, the summer water table then lies 2.55 m down on average and never more than 2.86; without this rule, 4.07 and 5.44 (`experiments/sea_level.py`). Salt, the daily tide and floods from the sea are left out.

#### How the ground carries water

**How fast water moves through rock and loose deposits** (rule `measured flows of the ground`). Rocks are sorted into 27 types and loose deposits into 15, finer than the classes of 4.7. Each has a rate taken from tests. For rock this is the transmissivity $T$: how much water passes sideways through each metre of width, in m² a day. For loose deposits $T = K\,D$, with $K$ the conductivity in m a day and $D$ the thickness that is wet: 10 m (assumed), or 2 m for peat, hillwash and brickearth. Where tests give a separate rate for water moving *down*, that is recorded separately.

| Ground | $T$ of rock, or $K$ of loose deposit | Source |
|---|---:|---|
| Permo-Triassic sandstone | 206 | Allen et al. 1997, 763 sites |
| Old Red Sandstone, Scotland; Wales | 61; 14 | Graham et al. 2009; Jones et al. 2000 |
| Millstone Grit; older hard rock | 26; 19 | Jones et al. 2000 |
| Mercia Mudstone | 0.1 | Hobbs et al. 2002 |
| London Clay and the other soft clays | 0.003 | Dixon et al. 2018; Chandler et al. 1990 |
| glacial sand and gravel; river terrace, assumed the same as glacial | 3.4 | MacDonald et al. 2012, 8 sites |
| till, sandy; clayey | 0.027; 0.0025 | MacDonald et al. 2012, 13 sites; Klinck et al. and Wealthall et al. |
| chalk, limestone; other sandstone; river mud, peat | 100; 20; 1 and 0.5 | assumed |

Most rock values are medians from pumped boreholes. Boreholes are drilled where water is expected, so these values are probably too high. The Scottish values for loose deposits come from one county, Moray. **Runs of today's water do not use this rule.** Peat grown through time does (8.1), to find ground that drains too slowly for its rain. An optional map of ground held up by its subsoil also uses it. The two are different questions, and give different answers on 46 % of squares (`three_tights.yaml`).

**Water rising from below.** Water can rise from the water table to the bottom of the soil, $z$ m above it, at no more than this rate (Gardner 1958):

$$q = K_s \left(\frac{\pi/n}{\sin(\pi/n)}\,\frac{h_b}{z}\right)^{n}, \qquad n = 2 + 3\lambda, \quad q \le K_s$$

$K_s$ is saturated conductivity, $h_b$ bubbling pressure and $\lambda$ the pore-size index, by texture (Rawls et al. 1983, whose printed conductivity is half the full one and is doubled here; Rawls et al. 1992, secondhand, as Landlab tabulates it). In silt loam that is 8 mm a day over 1 m and 1.3 over 2 m; in clay, 2.5 and 0.4 (`experiments/height_need.py`). Rising water only meets demand that the soil could not. It never refills the soil (`GAP 10`).

The parent material map names several textures for a square (section 4.7). The engine uses the first, or the coarsest where yearly rain is over 800 mm. Where none is named, and on ground laid down by a river, it chooses one from the rock and loose deposit (`GAP 9`). This puts 74 % of measured topsoils in the right one of three groups. Using the rock and deposit alone gets 33 % right, and always saying "sandy" gets 79 % (check 4.2).

#### Floodplains, fens and riverbanks

**Water held in floodplain soil** (`held_floodplain`). Water-level tubes at five floodplains (House et al. 2016; Stutter et al. 2026) show summer water 0.2 to 0.4 m below the ground at two of them. At the other three most tubes stood dry in summer, so the water there was at least 0.8 to 0.95 m down, and how much deeper is not known. A water table that falls to the level of the stream would put it 1.7 to 3.4 m down (`experiments/floodplain_level.yaml`). So the model gives floodplain soil a watertight layer at its base, and water held above it can leave only sideways. It does so in a time of $4 S_y L^2 / (\pi^2 K D)$, where $L$ is half the floodplain's width along one kilometre of river and $D$ the soil's depth (the assumption of Dupuit and Forchheimer). $S_y$ and $K$ are those of the soil's texture, so no number is fitted.

The support for this rule is weaker than we first reported. At two floodplains not used in choosing it, the mean error was 0.36 m, against 2.0 m where the soil drains to the water table. But that took dry tubes as if they showed the depth of the water. If a dry tube counts only against water nearer the ground than its foot, the errors there are 0.42 and 0.49 m, which hardly tells the two apart. Over all five sites, the errors are 0.40 m with the rule and 0.85 m without it in summer, and 0.59 and 1.18 m in winter. The winter result holds whichever site is left out. The summer result can depend on one site, so summer cannot decide. This way of counting favours deeper water, since a dry tube can never show that water is too deep. The rule is also a poor guide to depth: water at 0.5 m all year, everywhere, would be nearer in both seasons (0.32 and 0.29 m). With the rule, winters are too wet at three of the five, by about 0.4 to 0.8 m, and at one of these perhaps by more (`experiments/dry_tubes.yaml`). wold's figures are for floodplain squares near four of the sites, whose own coordinates are not published.

**Fen.** Mapped peat where rain does not exceed evaporation is treated as fen. On its floodplain and valley floor, with or without trees, the soil has a completely watertight layer at its base. The peat holds 0.33 of its volume for plants (JP069, table 14) and releases 0.12 when it drains (West Sedgemoor on the Somerset Levels, 0.10 to 0.14, Gilman et al. 1990, secondhand). While the peat is not full, the stream gives it up to 10 mm a month (Catfield Fen, Gilvear et al. 1997), but never more than it carries. Water above the surface runs off.

The 10 mm comes from one site and is provisional. With grass, the summer level at Wicken is right to 0.05 m and the winter level is 0.33 m too deep (`experiments/wicken.yaml`). These rules give the right depth of water where there is a floodplain or fen, but do not say which ground is one. In England, on development squares and 50 m pixels, land that the floodplain rule keeps wet holds mapped fen off peat at 3.0 times the rate of other land. Simply taking the same area of the lowest ground gives 3.2 times (`experiments/seepage.yaml`).

**Water under the riverbank** (levels `river` and `limited`). Under the riverbank the water stands at the river's level, whatever the shared water table does. The bank draws from the river and drains to it. By default the river does not rise or fall with the season, but a monthly level can be supplied. Seven banks were tested without trees, using a monthly level calculated from runoff. Six stay fully supplied. At Newark, where the bank is 2.9 m high, a third of years become too dry for alder. Summer flow in that test comes from one 45-day store with no deep groundwater, so summer levels are probably too low (`experiments/river_stage.py`, `GAP 7`).

#### 5.4.1 What the national runs leave out, and how much it matters

The national runs use the level `lent`, which lacks three rules: the riverbank does not follow the river's level, the water table near the coast is not held at sea level, and the stream reaches the whole square instead of only the land near it.

**In runs of today's ground**, with no peat grown and no change of sea level, we added the three rules one after another, in the order of the table. The test covered 9,587 squares in five boxes with coast and large rivers: the Wash, the Humber, Somerset, Lancashire and the Broads. It used ten recorded years, crown cover of 0.9 and today's peat (`experiments/map_shore.py`). The table gives the change in mean depth to water, in m. A minus sign means that the water is nearer the surface.

| Rule added | Ground | Summer | Winter | Squares that moved over 0.1 m in summer, with all rules added so far |
|---|---|---:|---:|---:|
| Riverbank follows the river's level | bank, away from the tide | -0.43 | -0.31 | 51 % |
| | bank, tidal squares | -0.14 | +0.01 | 36 % |
| Water table kept at or above sea level | floodplain, tidal squares | -0.38 | -0.43 | 36 % |
| | valley floor, tidal squares | -0.91 | -1.04 | 51 % |
| | lower slope, tidal squares | -0.15 | -0.19 | 22 % |
| Stream reaches only nearby land | floodplain, away from the tide | +0.08 | +0.12 | 30 % |
| | valley floor, away from the tide | +0.05 | +0.08 | 13 % |

Other ground moves by 0.02 m or less. So, judged by the model's own fuller rules, such runs put the water too deep under tidal ground and under riverbanks. The drought index moves by 0.04 on banks and 0.02 on tidal valley floors. The tide reaches 21,178 squares, 8.8 % of those with land, and they hold a tenth of all floodplain and valley floor. Banks lie in 152,680 squares and are 0.7 % of the land.

**In runs through time**, the sea already feeds the squares whose rivers it holds up, so the same rules change little:

- *Sea level.* In the last century this rule raises summer water on tidal valley floors by 0.16 m, and on floodplain not at all. 6,000 years ago it changes nothing.
- *River level, away from the tide.* Banks become a little wetter in summer, with water 0.03 to 0.08 m nearer the surface, and drier in winter, with water 0.01 to 0.12 m further from it. Their drought index falls by 0.03, because a bank that can draw only on its river runs short in dry summers.
- *River level, on tidal banks.* The winter fall is 0.11 m in the last century and 0.61 m 6,000 years ago, the largest change of all.

For past dates this test moved the sea by the change in high water, not in mean sea level. The two differ by up to 0.7 m in the Wash 6,000 years ago. The effect on trees was not tried (`GAP 28`).

#### Wetness

**Wetness** is the share of roots below the water: $0.966^{100 z}$, where $z$ is here the depth of the water in m. weald uses it as a measure of waterlogging. In wold, waterlogged roots still draw water at the full rate.

### 5.5 Slope wetness (published tiles only)

The published tiles also carry a wetness value based on the slope and the land above it. weald uses it when it reads the tiles without running wold's engine:

$$w = \min\!\left(\frac{R\,a}{T \tan s},\ 1\right)$$

$R$ is runoff, $a$ the area drained per metre of contour, $T$ transmissivity and $s$ the slope. The formula is adapted from O'Loughlin (1986) and Montgomery and Dietrich (1994). The latter use the sine of the slope, where O'Loughlin and this report use the gradient; at 20° that makes the result 6 % less. $T$ is assumed: 5 to 100 m² a day by rock. Trust the pattern, not the level. The engine does not use this value.

## 6. Weather and storms

### 6.1 Recorded years

**How a year of weather is made.** Each simulated year takes a real recorded year and applies its departures from normal to the average climate. Let $x_{ym}$ be the record in year $y$, month $m$, and $\hat x_{ym}$ its straight-line trend. Then

$$T = \bar T_m + (x_{ym} - \hat x_{ym}), \qquad P = \bar P_m \, \frac{x_{ym}/\hat x_{ym}}{\langle x_m/\hat x_m \rangle},$$

Temperature uses the first formula and rain the second; evaporation is treated in the same way as rain. $\bar T_m$ and $\bar P_m$ are the average climate described above. The departures average to zero, so the variation does not shift the mean. The twelve months of a year stay together. Years are drawn in runs of five that follow each other in the record, so that cold years come in groups as they do in the long English series. Every run of years is used once before any is used again.

**Two spans of record are used.** Single places draw from the 76 years 1950 to 2025. Runs over maps (`Dealt`, for `MapGround`) draw from 40, 1971 to 2010, the years for which the Met Office's grid has every field that evaporation needs. So trees on a map, today's or through time, never experience the summers of 1959, 2018 or 2022. The effect of the shorter span on trees has not been measured (`GAP 16`).

**Rain varies from year to year as much as gauges show.** At seven British stations kept back for testing, the spread between years in the grid's half-year rain is 0.97 to 0.99 of the gauge's. For TerraClimate, another data set, it is 0.80 to 0.87 (`experiments/rain_grid.py`). These gauges are probably among those that the grid is made from.

**Days within a month are an option.** `wold.drawn_days` draws the temperature and rain of each day and keeps each month's mean and total. A hidden run of wetness is cut at a level set by the month's rain. So wetter months have more wet days, as gauges show on hills and low ground alike, and the heaviest rain falls within wet spells. Scored on 42 stations of mostly low ground that set none of its numbers, it misses the longest dry spell in two months by 1.3 to 1.6 days, where the earlier rule missed by 2.4 to 2.6, and the wettest day by 3.0 to 3.6 mm, where that missed by 4.1 to 5.1. Real days borrowed from another station are a little nearer in most measures. Stations held back have not been read (`experiments/drawn_days.yaml`).

*What this leaves out:* there are never years worse than those on record, and dry years do not come in groups more than chance would give (`GAP 16`). The departures of evaporation are of the Penman-Monteith kind, so a run that asks for Thornthwaite's mean, and peat grown through time, mix two kinds (`GAP 12`).

### 6.2 The year's strongest gust

**One storm a year strikes the whole map.** The model uses the strongest 3-second gust of the year, at 10 m above open ground. The gust that a place can expect once in 50 years is

$$G_{50} = 1.52 \times 1.04\; v(x, y)\,\frac{1 + g + 0.566}{1 + 0.566}$$

- $v$ is the 50-year, 10-minute mean wind at sea level from the UK wind map: 21.5 m/s around Oxford and 30 in Shetland. We read it by eye at the corners of the 100 km grid (SCI P394, figure 5.1).
- 1.52 turns that mean into a gust over open country (EN 1991-1-4).
- 1.04 adjusts the map to agree with ERA5, a global weather reconstruction, after ERA5 was itself corrected using German stations.
- $g$ is how much faster the mean wind blows because of the shape of the ground, for each habitat in a cell. By default it is zero on flat land and in valleys, and at most 1.2.
- 0.566 is the part of a gust that comes from turbulence, which a hill does not increase.

Each year one number $p$ is drawn, evenly from 0 to 1, for all places at once:

$$G = G_{50}\left[1 + 0.075\,\big(y(p) - y(0.98)\big)\right], \qquad y(p) = -\ln(-\ln p)$$

The 0.075 is fitted to the curves of three stations in Forestry Commission Bulletin 114, figure 2.12, read by eye. They give 0.071 to 0.080.

**Height above the sea has no effect by itself.** What counts is standing above the surrounding land. The building code's rule adds 0.1 % more wind for each metre of altitude. Compared with pairs of German hill and lowland stations, it gives 28 % too much wind above 700 m. Using only the shape of the hill, with nothing fitted, is right on average and typically 11 % out on 14 hills kept back for testing (`experiments/hill_pairs.yaml`). The building code's rule is kept as an option.

**The wind over low ground is the weak part.** The curves for Larkhill, Eskdalemuir and Tiree, read by eye from an older figure, are 10 to 13 % windier than the model (`checks/c5_4_low_gusts.py`). The building code's rule comes closer at the two inland ones.

Fourteen Dutch and Irish stations by the sea agree with ERA5: they give 0.98 to 1.00 of its value (`experiments/sea_wind.yaml`). On the outer Atlantic coast two of four stations are 8 to 10 % windier than ERA5, so runs there should also be made with the wind 10 % higher.

**Gusts differ less across Britain than the wind map says.** At 66 lowland stations used for development, the 50-year gust rises from the calm south-east to the windy north-west only 0.67 times as fast as the wind map, measured on logarithms. Pooled across all 66 stations the 50-year hourly mean wind rises 1.04 times as fast. Coastal exposure is a plausible partial explanation for that split, because northern stations sit mostly on smoother coasts where mean winds are faster relative to gusts. Controlling for distance to the sea lowers the 50-year hourly-mean slope to 0.75 and narrows the extreme gust-over-mean difference from −0.37 to −0.18 (whose 90 % interval crosses zero). Among the 31 coastal stations within five kilometres of the sea both gusts and hourly means rise 0.53 times as fast as the map, though a gap of −0.36 remains among the 13 coastal stations on the 1981 to 2010 panel. Thus the map appears to overstate the regional contrast of gusts, and likely of mean winds too once coastal exposure is separated, without settling the cause. An option flattens that contrast by holding the added turbulence fixed at the level of a place with a map wind of 24 m/s. With the overall wind level estimated from stations in other parts of Britain, the option lowers the typical error at 50 years from 9.7 % to 8.8 %. It is off by default and has not been tested on the stations held back (`experiments/midas_gusts.yaml`).

*What this leaves out:*
- Shelter behind hills and the direction of each storm (`GAP 21`). By default a deep glen gets the wind of flat land. One option lets surrounding hills slow the wind. Another replaces the 4 % increase everywhere with up to 10 % near the sea and none from 100 km inland.
- Any link between a year's storm and its rain.
- The size of a storm (`GAP 22`). A single draw suits a map some tens of kilometres across, not all of Britain.

## 7. Soil acidity and nitrogen

### 7.1 Soil acidity (run separately)

**The model keeps an account of bases, and pH follows from it.** Bases are the calcium, magnesium and similar elements that make soil less acid. Each year, in each of two layers (the top 0.2 m, and below):

$$B_{t+1} = B_t + \text{litter} + \text{air} + \text{weathering} + \text{dissolved carbonate} - \text{uptake} - q\,[BC]$$

$B$ is exchangeable bases (eq/m²), $q$ drainage (m a year) and $[BC]$ the concentration of bases in the draining water (eq/m³). Three further relations are needed, all from the VSD model (Posch et al. 2003):

- *Exchange* (Gapon), $E_B$ being the share of exchange sites (the cation exchange capacity, CEC) held by bases:
$$E_B = \frac{1}{1 + \left(K_H[H] + K_{Al}[Al]^{1/3}\right)/\sqrt{[BC]_{mol}}}, \qquad [BC]_{mol} = \frac{[BC]}{2000}$$
  Here $[H]$, $[Al]$ and $[BC]_{mol}$ are in mol/l. The 2000 turns eq/m³ into mol/l for bases of charge two. The two constants are Gapon's, by soil group.
- *Charge:* $[BC] = [HCO_3^-] + [\text{organic anions}] - [H^+] - 3\,[Al^{3+}]$, all but aluminium in eq/m³ and aluminium in mol/m³, so that three charges go with each, plus bases that balance sea salt and strong acids.
- *Aluminium* as a power of $[H^+]$, by soil group.

The program finds the pH at which the bases held, drained and taken up all balance. **What we added to VSD:** a second layer, litter and uptake by plants, carbonate, and calcite as an upper limit to pH.

**Organic acids** follow Oliver et al. (1983; Mapping Manual 2004, eq. 5.47). An alternative formula (Santore) carries a tenth of the charge at pH 4. We chose Oliver's because it fits soil water from two Scottish podzols. That is a choice based on two sites, not a validation.

*What this leaves out:* podzol formation, humus build-up, nitrogen, and any effect on the trees. The carbonic acid constant is fixed at 8 °C, while calcite's follows the site's temperature (`GAP 13`).

**Nitrogen is a fixed table, not a process.** For ground that has never been farmed, wold gives a low, middle and high supply of nitrogen (kg N/ha a year) for each kind of ground (`params.NITROGEN`). *This table is mostly guesswork.* The middle values are 60 on sand, 80 on chalk and till, 90 on limestone, clay and hard rock, 120 on river-laid ground, 85 in fen and 10 on bog.

Only the values for sand and hard rock are based on measurements from two or more woods, all of them abroad or read at second hand. On a bog the 10 is an assumption that matters to trees. Off bogs the engine passes no nitrogen figure to the trees at all; a tree model has to be told to use the table. Nitrogen from polluted air is not added (`GAP 24`).

## 8. Through time

### 8.1 Growing peat (runs through time)

Peat is dead plant matter that builds up because it rots slowly in wet ground. This section explains how wold grows it, century by century, then compares the result with today's peat maps and with dated peat. In short: wold places today's bogs no better than a simple rainfall rule does, and it cannot say when a bog began.

#### How the ground changes

**The ground can change during a run.** The engine holds the area, soil depth, height, texture and distance to a channel of each piece of ground, and which of it is bog (`Engine.ground`). `reshape` changes these between steps. Each habitat keeps its water. Water that the new ground cannot hold runs off, and is counted as runoff.

**The ground is updated once a century,** using 20 years of water calculated in 20 steps a month. The amount of litter is averaged over those years, not the depth of the water. This matters because the amount of litter that survives falls so quickly with depth to water that wet years supply most of it. Compared with updating the ground every ten years, 99.4 % of squares agree on whether they are bog, and nine depths in ten are within 1.9 % (`experiments/peat_nation.yaml`).

#### How peat grows and rots

**Growth.** Bog plants grow $60.06\,T^{1.134}$ g/m² a year, with $T$ the mean temperature in °C. This is adapted from a fit at Moor House by Swinnen et al. (2019, eq. 7). We left out their term for how wet the ground is.

**Litter decay.** The more a batch of litter has rotted, the slower it rots: $dm/dt = -k\,m^2/m_0$, with $m$ what is left of the original $m_0$. For bog plants $k$ is 0.22 a year. That is our average from Frolking et al. (2010, table 1), with 0.55 of the litter from moss, at 0.09, and 0.45 from other plants, at 0.37. For the sedges of fens it is 0.57 (the same table). Part of the litter is roots, laid down through the depth they reach: 0.80 of the growth of sedges, and 0.28 of a bog's.

**From loose upper peat to old peat below.** Peat has a loose upper layer (acrotelm) and an older, denser layer beneath it (catotelm). How much litter survives to reach the lower layer depends on how long it lay above the water, with fresh litter at 50 kg/m³. Under the water litter continues to rot at 0.3 of the full rate, and the rate falls to about a third (1/e) for each further 0.3 m of depth.

**Old peat** rots at $10^{-4}$ a year in water (Clymo 1984) and at 2.15 % a year where it is dry (Swinnen et al. 2019). *These two rates do not belong together.* Swinnen and others fitted the 2.15 % together with a rate of 0.24 % a year in water, 24 times faster than Clymo's. Combining the two is our own choice, and it lets bogs grow deeper than either paper's own rates would.

All rates are for 10 °C, change with temperature as in Swinnen et al., and stop where the year's mean is under −4 °C. Peat weighs 128 kg/m³, the average of the 35 samples used (Swinnen et al. 2019), with a scatter of 63.

*A known error in the runs shown here.* When calculating how a mound of water drains on watertight ground and peat, they used half the distance from the stream to the divide. The code now uses the full distance, which slows this part of drainage fourfold at the same water level. The scores below come from the runs before that correction.

#### Where a bog can start

**Start.** A square begins as 0.5 m of mineral soil (Swinnen et al. assume this too) with no peat. Its texture is that of the rock or loose deposit. Some ground drains too slowly for its rain: what lies beneath can carry away less water than rain leaves over after evaporation (section 5.4 gives the rates). There the soil is given a watertight layer at its base, and water stands on it. A square counts as bog once it has 0.1 m of peat.

**Drainage and erosion.** Bogs drain down their slope as well as to the stream. Peat can also wash off them, at 3 t/km² a year in the runs shown here. That is a round number based on six catchments with intact vegetation, which lose 1.1 to 5.5, with a median of 3.35 (Li et al. 2018; Pawson et al. 2008). Worn or ploughed bogs in the same tables lose 10 to 110.

**Fens and the sea.** The sea's level and tides, given for each thousand years (Scourse et al. 2024), hold up the rivers that reach it. River beds are assumed to be as they are today. A freshwater river meets the sea halfway between mean sea level and high water of spring tides. A floodplain exchanges water with its river in both directions. Where the river stands higher than the ground, sedges and reeds lay down peat under up to two metres of water. Silt also fills the ground, at up to 5 mm a year near the river mouth and less upstream, falling to about a third (1/e) for each 25 km from the mouth. Peat that stands one metre above its river is fed by rain alone, as a bog.

#### The climate used

Each month's change since a past date comes from a climate model. It is applied to today's averages, using the measured change from 1901–1930 to 1981–2010, with straight lines between dates. Wet and dry months are drawn at random on top. The default is the output of the climate model HadCM3 at every thousand years (Beyer et al. 2020). Other reconstructions of past climate exist. The one most often used, TraCE-21ka, has known faults.

Seven of HadCM3's thirteen dates carry a correction borrowed from other dates, so we also run the climate without those seven. With all of them there is a hot, dry climate 7,000 years ago, a cool, wet one 11,000 years ago, and a wet summer in the south-east of England 9,000 years ago. At that last date, rain on Breckland from May to September falls 119 mm short of evaporation, and 255 mm short without the seven dates (`experiments/finer_air.yaml`). These hot, cool and wet periods come from the climate model and its corrections, so they should not be described as real events.

#### Where bogs are today

wold was run over all of Britain at 1 km, from bare ground. By today it grows bog on 29.6 % of squares, with a median depth of 1.56 m, and 0.98 m on hills.

We compared this with the mapped peat of 94,235 squares that took no part in making these rules, though the separate bog rule for present-day runs had been scored on them. We also compared it with a simple rule: pick the same number of squares, taking those where rain most exceeds evaporation ("the wettest squares"). landsim, the earlier landscape model, is included, and the last three rows compare equal areas. The two scores are:

- *Mapped peat found:* the share of mapped peat that the method calls bog (recall).
- *Correct:* the share of the squares called bog that are mapped as peat (precision).

The last column gives one method's lead over the other in percentage points correct, with the range that holds nine times in ten when blocks of 50 km are drawn again at random.

| Method, on the squares kept back | Mapped peat found | Correct | Lead (90 % range) |
|---|---|---|---|
| wold | 70.9 % | 45.5 % | |
| the same number of the wettest squares | 73.3 % | 47.1 % | wold −1.6 (−4.9 to +1.5), a tie |
| wold, reduced to landsim's number of squares | 69.5 % | 46.0 % | |
| landsim | 62.7 % | 41.5 % | wold +4.5 (+1.2 to +8.4) |
| the wettest squares, reduced to landsim's number | 72.1 % | 47.7 % | over landsim +6.2 (+2.9 to +10.0) |

"Take the wettest squares" locates today's bogs as well as 11,700 years of simulated peat does. What the simulation adds is depth, age and spread, and each of these needs its own evidence (`experiments/peat_look.py`).

![Bog through time, by the usual rules](figures/bogs-through-time.png)

*Figure 8.1. Bog grown from bare ground by the standard rules, all Britain, on Beyer's climate (CC BY 4.0). It is no better than rainfall at saying where bogs are, and it spreads too early: a picture of what the model does, not of what happened. Numbers: `figures/bogs-through-time.csv`.*

#### How early bogs spread

The seven borrowed climate dates hardly affect which squares are bog today: without them 98 squares in 100 are the same, and the median depth moves by 0.1 m. They do affect how far bog had spread before 7,000 years ago, so for that period a range should be given (`experiments/peat_sample.py`). The table covers 7,971 squares, in runs where no peat washes off.

| Share of squares that are bog | HadCM3 | HadCM3 without the seven dates |
|---|---|---|
| 11,000 years ago | 17.4 % | 16.5 % |
| 9,000 | 27.5 % | 23.0 % |
| 7,000 | 28.8 % | 25.0 % |
| 5,000 | 29.2 % | 28.5 % |
| today | 30.5 % | 29.2 % |

![Share of squares that are bog, by three sets of rules](figures/bog-spread.png)

*Figure 8.2. The share of Britain that is bog depends on the rules more than on the climate. Lines and points are of the same 7,971 squares. Numbers: `figures/bog-spread.csv`.*

#### When bogs began, compared with dated peat

**Dates from anywhere in the peat.** We used the oldest radiocarbon dates of 208 British peats in the development set. A date proves that peat existed by then, so it can show that the model starts a bog too late. It cannot show that the model starts one too early, because most samples are not from the base of the peat. Where wold has peat today, it already has it by the date at 93 % of these places under HadCM3, and at 92 % without the seven dates (dates from Payne et al. 2016, calibrated by Reimer et al. 2020) (`experiments/peat_dates.py`).

**Dates from the base of the peat** show that wold cannot tell when a bog began. We used 27 dated bases in 14 places, all in the development set and all looked at before. wold's start dates are wrong by 5,130 years on average, and at the median place they are 4,400 years too early. Giving every bog in Britain the same age is wrong by only 2,030 years (`experiments/bog_mark.py`, output in `bog_mark_time.txt`).

wold also cannot tell which of the dated places already had peat, compared with ground 10 to 50 km away. It does no better than chance, and no better than picking the rainiest squares (`bog_mark_place.txt`). We tried three changes: soils that clog with age, water that drains to the nearest channel, and squares divided into five parts. All of them fail the same test. They start bogs 1,200 to 2,300 years too late at the median place, because many places never get a bog.

**What can fairly be asked at this scale.** No model at 1 km could give the date of a single bog. In the development set, two cores from the same bog differ by a median of 2,300 years, and two bogs in different places by 2,650 (`experiments/bog_dates_apart.py`). What can be asked is the share of bogs that had begun by each date. By 6,000 years ago wold has 79 % begun, where 43 % of the dated places in the development set had.

#### Later experiments on when bogs begin

These options are all off by default, and were tried only on the development set (`experiments/bog_starts.yaml`). Each result below comes from three runs with different random seeds, unless it says otherwise.

*Starting point.* Soils clog exponentially with age. All 14 dated places get a bog in only two of the three runs, and the median start is 2,703 to 3,458 BP.

*Two changes together.* First, young soil drains quickly and then slows gradually toward the rate of old soil. Second, a bog can spread from the slowest-draining fifth of a square to the next. With both, all 14 places get a bog in all three runs, and the median start moves to 5,000 to 5,325 BP. The share of bogs begun by each millennium comes closer to the observed share, but we do not yet know whether the right bogs begin first.

*A stricter version of spreading.* In that experiment the model topped the spreading bog up to 10 cm of peat whenever it fell below that depth. A stricter version supplies the peat only once, when the bog first arrives. If the bog crosses to the next fifth partway through a century, only the rest of that century is passed on. The results still hold:

- All 14 places get a bog in all three runs.
- The share of bogs begun by each date is closer to the observed share. A rough measure of the mismatch, which adds up the gaps at each millennium and expresses them in years, is 857, 1,071 and 1,286 years in the three runs. With exponential clogging alone it is 2,429, 2,286 and 2,429.
- On 7,971 squares it passes all three marks set for the development part of the peat map: 16.9–17.1 % of squares are bog; its lead over the wettest squares is 7.7 to 7.8 percentage points; and its lead on deep peat in England and Wales is 7.4 to 7.9 points.

*Depth of peat.* An earlier comparison of depth used places from outside the development set by mistake. With both map and probes limited to that set, the model grows bog at 101 of 150 probed places. Its median depths there are 0.80, 0.64 and 0.80 m, against 0.57 m measured.

*Three further adjustments* were then tried on the stricter version, one at a time. The three together have not been run. Each one alone takes bog below 15.2 % of the country, the minimum set beforehand:

| Adjustment | What improved | What it cost |
|---|---|---|
| Faster litter decay on bare soil before a bog forms (`raw_k` = 0.37 a year, Frolking et al. 2010, table 1) | Median depth at the probes falls to 0.57–0.59 m. Fewer bogs start at least 9,000 years ago | Bog falls to 13.7–13.8 % of the country. Start dates get worse across the 14 places |
| Drainage down slopes doubled | Median depth falls to 0.53–0.62 m. Bog on cool slopes of at least 20° falls from 26.6 % to 14.6 %, against 13.7 % mapped (slopes were scored in one run only) | Bog falls to 14.1–14.3 % of the country. Start dates get worse across the 14 places |
| The rule for clay that does not clog limited to clayey till (`clayey_till`) | The national median start moves from 8,650–8,750 to 5,950–6,250 BP | Bog falls to 14.2–14.4 % of the country. Start dates get slightly worse across the 14 places |

#### How deep the peat is

The median depth of hill bogs is 0.98 m. The median of 81 probes in the development set, on hills with mapped peat, is 0.68 m, so the model's peat is too deep. In the Fens, peat is thin and late on today's ground, because the silt that lies there now keeps the sea out of the model.

#### A second set of bog rules, for runs with trees

The bogs described above cover too much ground, and no tree can stand on them. A second set of rules is therefore available as an option (`experiments/bog_set.py`). It differs in four ways:

- A square's dry ground is divided into five equal parts, each with its own slope and its own distance to the nearest channel, taken from the 50 m terrain.
- Soils clog with age, and watertight rock or deposits under a part keep its water in.
- Moss and other litter rot separately.
- In runs with trees, the parts that hold peat are treated as a separate kind of ground.

| 7,971 squares; ranges over blocks of 50 km | Standard rules | Second set | Mapped |
|---|---|---|---|
| Bog, share of all ground today | 28.0 % | 15.4 % (12.4 to 18.9) | 17.6 % |
| Bog, 6,000 years ago | 26.3 % | 8.3 % (6.6 to 10.2) | |
| Mean error for 27 dated bases | 5,130 years | 4,091 years | |
| Start at the median place | 4,400 years too early | 3,100 years too late | |
| Lead over the rainiest squares, percentage points correct | | −0.8 to +11.5 | |

The second set also fails the test of start dates, this time by being too late. It is nearer the mapped amount of bog, but is not shown to beat rainfall at locating bogs.

The choice matters for woodland. Three boxes of 10 km were run for 600 years at 6,000 years ago. Going from the first set of rules to the second, the amount of wood rises from 1 to 26 m²/ha in the Lake District, from 15 to 19 on Rannoch Moor and from 25 to 33 in the Fylde. Nearly all of the increase is on ground that is no longer bog (`experiments/peat_early.yaml`). Early in the Holocene the first set gives too little wood and the second too much, so any result that depends on this should be run with both.

#### Peat on finer cells

In a local area with finer cells, `Grown.cells` maps the peat grown in each fine cell directly. A fine cell is either all bog or not bog, depending on whether its own peat reaches the threshold.

The test was whether the kilometre grid still showed in the result. In two areas with 100 m cells, around Arran and Rannoch, about one in ten bog edges fell on kilometre lines, close to what chance would give. Both sets of bog rules passed that mark. The second set missed another mark, for the largest change in any one square's area of bog: about 0.05, against a limit of 0.04. The run used the rate for marsh clay that has since been corrected (2.5).

This test did not use the map of observed peat. It says nothing about whether bogs are in the right place or start at the right time (`experiments/bog_by_cell.yaml`).

### 8.2 The coast through time

**A place counts as land if it stands above the sea level of its time.** For each century, a square of 1 km is sea if its height is below the sea level there and the sea can reach it from the edge of the map (`wold.history.coast`) (`experiments/coast.yaml`).

- *Height* comes from the national store where there is land today, and from GEBCO's 2024 grid of the seabed elsewhere.
- *Sea level* for each thousand years and place is that of Bradley et al. (2011), as given in the PALTIDE data (Scourse et al. 2024; CC BY 4.0), with straight lines between dates.
- *What this leaves out.* The seabed is today's. No sandbank, mud or cliff has moved. Where the sea has laid down mud since, the model floods the land too late or too early, by an amount that nobody has measured here.

The table gives the area of land nearer to Britain than to Ireland, the Isle of Man or the Continent, compared with today's (`experiments/coast.py`):

| Years ago | 11,000 | 10,000 | 9,000 | 8,000 | 7,000 | 5,000 |
|---|---:|---:|---:|---:|---:|---:|
| Land, times today's | 1.29 | 1.21 | 1.16 | 1.09 | 1.04 | 1.02 |

![Land that is sea today, at four dates](figures/coast.png)

*Figure 8.3. The coast by this rule on the national map, which ends in the North Sea; land beyond its edge is not drawn. It has not been compared with any dated shoreline. Today's land: Contains OS data © Crown copyright and database right. Seabed: GEBCO 2024. Sea level: PALTIDE (CC BY 4.0). Numbers: `figures/coast.csv`.*

**When Britain was last joined to its neighbours** was calculated on a wider map, as far east as Denmark (`experiments/frontier.py`). The range covers a sea from 3 m lower to 3 m higher, and at spring tide; the 3 m are assumed.

| Side | Last joined, years ago | Range |
|---|---:|---|
| south, Land's End to Dungeness | 10,400 | 10,100 to 10,900 |
| south-east, to Lowestoft | 10,300 | 10,100 to 10,700 |
| east, to Duncansby | 8,900 | 8,600 to 9,500 |
| west, to Ireland | not since 11,700, where the runs begin | |

*These dates have not been compared with any dated shoreline or separation.* The tide has cut the strait of Dover deeper since it opened, which would make the true separation later than this. Mud laid down in the North Sea would make it earlier.

### 8.3 Land the sea has taken

**Some 65,000 squares that were part of Britain 11,700 years ago are sea today.** As an option, a run can start with them as land. What they were like is a guess (`wold.history.drowned`; rule `land the sea has taken`):

1. *Height* is that of the seabed.
2. *Loose deposits* come from the BGS map of the offshore Quaternary at 1:250,000, using the uppermost unit laid down before the ice was gone. Where that is missing, the material on BGS's offshore factor map is used, and failing that, that of the nearest square with a name. Mud and sand laid down since the ice age are ignored.
3. *Everything else* is copied as a whole from one square of today's lowland, under 100 m: habitat shares, slopes, soil, rock and heights above the stream. That square is drawn at random from the 30 or so with the most similar slope on the same deposit. No lowland today is made of clay from ice lakes, so squares of that kind copy from any lowland except ground laid down since the ice age.
4. *Climate* is that of the nearest land.

**Between 13 and 28 % of the drowned land comes out as floodplain,** against 9 % of today's land. The range depends on how far the sea has smoothed its bed: 28 % if the bed was always as it is now, 18 % if it was 0.1° steeper before, 13 % if 0.2° (`experiments/coast.yaml`).

**No rivers are known there.** We looked for old channels in the shape of the seabed and did not find them (chapter 13). So water passes from each square to the lowest one beside it.

*What this is good for.* It lets simulated trees and animals spread over land that no longer exists. Its woods, bogs and floods are not evidence of anything. It has never been scored, and stores that include this land are not published.

## 9. Under a forest

weald grows trees and wold supplies the ground they grow on. weald never imports wold. The two meet in one
interface, `Ground` (`weald/ground/contract.py`), with three calls:
- `static()`: fields that do not change;
- `forcing(years)`: fields for each year in a range;
- `accept(year, fields)`: what the trees hand back.

There are three ways to connect the two models. They differ in which model calculates soil water, and in whether the trees affect it.

### A. Tiles: one way, an average year

`TileGround` (`weald/ground/tiles.py`) reads a box from a wold tile store (format `wold-tiles/2`) without importing wold.

- **What wold supplies.** One average year, repeated every year:
  - per cell: elevation, land fraction, soil depth, base status, and monthly temperature, precipitation and potential evapotranspiration (Thornthwaite);
  - per cell and habitat class: site fraction, soil depth, base status and, optionally, wetness;
  - per class, a bundle from the store's manifest: flood days, scour, treeless, wetness.
- **What weald calculates itself.** All soil water. From the supplied weather and depth, weald runs its own single store of soil water (a "bucket") at 150 mm of available water per metre of soil (`water.AWC_PER_M`). This gives the drought index $\mathrm{AET}/\mathrm{PET}$, the two-layer stores, and degree days above 5.5 °C.
- **Constants weald fixes.** Soil maturity is 1000 years and canopy loss is zero.
- **Nothing goes back.** `accept()` does nothing.

### B. Engine: two way, year by year

`WoldGround` (wold `experiments/switches.py`) wraps wold's engine.

- **What wold calculates:** the year's weather, soil water, snow and the water table. Floodplain, fen, bog and coast each have their own rules that keep the water up.
- **Habitat rows.** Each row of the grid is one habitat of one place, so the site fraction is 1. Areas are applied afterwards.
- **Each year, in this order:**
  1. weald asks for `forcing(y)`.
  2. wold draws year $y$'s weather and steps its water for 12 months. The crown cover it uses is the one weald handed over at the end of $y-1$, zero in the first year. wold uses that cover only when its canopy switch is `on` or `grass`, which both mean grass between the crowns, or `bare` (bare ground between them). Runs with trees use `on`. When it is `off`, wold assumes a closed canopy.
  3. wold hands over, per habitat:
     - the drought index as `aet_pet_tm`, and the same values as `moisture`: the water roots drew divided by the water plants could have used, in months at or above 5.5 °C;
     - wetness; the month's temperature, precipitation and PET;
     - the coldest and warmest month, and degree days above 5 and 5.5 °C;
     - the July–August mean daily maximum;
     - the fixed soil depth, base status, flood days and scour.
  4. weald does a year: light, growth rates, seed production, mortality (scour and patch reset included), growth, then establishment and soil maturity.
  5. weald hands back crown cover per stand through `accept()`: crown area over stand area, at most 1. wold reads crown cover only.
- **This order needs `chunk=1`.** weald's runner asks for forcing one chunk of years at a time and hands back once per chunk; its default chunk is 10 years. `WoldGround` runs use `chunk=1` (`switches.grow`). With a longer chunk, wold would draw the water for the whole chunk before weald grows any of it, using one cover for all of it.
- **Fields that weald receives in B but does not use.** wold sends the soil-water stores `swc_top` and `swc_sub` as zeros.
  - weald reads them only under the drought indices `supply_pet` or `annual_supply`, or the establishment gate `top_fraction`. None of these is a default, and none may be used in B.
  - Under the default index (`forclim`), weald reads `aet_pet_tm` and never `moisture`. `moisture` is read only by the older `degree_day_drought` driver.
  - Soil maturity is a constant 1000 years and canopy loss is zero.

### C. Map: two way, year by year

`MapGround` (`wold.exchange`) does what B does for every square kilometre of a chosen area of the national store. All runs over maps use it, including the national ones.

- **A cell holds all its habitats**, each with its share of the land, `site_fraction`, and weald grows a stand on each.
- **The order of a year is that of B.** Crown cover is handed back every `block` years, by default every year.
- **Water passes from square to square.** With the national river lines, squares are calculated from the hills to the sea in each month, and the stream leaving one square supplies the next (wold 5.4). On today's ground with those lines, the riverbank follows the river's own level, and the water table near the coast cannot fall below sea level (`shore`). In runs through time neither rule applies unless asked for, and squares whose rivers are held up by the sea take water without limit.
- **What can be added as options:** peat and a sea level that change by the century, with bog as a class of its own; past climate; yearly gusts; sunshine; running only one square in every few.
- **Sent in addition to what B sends:** the depth to water by month, averaged over the last years, and nitrogen on bog that grew.

### Which model supplies what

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

These are coded in both models, on purpose, so that weald never imports wold:
- 150 mm of water per metre of soil, a 0.3 m top layer and an open-ground demand of 0.4;
- Thornthwaite PET;
- the ForClim one-layer bucket.

A wold test checks that the two ForClim one-layer buckets agree, in the average year, to a relative $10^{-12}$. Nothing checks the 0.3 m layer, the 0.4 open-ground demand or the PET against each other (`GAP 14`).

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

## 10. Does it work?

### 10.1 Every check

**The evidence is mixed.** Of 25 checks, 11 pass, one passes in part and 13 fail. wold is mostly reliable on how much water rivers carry in a year and on where they run, but not on their width, depth or level. It gets the height of low ground right, but not its slope. It reproduces runs of dry and cold years, and gusts on German hills, but not gusts on British low ground. It mostly fails on water in the soil, on wet ground, and on what the soil is made of.

**How to read the table.** Measured places were divided at random into a development set, a test set and, where there are enough places, a sealed set that no one has opened. Rules were made on the development set. The scores are for the test set, or for all places where the check has no such division.

- *Times scored before* says how often earlier versions had been scored on the same test set. For this report, all sixteen checks that have a test set were scored once more, together, on one fixed version (Appendix D). Nothing was changed in response to the results. The counts for 3.1 and 3.2 include one scoring made outside the checks, for the rule of how a river's months are made. Once a test set has been scored it is no longer fresh, so a pass on it means that the rule still works, not that it is proved.
- *Changed after a scoring* says what was altered once a result had been seen. In one case, winter flow against summer flow, a pass followed two failures on the same gauges. In another, days of flow over the bank, the test set itself decided which rule was used.
- The *simplest rule* is one number for every place, the commonest class, or chance.
- The *pass marks* are our own, set before the first scoring except where the table says otherwise.

**The sealed set is still unopened.** Where a check has 30 places or more, a tenth were put aside. They are to be opened only for a release or a published claim, and the result will be kept whatever it says. None has been opened for version 0.1.0. Every score here therefore comes from places that are already open, most of them scored before. A pass on a sealed set would be stronger evidence than any in this table. With 13 of 25 checks failing, the sealed places are better saved for a later version that fixes those faults.

"Judged by" names what wold was measured against, not another model. Section 1.1 says more, and explains the use of lidar.

| | Check | Judged by | Score | Asked | Simplest rule | Places | Times scored before | Changed after a scoring | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | No water or soil bases go missing | its own sums | 2 in ten thousand million | to rounding |  |  |  |  | pass |
| 0.2 | The same run gives the same answer, alone, in a batch or cut in pieces | its own second run | exact on 80 made-up places | exact |  | 80 |  | rivers cut from a box have not been compared with the national run | in part |
| 0.4 | Every number has a source or is marked as assumed | its own records | none without a record; half of all assumed | all |  |  |  |  | pass |
| 0.5 | The licence follows from the data used | the licences of its sources | no source at fault | all |  |  |  |  | pass |
| 1.1 | Height of low ground, on pixels of 50 m | lidar, England | 94 % of pixels within 1 m | 90 % |  | 10,000 pixels | 2 |  | pass |
| 1.2 | Slope of the ground, on pixels of 50 m | lidar, England | slopes on low ground come out 1.17 times too steep; within 2 % elsewhere | 1.10 on every kind of ground |  | 125 squares | 2 |  | **fails** |
| 1.6 | How high the ground beside a river stands over its water | lidar, England | median error 0.78 m | 0.5 m | 1.23 m | 986 pixels | 5 | which way rivers run. After the frozen run, what the check scores: 0.66 m with the smoothed river beds that stores use; it fails either way | **fails** |
| 2.2 | Which squares are peat today, as wold judges it from the geology map | the peat maps of England, Scotland and Wales | finds 32 % of mapped peat; 83 % of what it calls peat is correct | 80 and 70 % | 18 and 47 % | 16,255 squares of peat | 6 | nothing that is in use | **fails** |
| 2.4 | How deep the water lies in summer, in three classes | wells dipped by hand, England | 72 % right | better than always saying deep | 75 % | 330 wells | 7 | the mark; and a fault in the check | **fails** |
| 2.5 | Depth of peat where there is some, as wold judges it from maps | peat probed in the field, England | median error a factor of 1.65 | 2, and better than one depth for all | 1.79 | 1,229 squares | 3 |  | pass |
| 3.1 | Yearly flow of rivers | river gauges, Britain | 96 % within a factor of 2 | 95 % | 63 % | 197 gauges | 13 | which way rivers run; how months are made | pass |
| 3.2 | Winter flow over summer flow | river gauges, Britain | median error a factor of 1.19 | 1.3 | 1.25 | 197 gauges | 12 | the rule itself, twice, after failing at 1.68 and 1.35 on these gauges | pass |
| 3.3 | Width of rivers | river surveys, England | 64 % within a factor of 1.5 | 70 % | 33 % | 933 sites | 9 | the rule, after a first score of 32 % | **fails** |
| 3.4 | Depth of rivers in summer | river surveys, England | 46 % within a factor of 1.5 | 50 % | 40 % | 793 sites | 9 | the mark, from 70 %, after a first score of 32 % | **fails** |
| 3.7 | Days a year a river stands over its bank, by a rule of rock and season | river gauges, England | wrong by a factor of 1.51 | a fifth better than one number | 1.48 | 89 gauges | 4 | the rule was dropped for one number, 2.2 days, because it failed here | **fails** |
| 3.13 | Rivers in the right place, joined in the right order | the river map that wold's routing follows | 96.4 % of length within 100 m | 95 % |  | 712,691 pixels |  | its rule, after a first score. The routing follows the mapped rivers, so this does not test whether wold could find rivers by itself | pass |
| 3.15 | Rivers run the way the map's arrows point | the river map that wold's routing follows | 0.23 % of length against the arrows | 0.5 % |  | 82,327 links |  |  | pass |
| 4.1 | Soil as shallow, gleyed, peat or deep | soil profiles, Britain | deep and peat mostly right; none of 41 gleyed soils found | 2 in 3 of every class |  | 101 profiles | 3 | peat made a class of its own | **fails** |
| 4.2 | Topsoil as sandy, loamy or clayey | soil profiles, Britain | 35 % right in the worst class; 74 % over all | 2 in 3 of every class | 79 % over all, by always saying sandy | 241 profiles | 3 | texture now comes from the soil map; before, 17 % in the worst class | **fails** |
| 4.5a | How deep trees root | measured roots, north-west Europe | 39 % within a factor of 1.5 | 50 %, and 10 percentage points over the species alone | 37 % | 137 trees | 3 | the mark, from two in three, after a first score of 39 % | **fails** |
| 5.2 | Runs of dry and cold years | English weather records since 1766 | 16 of 16 measures within wold's spread | all | 15 of 16 | 16 | 4 | measures were added after a first pass | pass |
| 5.4 | Strongest gust in ten and in fifty years, British low ground | the published gust curves of three weather stations | 13 % out at the worst of three stations | 10 % | 12 % | 3 stations |  | the spread between years was fitted to these stations | **fails** |
| 5.5 | Strongest gust on hills, in Germany | weather stations, Germany | 11 % out, typically | 12 % | 26 % | 14 hills | 6 |  | pass |
| 6.11 | Choke points for a walker stay put when pixels grow from 50 to 100 and 250 m | wold's own finer map | 13 and 11 of 20 found again | 15 of 20 | 0.5 by chance | 20 |  |  | **fails** |
| 6.12 | Choke points stay put when the box doubles | wold's own map of the smaller box | 9 of 20, or 14 when 10 km of land around the box is included | 15 of 20 | 0.7 by chance | 20 |  |  | **fails** |

![Scores against their marks and the simplest rule](figures/scores.png)

*Figure 10.1. The thirteen checks whose score and mark are single numbers of the same kind. The bar is the pass mark, the open ring is the simplest rule, and wold's score is a blue dot where it passes and an orange cross where it fails; three checks have no simplest rule and so no ring. The distance from the ring shows what the model adds to a plain guess. Three do worse than their ring: wells, days over the bank and gusts. A fourth, topsoil, is left out because its mark is set class by class. Numbers: `figures/scores.csv`.*

**The rule for rooting depth was fitted too closely to its own data.** It is within a factor of 1.5 at 63 % of the trees it was built on and at 39 % of the others.

The command `wold cards` runs the checks (chapter 14). Earlier scores, the results expected beforehand and the list of scorings are in `checks/test_halves.yaml`.

**Bogs grown through time** were scored once, on 94,235 squares kept back, and tie with rainfall: 45.5 % of the squares called bog are correct, against 47.1 % when the same number of the rainiest squares is taken (section 8.1).

**Gleyed soil**, which is waterlogged for long enough each year to lose its rust colour, was also looked for in 2,531 pits of the National Soil Inventory of England and Wales, all from the development set. The share of a square that wold makes wet in winter does no better than chance at telling these soils from others: it scores 0.51, where chance scores 0.5. The mean depth of wold's winter water scores 0.62, and flatness of the ground alone scores 0.61 (`experiments/pits_gley.yaml`).

### 10.2 What the automatic tests check

These tests use made-up data. They check that the software does what it should, not that the model matches nature:

- Water balances to $10^{-7}$ mm. Over the 800-year runs with trees it is out by under $2 \times 10^{-7}$ mm (`experiments/switches.py`).
- Bases balance to $10^{-7}$ eq/m². Halving the time step changes final pH by under 0.02.
- The one-store soil rule gives the same result as weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain calculated in pieces equals Britain calculated whole, to the last bit.
- Bank and water strips have the area that their rule says.
- The rate at which water rises from the water table agrees with a numerical integral within 2 %.
- Randomly drawn weather has the same mean as the average year.
- Every rule and number has a record of its source.

### 10.3 Other evidence

At the 43 COSMOS-UK sites, wold follows the seasonal cycle of soil moisture better than it follows month-to-month departures from it. River widths are better on the three larger rivers checked than on the two upland streams. The methods supplement gives these results, with separate checks on acidity, fen and bog water, floodplains and gusts. They also show where the model still falls short when a rule improves the overall score.

<!-- supplement-only -->

**Channel width (not fitted).** The rule compared with the mapped river (`experiments/river_width.py`):

| Place | Rule, m | Mapped, m |
|---|---|---|
| Newark, Trent | 63 | 63 |
| Glen Affric, river | 20 | 19 |
| Knepp | 5.6 | 6.3 |
| Carrifran | 3.6 | 6.2 |
| Moor House | 2.3 | 5.3 |

The rule is good for the three larger rivers. On the two upland streams it gives half the mapped width or a little more. Five places can reveal a gross error but cannot confirm the rule (`GAP 19`).

**Soil moisture (not fitted).** At 43 COSMOS-UK sites, 2015 to 2022, the median correlation is 0.94 for the yearly cycle, 0.61 for monthly departures and 0.75 for differences between summers. Organic soils do worse: 0.83, 0.40 and 0.61. This tests timing, not how many mm a soil holds. The three levels of detail for soil score nearly the same, so the test cannot choose between them (`experiments/moisture_check.py`; water table off).

**Acidity: the level is wrong, but there is some skill in ranking trees.**
- *Thirty years under 14 kinds of tree* in one garden in Poland (Reich et al. 2005). The run starts with 0.29 of the exchange sites held by bases, as measured in the garden's own Scots pine plots, so the starting level is given and not predicted. The amount of acid that fell with the rain is not known, so three guesses were run. The table gives the model's value less the measured one:

| Guess of acid, eq/m² a year | pH of the soil's water: mean, and range over species | pH as measured in water | Base saturation, percentage points |
|---:|---:|---:|---:|
| 0 | +1.08 (+0.45 to +1.41) | +1.73 | −6 |
| 0.1 | +0.56 (−0.05 to +0.87) | +1.24 | −16 |
| 0.2 | +0.10 (−0.45 to +0.41) | +0.77 | −25 |

- *No guess gets both pH and base saturation right.* Reich measured pH in water, which is the column where the model does worse. Across the species, the model's values correlate with measured base saturation at 0.54 and with measured pH at 0.63. The model spreads the species over 16 points of base saturation, where 25 were measured.
- Wet, base-poor ground becomes acid as it should: pH 4.0 to 4.8 at Ennerdale and Glen Affric, whichever tree stands there.
- **Lowland sand fails.** Thursley ends at pH 6.1 under pine. British heath soils measure 4 to 5 (`experiments/acidity.py`, `GAP 13`).

**A fen is only as wet as its supply of water.** On low fen peat the soil has a watertight base, the storage of peat, and up to a set amount of water a month from the stream (section 5.4). The table gives depth to water in m in Wicken's square, under forest, from 1950 on (`experiments/fens.py`):

| Supply, mm a month | Winter | Summer mean | Lowest in a year, median |
|---:|---:|---:|---:|
| 0 | 1.50 | 1.50 | 1.50 |
| 10 (default) | 0.63 | 0.70 | 0.82 |
| 20 | 0.13 | 0.30 | 0.41 |
| 40 | 0.00 | 0.14 | 0.18 |

- *This is consistent with other fens, but does not confirm the rule.* Chippenham Fen, 10 km away, has water at 0.05 m in winter and 0.43 in summer, falling to 1.0 (Environment Agency, secondhand). That lies between supplies of 10 and 40, which is a wide range. Fens fed by springs and rivers have summer means of 0.07 to 0.23 (Wheeler et al. 2004).
- *Without a supply the fen never refills.* Rain is 557 mm a year and potential evaporation 649.
- *Wet ground does not produce alder woodland in the model.* At 10 to 40 mm a month, lime, beech, elm and pine still lead and alder holds 1 to 3 % (`experiments/fens.yaml`). weald's wetness slows growth but kills no tree and stops no seedling. Even with every root in water all year, alder and willows reach only 12 %.
- *What really supplies a fen* is its springs, its river or outfall, and the land above it (`GAP 4`). The model has none of these.
- *Wicken's own water levels* were predicted first, then read once. Under open grass, from April 2010 to March 2011, summer water is predicted at 0.53 m against 0.48 measured, and winter at 0.44 against 0.11. Winter fails (`experiments/wicken.yaml`).

**A floodplain not used in development.** The water at Hunworth Meadow in Norfolk (Clilverd et al. 2013) was predicted first, using options from chapter 13 (a flood that soaks the soil, and evaporation from sun and wind), and the measurements were read once. Depth to water in the one well with published depths, in m below the ground:

| | 2007 | 2008 | 2009 |
|---|---:|---:|---:|
| June to September, measured | under 0.10 for most of it | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

The winter values are read off a figure. All four pass marks were met, but they were set on averages over years: winters within 0.20 m, met at 0.12, and summers within 0.25, met at 0.22. A third was passed only on a technicality. Single years are further out, as the table shows.

This does not prove the flood rule. The meadow was full by January 2010, before its one flood that winter. Without floods wold leaves the water at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

**A correction to drainage.** The bog results below were made before an error was corrected. For a strip of ground from a channel to a divide, the mean distance to the channel is half the strip length $L$. The code now uses the whole length in the term for a mound of water, $\pi^2/(4L^2)$, for loose and deep bog peat and for soil over watertight ground. Earlier runs used the mean distance there, which gave four times the flow at the same water level. The slope term already used the whole length. The scores below stand as recorded.

**Bogs need more than a watertight base.** Six British bogs were chosen by a fixed rule, in two sets. For each set the model's levels and a pass mark were fixed before the published levels were read (`experiments/bogs.yaml`). Depth of water below ground, m:

| Bog | Measured mean | Watertight base alone | With loose peat and moss added | Lowest in a year: measured | Watertight base alone | With loose peat and moss added |
|---|---|---|---|---|---|---|
| *First set* | | | | | | |
| Whim, blanket | 0.11 | 0.19 | 0.09 | | 0.56 | 0.29 |
| Whitendale, blanket | 0.10 | 0.04 | 0.04 | | 0.19 | 0.13 |
| Whixall, raised | about 0.10 (middle) | 0.62 | 0.18 (middle; mean 0.23) | | 0.92 | 0.37 |
| *Second set* | | | | | | |
| Portmoak, raised | 0.22 | 0.22 | 0.15 | 0.33 | 0.59 | 0.31 |
| Cross Lochs, blanket | 0.08 | 0.11 | 0.07 | 0.18 | 0.46 | 0.25 |
| Auchencorth, blanket | 0.04 | 0.13 | 0.12 | 0.35 | 0.61 | 0.30 |

- *The watertight base alone fails.* It misses the raised bog Whixall by half a metre, and in summer its water table falls about twice too far everywhere.
- *Two things were added.* **Loose surface peat** releases 0.40 of its volume as water at the surface, falling to the value of the peat below at 0.15 m, and lets water run off sideways fast when the water table is high (van der Schaaf 1999, Irish raised bogs). **Bog moss** evaporates 30 % less when water is more than 0.15 m down (Schouwenaars 1990, through van der Schaaf). No number was fitted, but both were chosen in the knowledge of how the first set had failed. Only the second set tests them.
- *Together they pass on the second set:* means within 0.10 m and yearly lows within 0.15 m at all three.
- *The gain is in dry summers, not in the mean.* On the second set the mean error is 0.05 m with or without them, and 0.07 m for a guess of 0.10 m everywhere.
- *How well the numbers are known.* Everything about loose peat comes from two raised bogs in the Irish Midlands. The 0.15 m is read off a figure that ends there. The sideways flow was measured with water no deeper than some 0.2 m. At the surface it ranges from 16 to 160,000 m² a day between 35 sites, with a median of about 800, so a single bog may be a hundred times off. The moss's 0.15 m and 30 % are for one species, *Sphagnum papillosum*, in a tank in the Netherlands. Peat under the loose top lets $4.4 \times 10^{-10}$ m/s through (Morris et al. 2022, with their term for the wettest climates, which is based on three samples of blanket peat). Without that term it would be 28 times more. On 1,520 bog habitats that changes the mean water level by under 0.1 mm at nine in ten (`experiments/bog_flow.py`).
- *The loose peat sheds too much water near channels.* At Auchencorth the water is within 0.04 m of the surface in 62 % of months, but never in the model. At Whixall it is within 0.10 m for 53 % of the time, against 2 % in the model. The difference in water level that drives the flow is probably too large. So the model should not be used to say how often water stands at a bog's surface.
- *All three rules are the default on open bog:* peat on the map where the average year has more rain than evaporation, with no trees, and with the water table on. They use peat's own storage and conductivity, and need the land's mean distance to a channel. Under trees, on fens and with `bog=False`, peat is treated as silt loam with nothing under it. The rain rule is an assumption; a fen in a wet place would be taken for a bog.
- *The measurements are uneven.* Auchencorth's 0.35 is the mean of only the three years with dry spells. Whixall's 0.10 is worked out from the share of wells within a depth and is not printed in the source.
- *Limits.* At Cross Lochs the model does not tell dry years from wet ones. Whixall and Portmoak were drained and later dammed. Auchencorth is 3 km from Whim. The map gives Portmoak as gravel and Auchencorth as till; both were run as peat, and by default the model would not recognise them as bogs (`GAP 20`). Several levels are read off figures.
- *Sources:* Leeson et al. 2025, Heinemeyer 2023, Laing and Williams 2023, Levy and Gray 2015, Helfter et al. 2015, Portmoak Community Woodland (`bogs.py`, `bogs_score.py`, `bogs_second.py`).

**Yearly gusts, compared with three stations** (check 5.4). The size of the gusts is not fitted to these stations; the spread from year to year is. The model's figures are for the gust expected once in ten years, and once in fifty.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern England | 35 every 9 years, 42 every 90 | 12 and 12 % low |
| Eskdalemuir, a valley in the Southern Uplands | 35 every 4 years, 45 every 58 | 12 and 13 % low |
| Tiree, a low western island | 40 every 3 years, 49 every 31 | 11 and 10 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years, where its figure shows about 9.

**Places that can no longer serve as a test.** Their measurements have been read, or a number in the model comes from them:

- the six bogs above;
- Hunworth, and the five floodplains of section 5.4;
- Wicken Fen, with Chippenham and Catfield Fens;
- two Irish raised bogs and West Sedgemoor, whose peat gave numbers;
- the paired streams of Balquhidder;
- one more bog, whose published share of time near the surface was seen when the watertight base was added.

No water level from the Irish bogs or from West Sedgemoor has set or judged anything in wold, and none may.

**Not evaluated:** habitat areas, and drainage in mm (`GAP 15`).
<!-- end-supplement-only -->

<!-- supplement-only -->

### 10.4 Why the checks of ground, rivers and crossings fail

Scores are for the test sets, on the version scored in this report, where a check has such a set. Causes marked *likely* have not been tested.

**Slope on low ground (1.2).** The 50 m map makes low ground 1.17 times too steep. On chalk valleys, other river valleys, hills and all other ground it is right within 2 %. The cause is small errors in the survey, which appear as slope where the land has almost none. On 25 development squares of low ground the map differs from lidar by 0.48 m once each square's mean is taken off, and the land there slopes by only 0.49 degrees. The cause is not that the map gives heights to 0.1 m, which adds just 0.4 %. We tried fourteen corrections. None fixed low ground while leaving the other kinds within 1 % of what they were (`experiments/flat_slope.yaml`). *What it affects:* slope wetness and the five parts of a square, on flat land. A square of low ground is also smoother on the map than underfoot: at 50 m only 0.65 of the slope seen at 10 m is left.

**Level of the river (1.6).** The check scored each river pixel's own ground, and the water came out with a median error of 0.78 m. The stores use river beds smoothed along the river, which gave 0.66 m in the same run; the check was changed to match after that run. Either way it fails, and the level is too high, by 0.39 m with smoothed beds. Most of the error comes from the pixel size: lidar averaged to the same 50 m is 0.54 m out by the same rule. With smoothed beds chalk rivers are best, at 0.42 m, and hill rivers worst, at 2.12 m. Hill rivers did better here without smoothing, at 1.32 m, though on the development set smoothing had helped them. This is not a reason to change the rule until it can be judged on squares not yet read. *What it affects:* how far roots and floods are from the water. Within 250 m of a river, the median error in the height of the land above it is 0.69 m.

**Width (3.3).** 64 % of surveyed sites are within a factor of 1.5, against the 70 % required. The rule is not biased, with a median of 1.05 times the survey; single rivers scatter around it. The flow on the day of the survey is not known, and the check uses the month's mean. Using drained area alone gives 51 %.

**Summer depth (3.4).** 46 % are within a factor of 1.5, against the 50 % required. The survey measures one cross-section. The model estimates a typical depth for a run or a riffle. At 27 development sites surveyed twice, the two depths agreed within a factor of 1.5 at 63 % of sites. This sets no upper limit on the score. Two depths can differ by a factor of 2.25 and both be within a factor of 1.5 of the same prediction. Using drained area alone gives 40 %.

**Flood days (3.7).** A rule based on rock and season did better than one number on the development set and worse on the test set, where it was wrong by a factor of 1.51 against 1.48. It gives chalk rivers 8.8 days a year over their banks, where gauges have 2.9. It was dropped, and wold gives every floodplain 2.2 days. That number is within a factor of 2 at 76 % of the test gauges.

**Narrow places (6.11, 6.12).** Of the 20 costliest gates found on pixels of 50 m, 13 are found again at 100 m and 11 at 250 m, where 15 were required and chance gives fewer than one. When the box around them is doubled, 9 are found again, or 14 if 10 km of land around the box is included. A likely cause is that a river that can be waded and one that cannot may fall into the same pixel. **Gates should be read as places worth looking at, not as findings,** and calculated on 50 m pixels with at least 10 km of land around the box.

<!-- end-supplement-only -->

<!-- supplement-only -->

### 10.5 Why the checks of water, soil and gusts fail

**Water in the ground (2.4, 4.1).** wold has one water table for each square kilometre, drained by its stream. In chalk and sandstone the real water table lies deep under hills and varies with the rock. In clay country, rain stands on watertight subsoil far above any water table. wold has neither. So it says less about wells than the plain guess of "deep", and finds none of 41 gleyed soils. Two repairs were tried and are off: a water table that depends on the rock, and water held on top of the subsoil (chapter 13). *Do not use wold for how wet a clay soil is, or for how deep the water stands in a well.*

**Where peat is today (2.2).** The rule takes peat from the geology map, which shows only thick peat. What it calls peat is correct five times in six, but it misses two squares in three. Hill peat is missed most. On the development set about three fifths of the ground it misses has peat thinner than 0.4 to 0.5 m or none at all, mostly mineral soil under a peaty top. That estimate depends on Scotland's soil map and, for England, on probes in only 13 squares (`experiments/peat_missed.yaml`). A rule based on rain and slope finds 60 % and is wrong a third of the time, so it stays off. *Do not assume that hill ground without mapped peat is dry.*

**Soil (4.2, 4.5a).** Texture is a single name for a whole square kilometre. Most British topsoils in the check are sandy, so always saying "sandy" wins. The rooting rule uses whichever is smallest of three depths: those allowed by the kind of tree, by the soil and by the summer water table. It did well on the trees it was made on. On others it did no better than the kind of tree alone. The likely reason is that soil depth is itself a guess.

**Gusts on low ground (5.4).** An old figure puts three stations 10 to 13 % above the model. At 22 development stations the model was on average 1.7 % low for the 50-year gust using measured winds, or 7.4 % low including estimated winds (`experiments/low_gusts.yaml`). Hills do better (5.5).

**The same answer every time (0.2)** passes for the part that was tested: places run alone, in a batch and in pieces. Rivers calculated for one box have not been compared with the national run.

**Where several failures meet.** wold is least to be trusted on ground without mapped peat, on clay, in the hills, or beside a stream that rises and falls quickly.

<!-- end-supplement-only -->

## 11. What matters and what does not

### 11.1 Leaving out one part of the water at a time

**Every part we left out changed something.** The test used 3,748 squares, every eighth square in each direction across Britain. They were run for a century 6,000 years ago with one part left out at a time, and with tree crowns held at 0.7 of the ground.

How to read the table (`experiments/water_drops.yaml`):

- *Cost* is the time the run took, as a share of the full run.
- *Drought* is the change in the drought index, which runs from 0 to 1. *Dry years* is its change in the ten driest years of a hundred.
- *Wetness* and *depth* are the changes in wetness and in the depth to water.
- *Moved* is the share of ground where the drought index shifts by 0.05 or the water by 0.25 m.
- *Times chance* compares the change with chance. Two runs of the full model with different random draws of the same weather also differ a little; this column says how many times larger the change is than that difference, for whichever measure changed most.

| Left out | Cost | Drought | Dry years | Wetness | Depth, m | Moved | Times chance |
|---|---:|---:|---:|---:|---:|---:|---:|
| the water table | 0.37 | −0.022 | −0.060 | −0.079 | +1.00 | 39.7 % | 75 |
| grown peat; today's map used instead | 0.75 | −0.010 | −0.043 | −0.142 | +0.69 | 25.8 % | 68 |
| year-to-year weather; the average year used every year | 1.01 | +0.038 | +0.181 | +0.010 | −0.03 | 47.4 % | 25 |
| water held in floodplain soil | 0.93 | 0.000 | +0.001 | −0.020 | +0.08 | 7.7 % | 19 |
| three of the four steps a month | 0.38 | +0.003 | −0.002 | −0.026 | +0.02 | 0.3 % | 12 |
| the sea holding up the rivers | 0.99 | 0.000 | 0.000 | −0.001 | 0.00 | 0.3 % | 7 |
| the limit on how much water rivers can supply | 0.98 | +0.001 | +0.004 | 0.000 | −0.02 | 1.4 % | 6 |
| the climate of the time; today's used instead | 1.06 | −0.002 | −0.001 | 0.000 | +0.02 | 2.2 % | 4 |
| two of the four steps a month | 0.68 | +0.002 | 0.000 | −0.004 | +0.01 | 0.0 % | 2 |
| *more steps: ten a month* | 1.87 | −0.001 | 0.000 | +0.004 | −0.01 | 0.0 % | 2 |

![What moves when a part is left out, and the time saved](figures/parts-dropped.png)

*Figure 11.1. The share of ground whose drought index shifts by 0.05 or whose water shifts by 0.25 m when one part is left out, and the time that saves. Numbers: `figures/parts-dropped.csv`.*

- **The water table and peat are worth their cost.** Without the water table, four tenths of the ground changes.
- **Using an average year hides drought.** It takes just as long to run, and makes the ten driest years nearly as mild as the rest.
- **Rivers, sea and floodplain soil affect only a small area, but in that area they are what matters most.**
- **The climate of the time hardly changes the water of a wood** 6,000 years ago. It has more effect where peat grows (8.1), and through temperature, which affects trees directly.
- *Limits.* Each part was tested with one random draw of weather over one stretch of years, with crowns held at 0.7. Only one part is left out at a time, so combined effects are not seen. The order holds for 6,000 years ago, with peat grown and `shore` off, and may not hold today. On today's coasts and riverbanks, keeping the water table at or above sea level and letting banks follow the river's level change summer water by 0.4 to 0.9 m (5.4.1).

**For quick trials,** every fourth square in each direction can stand for the whole country. The shares of land and habitats stay within 2 % and rain within 1 mm, at a sixteenth of the cost.

### 11.2 With trees

These runs grew forests with earlier versions of weald's tree rules, marked in the table, and of wold's water. They show which choices matter, not how much wood stands. The version of wold's water was not recorded for each table; `experiments/storage.py`, `switches.py` and `bank_steps.py` show how each was run.

In the 800-year comparisons, dry years changed the mix of species more than the total basal area (the combined cross-section of the tree trunks, a measure of how much wood stands). In the sites tested, removing the water table or the effect of crowns on water changed basal area most at low-lying Newark. The length of floods had a large effect on simulated banks at all three rivers, but this depends on weald's assumed rule for flood damage. The methods supplement gives the results for each site and the spread between random seeds.

<!-- supplement-only -->
**Do dry years change the forest?** These runs follow individual trees for 800 years, with five random seeds, and compare real year-to-year weather with the average year. The table gives the change in basal area, with seed plentiful and scarce, and half the width of the 95 % range over the random seeds:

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

The first four use two soil layers and a water table (`experiments/storage.py`). The others are averaged over the other options (`experiments/switches.py`).

**Dry years change which trees grow more than how much wood stands.** On dry ground drought stops the growth of oak and ash in a sixth to a quarter of years. The trees left standing make up most of the lost wood. On clay lime gains, and oak or elm loses, by 10 to 15 percentage points of share. How much depends on the warmth each species needs, which weald is revising. There are two limits:

- *Trees.* These figures depend on weald's rules for growth and thinning more than on wold's water.
- *Low ground.* Flood damage holds down the forest at Newark, and its size has no source.

**Choices about water change basal area only on low ground** (`experiments/switches.py`):

| Choice | Newark | Six other places |
|---|---|---|
| Water table on or off | +27 % / +22 % | 6 % or less |
| Crown cover fed back | +17 % / +10 % | 6 % or less |
| Two layers or one | +3 % / +2 % | 2 % or less |
| Monthly or finer steps | 1 % or less | 2 % or less |

**Floods decide what grows by the river.** The table gives basal area in m² a hectare, with yearly weather, for seed plentiful and scarce (`experiments/bank_steps.py`). The damage done to trees by each day of flood is weald's rule, and has no source. Here damage begins on the first day. If it began only at 20 days, floods of 2 and 12 days would do none, as in the last row.

| Riverbank | Newark | Glen Affric | Carrifran |
|---|---:|---:|---:|
| 40 flood days, scour 0.003 a year | 3.6 / 4.8 | 1.5 / 2.9 | 2.3 / 3.5 |
| 12 flood days | 12.3 / 14.0 | 7.8 / 10.3 | 9.2 / 10.0 |
| 2 flood days | 29.7 / 31.6 | 22.4 / 26.1 | 26.6 / 28.8 |
| no flood damage | 37.0 / 38.1 | 36.4 / 44.2 | 37.3 / 42.7 |

Reducing scour tenfold adds 1 to 2 m² a hectare while the bank floods 40 days a year.

<!-- end-supplement-only -->

### 11.3 The assumed numbers that matter most

Half of wold is assumed. These are the assumptions known to change a result, and by how much.

| Assumed | Value | What it changes |
|---|---|---|
| How much water a soil holds | 150 mm a metre | How often drought stops growth, by as much as the whole choice of soil model (`GAP 5`) |
| How deep soil is | 1.5 m, less with slope | Storage everywhere, roots, and where they meet water. Not tested (`GAP 8`) |
| How much water a stream supplies, and how far | 25 to 60 m from the bank | Years too dry for alder, from none to 59 % at Wicken (`GAP 2`) |
| Damage to trees by a day of flood | weald's | The amount of wood on the riverbank, from 3 to 38 m² a hectare |
| Water supplied to a fen | 10 mm a month, one site | Its winter level, by half a metre |
| Flood depth, which sets the edge of the floodplain | $1.0\,A^{0.3}$ m | How much of the land is floodplain (`GAP 3`) |
| Nitrogen supply of a bog | 10 kg N/ha a year | Which trees can live on it (`GAP 24`) |
| Climate at seven dates of thirteen | borrowed correction | Bog 9,000 years ago, 23 or 27.5 % of squares |

## 12. Known problems, one by one

**The past climate has faults that look like history.** wold uses one climate model's monthly output, with a correction borrowed at seven of thirteen dates. It has a hot, dry climate 7,000 years ago, a cool, wet one 11,000 years ago, and a wet summer in the south-east of England 9,000 years ago. None of these should be described as real events. At that last date, rain on Breckland from May to September falls 119 mm short of evaporation, and 255 mm short without the borrowed dates (8.1). The cold spell known from 8,200 years ago is missing. Any result for dry woods in the east before 6,000 years ago should be run on both versions of the climate.

**We do not know which rules for bogs are right.** The standard rules find where bogs are no better than rainfall does, get their start dates wrong by 5,130 years on average, and grow them too deep on hills. A second set of rules is available, but only as an option, and results with today's standard rules must be shown beside it. It starts bogs too late, comes nearer to the mapped amount of bog, and is not shown to beat rainfall on where bogs are. For 6,000 years ago the two sets differ by a factor of three in how much of the land is bog.

#### Can a limit on summer warmth improve the bog map?

*Why we tried it.* Warm summers may be part of what is missing. On the development squares, the map has peat on 46 % of those whose warmest month is 14.5 °C or cooler, and on 2.7 % of the warmer ones. Those warmer squares still hold a tenth of all the mapped peat and a third of England's. Where 600 mm of rain or more is left after evaporation, the map has peat on 52 % of the cooler squares and 9 % of the warmer ones, while wold's standard rules grow bog on 83 % and 63 %. The 14.5 °C is a published limit for blanket bog.

*A trial set of rules with the limit.* It grows about the mapped amount of bog, and its precision (the share of the squares it calls bog that are mapped as peat) is 8 percentage points higher than for the wettest squares (`experiments/thin_floor.yaml`).

*Growing the peat does not help to locate bogs.* A simple rule does better without growing any peat. It takes rain less evaporation, and how well the slope drains, on ground below the same temperature limit. Its precision is 1.4 to 1.6 points higher than the trial set's.

*A second trial, with one drainage speed for all hillsides.* This used a single measured speed of 6.0 m a day everywhere (`HILL_K`), kept watertight ground watertight, and removed a sudden change of speed at 200 m altitude (`experiments/hill_drain.yaml`).

- It removes most of the excess bog on steep, cool slopes. On slopes over 20° bog falls from 62 % to 26 %, or to 15 % if drainage down slopes is also doubled (`double_slope`), against 14 % mapped.
- It still meets all three marks for Britain in every run: 16.2 to 16.3 % bog, and 8.0 to 8.3 points ahead of the wettest squares.
- It is still 1.4 to 1.8 points behind the simple rule, and keeps about 133 squares' worth of peat on squares that are warmer than 14.5 °C today.
- Counting only squares that are cool today, a later comparison puts it 1.0 to 1.5 points ahead of the simple rule. That is too uncertain to call (−5.2 to +7.8).
- If the watertight layer is allowed to leak 0.2 mm a day, the estimates on all squares favour the model, by 0.6 to 0.9 points, or 2.1 to 3.1 with `double_slope`. But the amount of bog then falls below the mapped amount, to 11 to 14 %.

*The option `cool` is not one of these trial sets.* It is the standard rules plus the temperature limit. It lacks the trial's slow-draining layer under hill soil, its erosion of peat and its five parts to a square. It beats the wettest squares by 3.5 to 4.0 points. But it grows bog on 25 % of the ground where 17 % is mapped, and is 5 to 6 points behind the simple rule with the same limit. It is not a default.

#### A test in Norway

Britain cannot prove the temperature limit. The limit was taken from a world map that includes Britain, and in Britain warm, flat ground is also farmed ground. So we fixed our predictions for southern Norway before opening NIBIO's AR50 map of mires there (`experiments/norway_bogs.yaml`).

- *Wet ground.* On the 1,493 squares with at least 1,000 mm of rain a year, the trial with slow hillside drainage picked ground that is 8.0 to 8.1 % mapped mire. That beats an equal area of the wettest ground by 5.2 percentage points in all three runs (5th to 95th percentiles over 50 km blocks, +2.6 to +9.1 across the runs). Without the summer limit the share fell to 6.4 to 6.6 %.
- *Too much bog.* The trial grew bog on 14.5 % of this wet ground, where AR50 maps 6.8 % as mire.
- *Drier ground.* On the 427 drier squares it grew none by the scoring rule, where 5.3 % is mapped.

The map counts all kinds of mire, not only bog. This map has now been used and cannot serve as a fresh test of location again. The other trial, with 6.0 m a day everywhere, was not part of the one scoring that was agreed.

#### Other known problems

**The start of a bog cannot be dated at 1 km.** Two cores from the same bog differ by 2,300 years, by dates in the development set. Only the share of bogs that had begun by a given date can be asked, and wold has too many beginning early.

**The rivers of the drowned land failed their test.** Where there is now sea, wold uses today's seabed as the ground and draws rivers from its shape. A quarter of their length lies near a mapped old channel, where chance gives a fifth and three fifths was required. *No river, lake or crossing in the drowned land should be believed.*

**Wet soils on clay are missing,** and for wells the water table does worse than a plain guess (10.5).

**Floodplains go into winter too dry** (`GAP 25`). Groundwater does not flow from square to square, and no water rises from gravel or chalk under a floodplain.

**In map runs through time, nothing keeps water at the level of the sea or of the river.** Single places have two rules for this that map runs through time do not use. For maps of today's ground they have been the default since 26 December 2026 (`shore`), if the run is given the river lines. Without them, by the model's own rules, tidal valley floors are 0.9 m too deep in summer and riverbanks 0.4. No measured water level has tested this. In runs through time they would raise the water in tidal valley floors by 0.2 m in summer. They would change banks by 0.1 m or less, except tidal banks in winters of the distant past, which would be 0.6 m drier (5.4.1).

**The ground does not change in runs of today.** Rivers do not move, soil does not form and terrain is today's at every date. Only peat, silt and the sea change, and only in runs through time.

**Each habitat in a square has only one height and one soil depth.** The effect of this on the woods is not known.

**Most of the single-place results come from twelve squares, chosen by hand.** They cannot speak for Britain.

**There are no animals and no people**, by design. A Britain without people has no waste water from towns in its rivers, no drains, no flood banks and no embanked fens, while every measurement here comes from a Britain that has them.

### 12.1 The full list of gaps

| | Gap | Why it matters | What would settle it | How much it moves |
|---|---|---|---|---|
| **GAP 1** | **What level the river's water is measured from.** Bank heights are from the water on the day of survey, probably below mean flow. The surveys' dates and depths cannot say by how much. | Every height over the water may be too large. | River levels from gauges on the survey dates, at sites near gauges. | 5 to 7 % of a bank's height if surveys met half the mean flow, 14 to 20 % at a fifth (`bank_level.py`). |
| **GAP 2** | **How much water the stream lends.** Runs with trees limit it to what the stream carries. On a map that water may go to the whole square; in a single place to a share of it, which rests on two assumed numbers. | It holds up forest on low, dry ground: exactly where losses are smallest. | Water levels in wells at several distances from a lowland river, in a dry summer. | Reach moves floodplain water by 0.1 m on maps (`map_shore.py`). With trees, Wicken loses a third of its basal area with plentiful seed under the limit, Holkham and Newark under 5 % (`bank_steps.py`). |
| **GAP 3** | **Flood depth has no sourced coefficient.** $h = 1.0\,A^{0.3}$; the paper it comes from says only "in proportion". | It sets the floodplain's area, and so where trees meet flood water. For the Trent it gives 15 m. | Compare floodplain area with open maps. BGS alluvium is already an input, so it would be a consistency check, not a test. The Environment Agency's flood zones would be a test. | At Newark, 344 against 7,914 km² of drained land gives a floodplain of 72 against 84 % of the cell. |
| **GAP 4** | **What feeds a fen.** Open bogs and fens hold their water up by default; bog peat under trees does not. One number, 10 mm a month, stands for the water every fen gets. In truth it is a property of the place: chalk springs, the level of the river or outfall, the land draining into the fen. With the table limited, the fen also gets no more than the stream in its own cell carries, about 9 mm a month in summer at Wicken, though a real fen is fed by its whole feeding ground: the area of chalk or upland that drains to it, how much of that rain reaches it underground, and how steadily. No water levels held by people, no drains or pumps. | The supply decides whether a fen is wet: under forest, 10 mm a month leaves the summer table 0.7 m down at Wicken, 40 mm leaves it 0.14 m. Winters are 0.33 m too dry against Wicken's wells. Drained fenland is wrong. In bogs, water almost never stands at the surface near channels, as it really does. | A water level that can be set, and where that water comes from. For bogs: the slope that drives water through the loose peat, and a peat map that finds raised bogs. | Wicken: 0.70, 0.30 or 0.14 m down in summer at 10, 20 or 40 mm a month (`fens.py`); 1.36, 0.65 or 0.35 m when the stream limits it (`fen_wet.yaml`). Six more bogs: means within 0.09 m with all three switches, up to 0.52 m out with the floor alone (`bogs.py`). |
| **GAP 5** | Water a soil holds: default 150 mm a metre is assumed; the measured table has no scatter and no forest soils; stones unknown. | It moves how often drought stops growth as much as the choice of soil model. | Measured profiles under old woodland, with stones. | With measured storage no dry lowland place loses clearly more than 5 % of its basal area to dry years (`storage.py`). Stones not run. |
| GAP 6 | One height for each habitat in a cell, and one flat water table under them all. What this does to the drought index is not known. | Where the mean stands near the edge of the roots' reach, it gets the drought wrong. | Three or 20 bands on the four habitats that move, with trees; lidar terrain in England. | None at this version. |
| GAP 7 | The river under a bank does not move by default. A monthly level can be passed in. Flood days are one number for all rivers, 2 on the bank from Nixon (1959) and 2.2 on the floodplain from gauges. As an option (`river_floods`), each square's bank and floodplain take the days of its own largest river. | High banks may be dry in summer. Bare-chalk streams stand over their natural 1.5-year bank for weeks while flashy rivers top it for a couple of days. | Summer flows that include deep groundwater; then trees. | Without trees, a moving river makes a third of years too dry for alder on Newark's 2.9 m bank, and changes six lower banks hardly at all (`river_stage.py`). An opt-in rule (`rivers.flood_days`) from bare chalk, basin runoff and capped floodplain share cuts spent-gauge median error from 1.51× (old bedrock-chalk rule) and 1.48× (one number) to 1.35× (0.75 of the absolute log error of one number, 90% area bootstrap 0.57–1.14 for the unrounded fit, building, `river_width_floods.yaml`). Dropping chalk wins on median error (0.70 against 0.76 unrounded) but loses on mean error (0.83 against 0.80). Within a factor of two the full rule slips to 75.3% from 76.4% for one number. Handed to trees square by square, the option gives an error of 1.38× against 1.48× on the same spent gauges (0.81 of the log error, 90% 0.56–1.22). It puts 22% of Britain's bank and floodplain above 3.5 days a year, the least flood limit any tree in weald has, and 5% above 10. There weald's woods lose beech and lime; on floodplains above 30 days alder and white willow gain (building, `river_floods_ground.yaml`). |
| GAP 8 | Soil depth: 1.5 m falling with slope. No survey. Maps of the thickness of loose deposits do not tell it: they count deposits, not soil. | Sets storage everywhere, above all in the hills. | An open map of soil depth or stoniness. | Scaling mineral slopes by the soil parent material map's depth class (as an option, covering 35 % of British land against 6 % on bare chalk and limestone alone) failed its pre-set marks on 1,962 development soil pits, where depth-to-rock error rose from 0.024 to 0.085 m (0.061 to 0.122 m on chalk and 0.043 to 0.126 m on limestone) and the rule was dropped by those marks (`thin_soils.yaml`). Those pits lean deep because rock is rarely recorded, whereas auger borings lean thin; on 49,952 development auger borings, the same scaling cuts mean depth error from 0.224 to 0.188 m against 0.215 m for one depth (already recorded in `thin_soils.yaml`), though bare coal-bearing rock worsens from 0.137 to 0.302 m (`soil_depth_panel.yaml`). Across 141 development basins in a simulated dry year under local temperature evaporation, mapped depth lowers forest demand met by 1.8 to 1.9 percentage points with uniform storage and 1.5 to 1.6 points with moderate texture storage; without chalk's deep rock store, mapped depth with moderate storage lies 1.1 to 1.5 percentage points below uniform slope depth (leave-region-out range −2.3 to −0.2 points), more than offsetting texture storage alone. When bare chalk keeps its deep rock store, mapped depth still lowers dry-year forest demand met by 1.3 to 1.5 points against slope depth, while the net change against uniform slope depth shrinks to −0.3 to −0.7 points (leave-region-out range −1.6 to +0.5 points, sign not settled). Summer flow errors are no better than, or within 0.02 mm of, a constant median (`soil_depth_panel.yaml`). |
| GAP 9 | Texture from the parent material map, which names one soil for each square kilometre. Banks and floodplains are always silt loam. | Sets rise from the water table: from 1 m, silt loam lifts 8 mm a day, clay 2.5, sand 0.2. | The National Soil Map, now open, weighed by its borings. In WoSIS the public build files have only eight fine profiles measured through 30 cm and labelled circa 100 m by one survey. Three may have coordinates rounded to minutes. At 20 cm the fine count is still eight (`texture_support.yaml`, `texture_depth.yaml`). Across three build surveys, fine topsoil identifies eight of 17 fine subsoils at 60 to 90 cm in separate samples, none of three in NSIS. Copying topsoil gets 28 of 41 classes right against 26 from survey alone, a gain of zero to five if one square is dropped from the scores (`texture_below.yaml`, `texture_blocks.yaml`). Even a match can hide a large difference in maximum rise. In one of 32 build profiles at a gap of 1 m, the model gives 8.45 mm a day for silt loam and 0.72 for the loam beneath it though both count as medium. Across those 32, copying topsoil predicts maximum rise about as well as the pooled median. With 2 mm a day left to meet, copying cuts mean absolute error in modelled supply from 0.66 to 0.33 mm a day (`texture_rise.yaml`, `texture_demand.yaml`). Restoring nine omitted pairs with every substitution of engine textures for the two missing classes keeps that gain positive. At half a metre all textures meet this demand. At 1.5 and 2 m the gain can reverse at high demand (`texture_missing.yaml`). At 1 m and 2 mm a day, using the median for the correct topsoil group instead of copying the detailed texture adds 0.19 to 0.58 mm a day of error across the 41 pairs, or 0.12 to 0.72 when one square is dropped (`texture_groups.yaml`). At 1 m and 2 mm a day, using outside medians for both guesses, detailed topsoil names save 0.044 to 0.428 mm a day against three groups. Three names occur only once. Detailed names have at most ten matches outside the square. Dropping a square shifts the range to −0.026 to 0.664 (`texture_detail.yaml`). | The right one of three groups at 74 % of measured topsoils; always saying coarse gives 79 %. On a separate building sample of 28,511 auger borings clear of grid edges, the map gets 33 % right against 23 % for coarse and 71 % for fine. Field names give the groups here (`auger_texture.yaml`). Giving clay priority where the map mentions it raises the score to 55 %. It finds more fine soils but fewer coarse and medium ones (`clay_first.yaml`). The default still gives mineral soils 150 mm per metre. With storage by texture and moderate subsoil structure, forest meets about 1.3 percentage points more of its demand in a simulated dry year. With poor structure it meets about 0.6 points less (`storage_panel.yaml`). |
| GAP 10 | Rise never refills the soil, and waterlogging never slows evaporation. | Soils near water may dry too soon; wet ground may draw too much. | A two-way exchange between table and soil, against a groundwater site. | Unknown. |
| GAP 11 | **What a forest loses, against open ground.** Leaves catch 30 % of rain, for every tree and month. Moor loses what short grass would. | Too little or too much water in every wooded hill stream. | More pairs of forest and moor, with what grows at each height. | On one Scottish pair of streams, Balquhidder, the model has the forest losing more than the moor and the gauges have it losing less. A rule by type of tree did no better. |
| GAP 12 | Departures of one kind of evaporation (Penman-Monteith) on the mean of another (Thornthwaite), wherever a run asks for warmth, and for peat grown through time. | Dry years may be too dry or not dry enough. | Peat grown on the FAO-56 form as well, once its ground drains rightly. | Dry summers of the 1950s to 2020s differ by under 0.04 between the two records. The mean moves more: 80 to 140 mm a year too much on hills by Thornthwaite's. Water takes the FAO-56 form since 31 December 2026. Peat does not, as bogs grown on it spread over 35 % of ground for 28, where 17.2 is mapped (`evaporation_peat.yaml`). |
| GAP 13 | Acidity: dissolved organic carbon from a European fit; starting carbonate, dust and organic carbon assumed; one constant fixed at 8 °C; no podzols. | Lowland sand ends one to two pH units too high. | Measured dissolved carbon under heath or pine on sand. | 20 mg/l more carbon turns Thursley acid under pine (`acidity.py`). |
| GAP 14 | wold and weald each hold a copy of the same numbers. Only the one-store bucket is compared by a test. | The copies can drift apart unseen. | One more test, in wold. | Unknown. |
| GAP 15 | **The water table fails against wells.** One drainage time and yield by soil stand for every rock, and the table is flat across each square. Habitat areas are not compared with any measurement. | At Newark the table adds a quarter to the basal area; on other ground it matters little. | Shallow tubes in soil, not boreholes in rock, which are dug where water is deep and include confined artesian wells (9 of 19 build and 10 of 23 test wells under 1 m). | Class of depth right at 72 % of 330 wells, where always saying deep gives 75 %; yearly swings a quarter to three quarters of those measured. A sloped table by rock (`table_shape="sloped"`, off) brings depth class from 68 % (flat, by rock) to 71 % (74 % from mapped rivers), no better than the default, and puts chalk, limestone and sandstone swings within 1.5× (`sloped_table.yaml`). |
| GAP 16 | Only recorded years ever come, dealt in runs of five: 1950 to 2025 at single places, 1971 to 2010 on maps. | A drought or storm worse than the record never happens, though in centuries it would. | A longer record or a climate model's many years. | Unknown for trees. |
| GAP 17 | Assumed limits inside the code: rivers matched within 150 m, base status half rock and half cover, and the like. | Each is small; together unknown. | They are recorded in `tables/rules.md`; vary the ones that matter. | Unknown. |
| GAP 18 | Sources cited through other works, marked `unread` or `secondhand` in the tables. | A misquoted constant would pass every test. | Check the originals, first Gardner 1958, Brutsaert 2008, Hey and Thorne 1986. | Unknown. |
| GAP 19 | The width rule gives about half the mapped width on two upland streams. | Bank height goes with width, so banks there are up to a third too low. | Mapped width where there is mapped water, or measured British bankfull width. | Banks at Carrifran and Moor House: 0.85 and 0.70 m, against 1.07 and 1.00 from mapped width. An opt-in bankfull rule fitted to 983 RHS build sites (`rivers.bankfull_width`, `habitat.channel_width(..., rule="rhs")`) lifts bankfull within-1.5× from 50 % to 62 % (CV) and 66 % (spent), fixes small-stream (`<10 km²`) median bias from 0.51–0.55× to 0.96–1.03×, cuts Check 1.6 river-level miss on build lidar from 0.594 to 0.563 m, and puts those two upland banks at 1.06 and 0.95 m (`river_width_floods.yaml`). |
| GAP 20 | **Bogs the map misses.** The cover map calls Portmoak Moss gravel and Auchencorth Moss till, two of the six bogs tested. Rain above evaporation is all that tells bog from fen. | A missed bog is dry ground in the model, open to trees. | A second open peat map. Never landsim's peat-map holdout: it must not be used to mend or to judge this. | Without its bog water, Auchencorth's table is 19 m down, against 0.04 m measured. |
| GAP 21 | **Wind has no shelter by default, and its level is of the calmer recent decades.** Hills raise the wind but never lower it unless `gust_shelter` is given. The rise of 1.04 was set against records from 1995 onward. | Glens may be too windy, and gusts of the 1981 to 2010 climate too weak. | The frozen candidate (rise 1.10, shelter 0.15) scored once on the held-back MIDAS stations, and a decision on which decades the storm climate stands for. | On quality-controlled MIDAS records at 66 British lowland development stations (whole records, a median of 32 years), the default is 2.8 % low on average and holds 40 stations within 10 % at both ten and fifty years. On the years of the 1981 to 2010 climate it is 7.1 % low and holds 10 of 21 stations, where the candidate holds 17 with a root mean square log error of 0.083 against 0.113. On 1999 to 2024 the default holds 36 of 48 stations (error 0.084) and the candidate 26 (0.101). At 23 stations, both gusts and hourly means covered at least 80 % of each half-year for at least 12 years on each side of 1995. Comparing averages of annual maxima from 1995 onward with earlier averages, the median decline across stations was 5.6 % for gusts and 5.0 % for hourly means. The older curves may cover windier decades. We have yet to match their years or check the readings taken by eye. Shelter leaves 12 of the 21 climate stations unchanged because their ground does not lower the wind. With the present wind map and spread and no coastal adjustment, even the best common rise misses by at least 11.7 % at one of those 12, against a mark of 10 %. On whole records the same lower bound is 21.9 % across 36 of 66 stations. The leftover error shows no step with distance to the sea under the unmodified map. Pooled across all 66 stations gusts rise from the calm to the windy regions 0.67 times as fast as the map and hourly means 1.04 times. Controlling for distance to the sea halves that extreme gust-over-mean gap to −0.18 (90 % interval −0.37 to +0.01) and puts both gusts and hourly means at 0.53 among the 31 coastal stations within five kilometres of the sea, though a gap of −0.36 remains on the 13 coastal stations of the climate panel: coastal smoothness is a plausible partial explanation alongside over-contrast in the wind map, without settling the cause. Flattening that contrast with fixed regional turbulence (`gust_shake_wind=24`, off by default) cuts the candidate's error on the climate years from 0.083 to 0.072 (90 % paired station interval −0.021 to +0.0005, just including zero) and holds 18 of 21 stations; on 1999 to 2024 the release default remains better (0.084 and 36 of 48 against 0.097 and 33 at rise 1.10), and at the worst of the 66 stations, Wisley, gusts are 29 % too strong instead of 25 %. Adding nearest or upwind coastal exposure on top of `gust_shake_wind=24` does not reliably lower 50-year error on the development panels (`midas_gusts.yaml`, `low_gusts.yaml`). |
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

None of these rules is a default. Each entry says what the rule gave and why it is off. A name in brackets with two dashes is an option of `experiments/switches.py`, which runs single places; one without is an argument of the Python function. The rest are in `experiments/`.

### 13.1 Evaporation and rain

**Evaporation from sunshine, humidity, wind and temperature** (FAO-56). *Taken up as the default for water on 31 December 2026 (`sun_default.yaml`); it stays off for peat grown through time.*

- *In its favour.* It gives yearly evaporation within 7 % at 50 weather stations at every height, where Thornthwaite's formula is up to 18 % too high on hills. Yearly river flow comes within a tenth of the measured value at 48 % of the gauges of the development set, up from 32 %.
- *Why it is off for peat.* Bogs grown with it spread too far (`evaporation_peat.yaml`). The standard bog rules then put bog on 35 % of ground instead of 28 %, and the second set on 22.5 % instead of 15.4 %, where 17.2 % is mapped. Nearly all of the rise is in the north.
- *A second fault behind it.* Thornthwaite's excess had hidden another error. On northern hills the median distance to a stream is 408 m in wold, where it is 132 m on the map. The bogs' own loss of water to the air is not the cause. With both errors corrected, the second set of rules covers 17.7 to 18.4 % of ground, about the right amount. But its bogs are no better located than the wettest squares. Improving that will need water held in the soil above the rock (`GAP 29`, `north_bogs.yaml`).
- *Effect on trees.* This is not an obstacle. Over 300 years and three random seeds, weald's woods changed by more than chance only at Rannoch: pine from 6.4 to 5.1 m² a hectare, alder from 0.7 to 2.4, oak from 2.4 to 3.0. With the corrected fen rule (5.4) the two formulas do equally well at the wells, and soil moisture at 43 stations follows the year better, with a correlation of 0.96 against 0.93 (`evaporation_again.yaml`).
- *What it costs.* Summer water on floodplains fits worse: 0.52 m off over five sites, against 0.42 (`sun_wet_ground.yaml`).

**Wider variation of rain between years** (`--rain-swing`). It corrects TerraClimate's spread at gauges. It is not needed with the Met Office's grid, and is up to a fifth too wide where the spread was already right (`rain_swing.yaml`).

**Forest water by type of tree**, with separate figures for needles and broad leaves for the rain they catch and the water they give off. We tried two such rules at the paired streams at Balquhidder, one forested and one moor. Neither came nearer the measurements than using one share of rain for all trees. Dropped.

**Snow by single days** (`snow="drawn_days"`). It gives the right number of days of lying snow up to 400 m. But the coldest rivers get worse: wrong by a factor of 1.29, from 1.27 (`snow_days.yaml`).

### 13.2 Water in the ground

**A water table that depends on the rock** (`rock_table`, and `table_shape="sloped"`). Two versions were tried, one flat across the square and one sloped.

- *The flat version* gave the right yearly rise and fall on four rocks of five in an earlier trial. But the share of wells placed in the right depth class fell to 68 %, from 72 % for the version scored in this report (`rock_water.yaml`).
- *The sloped version* is within a factor of 1.5 for the yearly rise and fall on three rocks of five in the test set. Fixing the water table to the level of the stream (`table_shape="sloped"`, `ROCK_WATER_SLOPED`) recovers the depth class: 4.3 points better on the development set (3.6 with its yields fitted elsewhere), and 2.7 points better on the test set, to 71 %. That becomes 74 % using mapped rivers, and is 71.5 % even with the old yields. It also puts chalk's specific yield within the range of Allen et al. 1997 (0.024). And it takes back the extra wetness that the flat version adds to chalk valley floors (0.44 to 0.06, where the default gives 0.07), which no measurement has tested (`sloped_table.yaml`).
- *Why both are off.* Even the sloped version is below always saying "deep" (75 %). Its depth at shallow test wells is no nearer than with the flat one: the median summer error is 1.67 m against 1.53, and the mean is 0.03 less, which is within chance. On clay rocks the yearly rise and fall is 2.0 times the measured one in the test set. Also, 10 of 23 test wells under 1 m are artesian, meaning that water rises in them under pressure. Shallow wells in the soil itself are needed before the default can change.

**Water held up by the subsoil** (`perch`). It adds little to what the share of ground held up by its subsoil says by itself, with no water calculated. It makes rivers no better, and the leak that it needs is 100 to 1,000 times smaller than those measured near the surface (`perched.yaml`).

**Seepage at the foot of slopes.** It makes wet ground less well located: 3.3 times better than chance at finding fen, down from 4.2. Dropped (`seepage.yaml`).

**Texture rules for how much water a soil holds.** Five rules are wrong by 44 to 60 mm a metre. Using 150 mm everywhere is wrong by 40, so 150 mm stays (`water_held.yaml`).

### 13.3 Floods and floodplains

**A flood that soaks the soil** (`--flood-soak`). With 20 steps a month, winter water at Wicken rises to 0.06 m from 0.32, where 0.11 is measured, and summer water to 0.27 from 0.48, where 0.48 is measured. Where water can pass through the base of the soil it changes no season by more than 0.02 m, so on gravel it cannot replace water coming up from below. There has been no fair run with trees yet, because with one step a month a flood counts as a whole month of water at the surface (`flood_soak.yaml`, `GAP 26`).

**An open base over chalk, sand and gravel** (`through`), so that water can pass between floodplain soil and the ground below, with the river's height taken from bankfull flows measured at 141 gauges. With 20 steps a month it is nearer the measurements than a watertight base at both sites, in both seasons:

| Site | Season | With an open base, m | Measured, m |
|---|---|---|---|
| Hunworth | three summers | 0.26, 0.42 and 0.53 | 0.10, 0.33 and 0.57 |
| Boxford | summer | 0.49 | 0.18 |
| Boxford | winter | 0.20 | 0.11 |

It is off because of its effect under weald's trees: the floodplain at Upavon, on chalk, goes from 15 m²/ha led by alder to 42 led by beech (`bench_floor.yaml`). Its own test, at another meadow, has not been read.

**Hollows on floodplains.** Closed hollows are 8 % of floodplain and 0.21 m deep, measured on 10 m terrain. Not yet run with trees (`backswamps.yaml`).

**Flood days by rock and season.** No better than one number on gauges kept back for testing. Dropped (`floods.yaml`).

**Season of floods by size of river basin.** Winter has 0.91 of flood days in basins under 50 km² and 0.90 in those over 1,000, so a single number is kept (`flood_season.yaml`).

**Great floods that back up side streams** (branch `backwater`). By the Thames it finds 77 % of mapped river silt, up from 62. But it calls 23 % of that land floodplain, and only 27 % of that is silt (`store_recut.yaml`).

### 13.4 Peat

**Peat on wet hills** (`--peat hill`). It finds 60 % of mapped peat, up from 32, but only 68 % of what it calls peat is correct, down from 83. The marks were 80 and 70 %.

**Peat that spreads over neighbouring ground.** Bogs start nearer the measured dates, but the map, the order in which bogs begin and the depth are no better. Kept as an experiment (`bog_history.yaml`).

### 13.5 Terrain and rivers

**Heights from lidar** for cells under 1 km in England (`ea_lidar`). It corrects crags, so that slope in the Lake District is nearer the truth. But it shows today's drained and embanked plain: on the Humber, floodplain falls from 81 to 52 % of the box and wetness rises by 21 % (`lidar_cells.yaml`).

**A light smoothing of flat ground** before slope is calculated, using a bell curve half a pixel wide that fades out by a slope of 3 degrees (`flat_slope.yaml`).

- *What it gave.* On 65 development squares, low ground goes from 1.23 to 1.06 times lidar's slope, and the median error of a pixel from 0.149 to 0.123 degrees.
- *Why it is off.* It changes other kinds of ground by up to 2.4 %, where 1 % was allowed, and on chalk it moves them away from lidar. The squares kept to judge it have not been read. It will be taken up again only if the national store is remade for another reason.

**Rivers that follow the terrain** (`follow="terrain"`). This gives a better floodplain by the Thames, 71 % of its silt. But great rivers ran backwards: 2.9 % of length was against the map's arrows where flow is over 10 m³/s (`river_arrows.yaml`).

**Rivers of the drowned land from the shape of the seabed.** 27 % of their length is near a mapped old channel, against 21 % when they are shifted at random. The mark was 60 %. The old channels of the North Sea are buried (`drowned_rivers.yaml`).

**Valley floors under dammed lakes,** restored by a rule. The median reservoir gets 0.37 of its known volume. The mark was 0.67 to 1.5, so the ground there stays flat (`drowned_valleys.yaml`).

## 14. Using it

**The code runs on macOS and Linux with Python 3.12 or later.** This describes version 0.1.0:

```sh
uv add wold-ground   # or: pip install wold-ground; in Python it is `import wold`
```

**To get the ground of any box of Great Britain** then takes one call, with nothing prepared beforehand:

```python
import wold

ground = wold.britain((520_000, 270_000, 540_000, 290_000))  # whole kilometres on the National Grid
fields = ground.forcing(range(1))
```

It reads the published data, `fergusfettes/wold-gb` on Hugging Face, and only the blocks that the box touches. It asks for the data release that this version of wold was made with, `v1`, so the same wold gives the same ground; `version="main"` is the newest. The river lines are downloaded once and kept.

**To make your own store from the maps** takes a copy of the source and [uv](https://docs.astral.sh/uv/). This needs no account and no large file:

```sh
git clone https://github.com/FergusFettes/wold && cd wold
uv sync
uv run wold cut --crs EPSG:32632 --bbox 575000 5180000 585000 5190000 --res 500 --habitats mosaic --use water= --out out/first
uv run --with matplotlib python scripts/picture.py out/first out/first.png
```

This downloads about 80 MB for ten kilometres around Davos, makes a store from it, and draws its heights, habitats and water. `docs/first-picture.md` continues with a piece of Britain.

### 14.1 The commands

| Command | What it does |
|---|---|
| `wold raw` | lists every raw map, how large it is and how to get it; `wold raw britain` downloads those that may be downloaded, 2.8 GB |
| `wold sources` | lists sources, versions and licences |
| `wold cut` | makes a store for a box. `wold cut -h` names every option |
| `wold recut` | makes a store again from its own manifest, and lists what differs |
| `wold peat` | grows Britain's peat through 11,700 years |
| `wold provenance` | writes the tables of rules and numbers |
| `wold cards` | runs the checks of chapter 10. `--build` leaves the test sets unopened |
| `wold release` | assembles, checks and describes a release of data |

`wold cards` needs the tables of measurements in `checks/data`, most of which are not in the public copy (appendix D). The automatic tests need none.

HadUK-Grid needs a free account at CEDA. Without one, `--use climate=chelsa_v21` uses CHELSA's climate instead.

### 14.2 From Python

`import wold` gives everything that will be kept stable; `docs/public.md` has a line on each name. First make a store, here ten kilometres of low ground south of the Humber, from maps that `wold raw britain` has downloaded:

```sh
uv run wold cut --bbox 480000 418000 490000 428000 --res 500 --habitats mosaic --use climate=chelsa_v21 --out out/humber
```

Then read a box of it and calculate its water for an average year:

```python
import wold

tile = wold.fetch((480000, 418000, 490000, 428000), root="out/humber")
places, fields = wold.read_cells("out/humber", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]  # m under the ground: (runs, places, habitats, months)
```

In both squares the water in the valley floor is 0.3 to 0.4 m down in January and 2.2 to 2.4 m in August. A habitat that a square does not have reads `nan`.

**A run over a map of today's ground** (`wold.MapGround`) should be given the national river lines as `rivers`. The option `shore` is then on by default: riverbanks follow the river's level, and the water table under tidal ground is kept at or above sea level. Without the river lines, by the model's own rules, summer water is 0.4 to 0.9 m too deep on tidal floodplain and valley floor, and 0.4 m too deep under riverbanks (section 5.4.1). Runs through time leave `shore` off.

`wold.britain` does both by itself.

**Data with named axes.** `wold.datasets` returns a store, its water in the average year or the output of a run as xarray datasets, and writes one field as a GeoTIFF for a map program:

```python
water = wold.datasets.average_water("out/humber")
water.water_depth.sel({"class": "floodplain", "month": 8})
wold.datasets.to_geotiff(water.water_depth, "depth.tif", water.crs)
```

**To connect your own model,** use any `LivingGround` (9.3).

A store can also be read from a web address: `fetch` then downloads only the blocks it needs.

### 14.3 The licence follows from the data

**The licence is worked out, not typed in.** Each source in the registry carries its own licence, read on the maker's page, with the day it was read. When a store is made, the program works out the licence of the result from the sources used and writes it into the store with the credits. It refuses a mix that no licence allows, such as share-alike with non-commercial (`wold.licence`).

- *The national store of this report* carries CC BY 4.0 with the credits of its ten sources, listed in Appendix C.
- *A source with unclear terms* counts as closed. It may be used, if asked for, on the machine that holds it, and anything made with it says so.
- *The national river lines* carry CC BY 4.0 with the credits of six sources.
- *The code* is under Apache 2.0. That does not cover the data.

### 14.4 What is not published

| What | Why |
|---|---|
| river gauges' flows (National River Flow Archive) | its terms do not let them be passed on. Scores and credits are given |
| single soil pits of LandIS, and tables of them | withheld by our choice, not by its terms; the portal gives them. Scores and credit are given |
| soil profiles of the SPADE collection within WoSIS | for non-commercial use only. The rest of WoSIS is open, CC BY 3.0 or 4.0 by profile |
| stores with a depth to bedrock from the BGS thickness model | for non-commercial use only |
| stores with drowned land | a guess (section 8.3) |
| runs on two past climates whose makers state no terms | no permission. No figure from them is in this report |
| data kept back for tests not yet made | a test whose answers have been read is no test |

`wold release build` makes one folder for each kind of licence. `wold release check` looks for closed sources, personal names, keys and home folders before anything may be published. `wold release publish FOLDER OWNER/NAME v1` works only for a person at a keyboard; `--update` adds the next version to an existing repository. A published version never changes.

## Appendix A. Every rule

This list is made from the records that the code is tested against, in the order of the code, and keeps their wording. File names under `experiments/` and `checks/` point to how a rule was made, what was expected and what came out.

Readers for two climates whose makers state no terms are in the code and are not described here.

**synthetic hillslope drainage** (published; read: standard). `S dh/dt = d/dx (K(x) b dh/dx), h(0) = 0, dh/dx(L) = 0, slowest rate for uniform K = K b (pi / (2 L))² / S` *Source:* standard. finite volumes with half-cell resistances in series at each face, solved by mode expansion for uniform or varying conductivity.

**synthetic water pulse** (prior; read: own). `fraction up to x = (1 + u + sin(pi u)/pi)/2, u = (x - centre)/half-width clipped to [-1, 1]` *Source:* synthetic initial condition. the same volume at every resolution.

**slope** (published; read: standard). `slope = atan(sqrt((dz/dx)^2 + (dz/dy)^2)), central differences` *Source:* standard. slope of each fine pixel.

**soil depth by slope** (prior; read: source). `depth = soil_max_m * exp(-slope / soil_slope_deg)` *Source:* landsim, rule t0. shape from landsim, whose own scale differs; the largest depth is assumed. A mapped depth to bedrock caps it.

**yearly runoff** (published; read: secondhand). `Q = P - P / (1 + (P / PET)^n)^(1/n)` *Source:* Turc 1954 and Pike 1964, neither held. Turc is quoted as leaving the power open, n = 3 or may be 2; wold takes 2, and puts Thornthwaite evaporation in it. sizes rivers and wetness only; the engine has its own water balance.

**channel width** (adapted; read: secondhand). `W = width_coef * sqrt(bankfull_x_mean * Q_mean) (rule="hey", default); or W = bankfull_at_mean * Q_mean^bankfull_exp (rule="rhs", opt-in)` *Source:* Hey and Thorne 1986; opt-in rule fitted to 983 River Habitat Survey build sites (experiments/river_width_floods.yaml). default takes bankfull flow as a fixed multiple of the mean; opt-in rhs rule uses measured British bankfull width.

**bank height** (measured; read: source). `H = bank_top_coef * max(W, bank_top_min_width_m)^bank_top_exponent` *Source:* River Habitat Survey (Environment Agency). fitted in experiments/bank_height.py to half the least modified sites, tested on the rest.

**height over the water** (adapted; read: unread). `height = max(z - channel level + H * max(1 - W / terrain spacing, 0), 0)` *Source:* height above nearest drainage: Nobre et al. 2011, doi 10.1016/j.jhydrol.2011.03.051. use the evened or raw channel level before clipping negative heights. Mapped water has no bank correction.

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

**warming at fixed relative humidity** (prior; read: none). `ea(T + change) = ea(T) es(T + change) / es(T), or keep ea fixed` Scenario assumption at monthly mean temperature. Keep daily range, wind and sunshine fixed. Rain stays fixed unless scaled separately for an average year. Use FAO-56 for both scenarios..

**potential evaporation from sun, damp and wind** (published; read: source). `PET = (0.408 D (Rn - G) + g 900 / (T + 273) u2 (es - ea)) / (D + g (1 + 0.34 u2)), each month` *Source:* Allen et al. 1998, FAO Irrigation and Drainage Paper 56, eqs. 6 to 8, 11 to 13, 35, 37 to 40, 43 and 47. used for the national river lines (evaporation from sun, damp and wind); an option elsewhere. The paper's page shows its equations as pictures, so the numbers are checked by its worked example 17, which the code repeats. The share of clear sky is held over 0.3, for months with hardly any sun.

**averages of the air carried over land the sea has taken** (measured; read: data). `layer = sum(w layer_i) + rise (height - sum(w height_i)), w = 1 / distance squared over the 30 nearest squares under 200 m; rise by a plane through east, north and height fitted within 100 km` *Source:* own. tried by hiding belts of today's coast (experiments/drowned_air.yaml): the year's evaporation comes out 2.4 % off in the middle within 25 km of the sea, 3.2 % within 50 and 2.5 % in the east, for 4.0, 5.4 and 3.5 % by the nearest square. The numbers in it were chosen and not tuned.

**drawn weather** (adapted; read: source). `T = T_mean + dT(year); P = P_mean * rP(year); PET = PET_mean * rPET(year)` *Source:* TerraClimate (Abatzoglou et al. 2018). runs of five recorded years dealt out without repeats, each month's trend removed. TerraClimate's PET is Penman-Monteith; its ratios are put on a Thornthwaite mean.

**canopy, rain caught and demand** (adapted; read: source). `I = interception * c * P; D = d * max(PET - I, 0); d = open_demand + (1 - open_demand) c` *Source:* ForClim, Huber 2019 ch. 2; Bugmann 1996. the sources have a closed canopy; the share for open ground is ours. Rain caught is lost whether or not PET allows it.

**snow** (published; read: source). `snow <- snow + share * (P - I) - melt; share by the month's mean: all snow at -1 degC or below, all rain at 3 or above; melts what the melt rule allows` *Source:* ForClim, Huber 2019 ch. 2. ForClim's limits.

**snow by drawn days** (adapted; read: source). `share = E[f(T) (1 + rain_warmth (T - t))], f all snow at -1 degC and none at 3, T normal round the month with spread day_spread` *Source:* ForClim, Huber 2019 ch. 2. an option. The limits are ForClim's, laid on days. The spread and the rain are measured at stations; nothing is fitted to snow (experiments/snow_days.yaml).

**snow on exposed ground and in hollows** (prior; read: own). `Draw daily temperature spells (AR(1) persistence 0.77, spread 2.7 degC) and daily rain fractions by warmth (with optional wet-day spells). Scale wind exposure from (1 + gust_height z) max(1 + hill_shear hill_lift, 0) between flat-ground 200 and 400 m bounds (reducing to the elevation ramp when hill_lift is zero or absent). Move fresh snow from open ground into sheltered hollows (0.25 of area) up to a relief limit, suppressed under canopy cover; snow_patches also supports an experimental exposed-ground extra-thaw multiplier. Count snow-lying days on the exposed patch (>= 1 mm water).` *Source:* experiments/snow_drifts.yaml. Opt-in engine rules snow="drifts" and snow="drifts_wet", plus snow="drifts_bursts" and snow="drifts_spells" with independent gamma weights on wet days (off by default); release default remains snow="month_mean". The drifts_joined option uses the same exponential weights as drifts_spells and extends the same wetness rank repeat probability across month ends (experiments/snow_build.yaml). Temperature persistence, rain-warmth table and wet-day chance bounds are measured at MIDAS build stations (experiments/day_spread.py, experiments/day_rain.py); altitude and terrain wind factors reuse gust_height (BS EN 1991-1-4) and hill_shear (Taylor & Lee 1984); using negative lift for valley shelter is our extension. Multiplying the two factors may count height twice. The snow_excess_wind prior applies the terrain factor to wind above the 200 m threshold alone before clipping, so terrain cannot start drifting below that height (experiments/snow_build.yaml). Area split, default transfer, relief, wet-day persistence and flat-ground exposure bounds are priors. The snow_rain_heat prior lets liquid rain at air temperature cool to freezing on each patch. It may double count heat implicit in the degree-day rate. The snow_daylight prior multiplies both melt rates by mid-month daylight hours (sources.climate.day_length) divided by 12. The snow_drift_melt multiplier speeds thaw in hollows until both patches have equal snow water. The alternative snow_spare_thaw uses only the unused ordinary melt on exposed ground, scaled by the ratio of open to sheltered area and capped at one extra hollow melt rate. Both this cap and doubling the rate are sensitivity priors (experiments/snow_build.yaml). The optional snow_retention holds liquid melt separately on each patch up to a fraction of remaining solid snow water, without refreezing. The 5% trial is a prior. The optional snow_taper reduces transfer linearly from full at freezing to zero at the rain threshold, a prior for sticky wet snow. The snow_transfer setting scales the share moved at full exposure. The optional 0.7 transfer is fitted on build snow cover (experiments/snow_build.yaml)..

**days drawn within a month** (fitted; read: own). `x = r z + sqrt(1 - r^2) y, y two AR(1) runs added, z the day's warmth, r by month; rain of a day goes as max(x + Q(f), 0)^p, f = 1 - exp(-a (P / days)^b), Q the normal quantile; scaled so that the month's rain stays` *Source:* experiments/drawn_days.yaml. an option, snow="drifts_drawn", and the public drawn_days; the release default has no days. A day's rain as the part of a hidden normal series over a level is an old idea in weather generators; that the level goes by the month's rain is measured at open MIDAS and COSMOS-UK stations. Places share one run of weather.

**worse years than recorded** (prior; read: none). `a year in the worst twentieth in one of five ways has its departures multiplied by Q(p) / mean Q over its rank, Q a generalised extreme value curve with the record's L-moments` an option, off. It failed on build and test spans (experiments/worse_years.yaml).

**snowmelt** (published; read: source). `M = (melt_open - melt_shade * canopy) * days * E[max(T, 0)], T normal round the month with spread day_spread` *Source:* Kuusisto 1980. the old rule, melt="forclim": 0.5 mm a degree-day over -1 degC, and all that is left from 5.5 degC (Huber 2019).

**one soil store** (published; read: source). `E = min(supply_max_mm W / Wmax, D); W <- min(W + P - I - E, Wmax)` *Source:* Bugmann 1996 pp. 2060-2061; Huber 2019 ch. 2 eqs. 1-9. levels simple (a month at a step, as the source) and fine (20 steps).

**water from under the soil** (adapted; read: secondhand). `dW/dt = P - D until `free` mm are gone, then P - D W / (Wmax - free); what is over Wmax drains; rain P and demand D even over the step, solved exactly` *Source:* Wellings 1984; Wellings and Bell 1980; Roberts and Rosier 1994. option `deep`, off by default; on slopes of chalk bare of drift, and by name of clay and sand at two ends. Full use to 187 mm is measured under grass and barley; that use then falls in a straight line is assumed, and the authors found no rule. experiments/deep_store.yaml.

**rain past a soil not yet full** (prior; read: own). `drain = max(P - D, 0) (W / Wmax)^passes besides what is over Wmax; only the rest of the rain enters the store` *Source:* experiments/rain_passes.yaml. off by default (`passes`). GR4J's form for small rains, with 2 for the power (Perrin and others 2003, eq. 3; checked by the project's librarian). Foretold, then met on 96 English rivers with their own crops and towns; no gain on wells, and little at Wicken.

**two soil layers** (prior; read: secondhand). `each layer gives all that is asked until half empty, then in proportion to what is left; the top is asked first, for its share of roots` *Source:* shape as in FAO-56 (eq. 84 idea); root share from Jackson et al. 1996. level detailed, 20 steps a month; what the top cannot give is asked of the layer below. With `share_draw` over 0 (off by default) each layer gives by its share of roots, and one makes up for the other only until that share of all roots has water (experiments/deep_draw.yaml). With `share_climb` too, water climbing from the table goes only to the roots it reaches, out of their own share (experiments/deep_climb.yaml). By default rain spills before roots draw, so a full soil drains a step's rain less the evaporation of the step before; `roots_first` (off by default) mends the order (experiments/roots_first.yaml).

**drought index** (adapted; read: source). `index = sum(E) / sum(D) over months of 5.5 degC or more` *Source:* Bugmann 1996 eq. 6, which gives the shortfall over the whole year; here the share met, in months of 5.5 degC or more, as Huber 2019. the water that rises from the table counts as drawn.

**water table** (adapted; read: secondhand). `dS/dt = gain - S / recession_days; level over the stream = S / (1000 Sy) (flat) or (S / (1000 Sy)) * (z / mean_z) for S > 0 (sloped)` *Source:* Brutsaert 2008. one store a place. By default flat; with table_shape="sloped" pinned at the stream (0) and rising proportionally with height over the stream so area-weighted mean equals S / (1000 Sy) and all habitats saturate together at S_top; under tidal ground only what stands over the sea rises so. Below stream level the stream feeds the ground, without limit unless the level is limited.

**stream lends what it carries** (prior; read: none). `lent = min(near S / recession_days, flow left this month), S below the stream; the bank takes its share of the flow first` level limited, not the default. The flow and the share of land near the stream come from outside.

**floor that holds water up** (prior; read: none). `held += drainage - rise - held (1 - exp(-days / seep_days)), at most 1000 Sy base; soil below its surface is refilled from it` only where a place gives a depth for the floor, or is open bog. What passes the ground surface runs off.

**loose surface peat** (adapted; read: source). `Sy = 0.40 at the surface, in a line to the peat below at 0.15 m; side-flow T = 10^(2.91 - 14.1 z) m2 a day, leaving as pi^2 T h / (4 L^2) + T s / L, where L is twice the mean distance to a channel and s the slope` *Source:* van der Schaaf 1999, sections 6.2 and 6.3, appendix D. only over a floor, and only where a place gives a mean distance. Measured on two Irish raised bogs.

**bog moss dries** (adapted; read: secondhand). `demand x 0.70 while water is more than 0.15 m down` *Source:* Schouwenaars 1990. only over a floor, and only where a place says its cover is moss. A single step, from a lysimeter test on Sphagnum papillosum.

**what counts as open bog** (prior; read: none). `peat on the map, and rain > potential evaporation in the average year; no trees, and a water table in every run` the default. It then gets a floor at the foot of the soil, loose surface peat, moss, and peat's own storage and conductivity.

**mean travel under uniform recharge** (prior; read: own). `double_slope uses 2s in the slope term for loose peat and slabs, keeping L in mound flow` integration only. Water travelling downslope from uniformly distributed starting points travels L/2 on average.

**soil over full ground** (adapted; read: own). `a floor at the foot of the soil; water over it leaves in Sy / (K (pi^2 D / (4 L^2) + s / S)), S the slope_length where given or L, L the local slab_length where given or twice the mean distance to a channel, D the soil, s the slope` only where a place says it drains too slowly for its rain (`tight`). The drainage time of a slab beside a stream, and Darcy's law down the same strip. With side_passes (off by default), what leaves sideways over any shut floor (bog, fen, floodplain, ground too slow for its rain) goes to the next ground down, with `downhill`, or to the stream, and not to the place's water table (experiments/side_flow.yaml).

**tight layer in the subsoil** (adapted; read: own). `water stands on the layer; K_layer t sinks to the table, the rest leaves in Sy / (K (pi^2 D / (4 L^2) + s / S)), over the surface it runs off. D the soil over the layer, S the slope_length where given or L, L the local slab_length where given or twice the mean distance to a channel, s the slope` off unless a place names the layer, its depth and its leak (`engine.site.parted`). Darcy's law down through the layer at a gradient of one. With pressure_leak (off by default), add saturated thickness divided by D to that gradient. This assumes a freely draining layer of thickness D (prior, experiments/pressure_leak.yaml). With spill_last (off by default), rain comes evenly through a step and the leak and sideways flow are taken as it comes, solved exactly, before the rest spills; otherwise a step's rain lands at once and spills first (experiments/spill_last.yaml). With within_step beside it (off by default), over any floor but loose peat, a step's rain fills the soil before any drains, and soil under water takes back what roots draw as they draw it and less as the level falls, in small parts of the step; otherwise it takes back all it lacks as the step begins (experiments/take_back.yaml). With split_soil (off by default), soil over a layer shallower than its foot is a store of its own, which fills and drains onto the layer, and below it only the leak wets the soil. Roots draw on each part by its fullness and its share of the roots, by the root depth curve (experiments/split_soil.yaml).

**slope feeds its foot** (prior; read: own). `what runs off over a floor, or sideways over a tight layer, goes in the same step to the next kind of ground down that the place has, over all its land; what the water table gives the stream is spread over floodplain, valley floor and lower slope, and floors there take what they have room for. With bypass_perch a tight layer takes none of this deep flow. All unused water goes to the stream` *Source:* experiments/slope_wells.yaml and experiments/bypass_perch.yaml. off by default (`downhill`). The kinds of ground stand for a slope from top to foot, each giving all it sheds to the one below. Tried on 12 wells of one hillside, of levels read before; not yet confirmed on another.

**fen** (prior; read: secondhand). `low ground on mapped peat that is not bog: a floor at the foot of the soil with no leak, and up to 10 mm a month from the stream while there is room` *Source:* Holman et al. 2026, lowland peat review pp. 23 to 31; Wheeler et al. 2004 pp. 40 to 61. the default; `fen=False` turns it off. Any cover, where a water table is on. Water over the surface runs off.

**nitrogen by ground** (prior; read: none). `low, middle and high for the surface layer, or for the rock where none is mapped; river-laid on banks and floodplains; peat by whether it is bog` offered to weald, which decides what it does to growth. wold follows no nitrogen.

**rise from the water table** (published; read: secondhand). `q = Ks (pi / (n sin(pi / n)) * hb / z)^n, n = 2 + 3 lambda, at most Ks` *Source:* Gardner 1958. the formula agrees with a numerical integral, in a test. Rise meets demand; it never refills the soil.

**river under the bank** (prior; read: none). `level = stage under the riverbank, 0 unless given` level river. The bank draws on and drains to the river. A monthly stage can be passed in; nothing does so by default.

**roots under water** (adapted; read: source). `wetness = root_beta^(100 z), z the depth to water` *Source:* Jackson et al. 1996 table 1. the share of roots below the water table stands for waterlogging; it does not slow evaporation. A broadleaf forest's roots under every cover, unless `roots` is `cover` (off by default), which gives grass without crowns a grassland's (experiments/grass_roots.yaml).

**water a soil holds** (published; read: source). `mm = 10 (percent (1 - stones) + hard_stone stones) depth` *Source:* Agricultural Land Classification JP069, 2025, tables 14 and 15. the engine uses the measured table for mineral soils when awc_structure names the subsoil structure. It assumes no stones and the same texture throughout. The default stays at 150 mm per metre.

**soil texture** (prior; read: none). `by cover, else rock; riverbank and floodplain silt loam` peat is given the texture of silt loam.

**rain that swings as gauges do** (measured; read: own). `r = max(1 + k (r - 1), 0), then each calendar month set back to its mean; k = 1.27 April to September, 1.23 October to March` an option, off. Set on 8 old Met Office stations; on 7 others the spread is 1.01 and 1.06 of the gauge, from 0.80 and 0.87 (experiments/rain_swing.yaml).

**held floodplain water** (adapted; read: own). `a floor at the foot of floodplain soil; water over it leaves to the river in 4 Sy L^2 / (pi^2 K D), L half the width of the floodplain, D the soil. The width is the share of floodplain in the 1 km square round the cell, one stream to a square` the default; `held_floodplain=False` turns it off. The drainage time of a slab beside a stream. Against soil tubes beside rivers it missed by 0.36 m on test, where the table alone missed by 2.0 (experiments/floodplain_level.yaml). Many of those tubes were dry; counted as at least that deep, 0.42 and 0.49 (experiments/dry_tubes.yaml). With `through` set and `upward_floor=True` (off by default), water enters from `head` below when the floodplain drops under it and never drains down through the floor (experiments/bare_chalk_floor.yaml).

**winter rain held up by the subsoil** (prior; read: none). `share held = 1 - (1 - a)(1 - b): a the part of the conductivities measured in the subsoil that are under the spare rain of December to March, b the same for the drift below it, or the rock where no drift is mapped; each taken as log-normal` an option, off: a map of what holds rain up, not of wet winters. Checked, not fitted, on 2,531 building pits of the National Soil Inventory, England and Wales: ranks the gleyed at 0.650, where 0.5 is luck, and holds water on 0.25 of the ground at pits of which 0.42 are gleyed. It passes its mark on where and fails its mark on how much (experiments/winter_held.yaml).

**water held on a layer in hill soil** (measured; read: source). `share of the ground over a layer leaking under l mm a day = the normal curve of (log l - log middle - PERCH_SLOPE x tangent of slope) / PERCH_SPREAD, told at the leaks of PERCH_LEAKS; the layer at PERCH_DEPTH_M, and the water over it the engine's own` *Source:* the soil map of Scotland at 1:250,000; pits and borings over 200 m (experiments/hill_held.yaml). an option, off. Bare chalk gets no layer (experiments/perched_chalk.yaml). Fitted to held hill soils, gleys and peaty gleyed podzols, on building squares and told on squares held back: rain and slope miss by 0.84 of one share's and rank at 0.685; the kind of ground adds 0.022 of the miss, -0.024 to 0.060, so the slope fit reads no other ground. The engine holds water within 0.4 m in winter up to a leak of 1.36 times the year's spare rain as printed, which reads low and is nearer 1.5, putting the map's half-held rain at a leak nearer 1.2 than 1 mm a day. On borings of England and Wales that level holds 0.09 to 0.18 too much ground, so the middle is carried as a band, which covers the 1.2 (experiments/hill_ground.yaml, hill_held.yaml). No peat map set it, and Scotland's cannot judge it, being drawn in part from the same soils.

**median leak by ground** (prior; read: none). `multiply the median leak before the slope adjustment by 0.5 on till, 2 on bare limestone and mudstone, 1 elsewhere` *Source:* experiments/perched_ground.yaml. An option for hill soil. A winter hydraulic gradient of 0.5 on one till suggested the scale of the contrast (experiments/winter_held.yaml). The reciprocal on bare rock is a guess. The building pits informed the choice of ground types (experiments/perched_ground.yaml).

**likely gleyed ground** (prior; read: none). `rank of the share held up (rule above) + rank of the spare rain of December to March over the tangent of the slope, both among all of Britain's mineral ground; wet from the cut up` optional gley_rule="likely" in engine.site (Places.gleyed, default "none") and MapGround (storm anchorage gleyed share, default "mapped"), computed from the store's part_slope with cell mean slope fallback where all parts are missing; changes no water in wold. Short of its own mark on how much is wet, and Scotland's level is not known. On development soil pits (n=2,496) it reaches rank score 0.675 (recall 0.527, specificity 0.736 at share >= 0.5), on 54,547 development auger borings weighted rank score 0.664 (group 7 recall 0.525, group 8 recall 0.570, specificity 0.723), and on 68 public CC-BY WoSIS development profiles lifts Check 4.1 gleyed recall from 0.000 to 0.500 while lowering deep recall from 0.951 to 0.634; raw Brier scores stay above constant base rates because deterministic thresholding per fifth is overconfident at 0 and 1 (experiments/gley_panel.yaml).

**fine cells by the square** (prior; read: none). `ground of each kind in a square is the mean of its cells by area, texture and rock the commonest; bog and fen that cover part of it are ground of their own; each cell has the water that its kind of ground has in the square` ground water passes between the kinds of ground of one square and not from place to place: worked by themselves, cells of 100 m dry a valley floor by 0.34 m (experiments/cell_rivers.yaml).

**hill peat** (measured; read: own). `share = clip((rain - evaporation - 800) / 400) * clip((16 - slope) / 8), on whole habitats, wettest first` an option, off. Chosen on build squares of the peat maps; as a step it finds 60 % and is 68 % right on test (experiments/peat_map.yaml).

**depth of peat** (measured; read: own). `1.6 m under 10 m above the sea, 0.65 m where the geology maps peat, 0.2 m elsewhere` stands apart: no store reads it yet. Middles of the build half of England's peat depth survey; on test off by a factor of 1.65 in the middle, 2.5 on low ground (check 2.5).

**clay where named** (prior; read: own). `when clay is mentioned and a texture is known, use the first name if clay or clay loam, else clay loam` optional clay_first, judged on build auger borings (experiments/clay_first.yaml).

**mapped soil depth** (prior; read: secondhand). `mineral slope depth * THIN[depth_class] / soil_max_m; peat, water, riverbanks and floodplains unchanged` optional depth_rule="mapped" in engine.site and thin="mapped" in MapGround, off by default; failed pre-set depth-to-rock marks on 1,962 build soil pits (miss 0.024 to 0.085 m, chalk 0.061 to 0.122 m; pits lean deep; dropped by those marks in experiments/thin_soils.yaml), while cutting depth miss on 49,952 build auger borings from 0.224 to 0.188 m (already recorded in experiments/thin_soils.yaml; borings lean thin); also scored on build soil-pit available water and 141 build basins (experiments/soil_depth_panel.yaml).

**soil texture as named** (measured; read: own). `the coarsest texture named where yearly rain > COARSE_RAIN_MM, else the first; the lookup where none is named` the default. Chosen on soil profiles; on others the right group for 0.74, the lookup 0.33 (check 4.2).

**organic acids** (published; read: source). `A = m DOC / (1 + 10^(pK - pH)), pK = a + b pH + c pH^2` *Source:* Mapping Manual eq. 5.47 after Oliver et al. 1983; or Santore et al. 1995. two sets of constants; oliver is the default.

**bases carried by water** (published; read: source). `BC = HCO3 + organic anions - H - Al, plus sea salt and strong acid` *Source:* VSD, Posch et al. 2003. the carbonic constant is for 8 degC at every place.

**exchange sites** (published; read: source). `BS = 1 / (1 + (K_H [H] + K_Al [Al]^(1/3)) / sqrt([BC]))  (Gapon)` *Source:* VSD, Posch et al. 2003. the pH at which held, leached and taken bases add up, by bisection.

**calcite** (published; read: source). `soil pH never passes that of water in balance with calcite` *Source:* Plummer and Busenberg 1982. the four constants read in Plummer and Busenberg 1982; they match PHREEQC's wateq4f.dat.

**soil chemistry of a texture** (published; read: source). `density and exchange capacity from clay and carbon; weathering = 500 (class - 0.5)` *Source:* Posch et al. 2003 eqs. 5.1 and 5.2 (density, exchange capacity); Mapping Manual tables 5.13, 5.14. carbon by layer is assumed.

**a year of soil chemistry** (adapted; read: source). `bases + litter + air + weathering + dissolved calcite = held + leached + taken` *Source:* VSD, Posch et al. 2003. litter, uptake, carbonate and two layers are added. Not coupled to the trees.

**pH a laboratory finds** (prior; read: none). `pH after diluting soil water to 2.5 l a kg, base saturation held` a sensitivity, for comparison with measured pH.

**strongest gust in 50 years** (adapted; read: source). `G50 = gust_factor * gust_rise * v_map(x, y) * on_hill(lift, shelter=shelter)  (default);  gust_factor * v_map(x, y) * on_hill(lift, shelter=shelter) * near_sea(coast_km)  (opt-in coast_km);  gust_factor * rise * (v_map(x, y) * near_sea(coast_km) * (1 + hill) + gust_shake * shake_wind) / (1 + gust_shake)  (opt-in shake_wind, near_sea=1 without coast_km)` *Source:* SCI P394 (UK National Annex to BS EN 1991-1-4); BS 6399-2:1997 table 4. a rule for buildings used for trees; the shape of the hill in place of its height rule. Shelter of hollows and another rise can be asked for on a ground (gust_shelter, gust_rise; a candidate of rise 1.10 and shelter 0.15 is frozen for a test look, experiments/midas_gusts.yaml); opt-in coastal exposure from distance to the sea (coast_km) uses BS 6399-2 table 4, but quality-controlled station records show no consistent gain over the frozen rules (experiments/midas_gusts.yaml). Opt-in shake_wind flattens the regional wind-map contrast (slope 0.64 at 24 m/s); across 66 MIDAS build stations 50-year gusts rise 0.67 times as fast as the map and hourly means 1.04 times, while controlling for log distance to the sea halves that extreme gust-over-mean gap to -0.18 (90% interval -0.37 to +0.01; 0.53 for both on the 31 coastal stations alone, though -0.36 remains on the 13 coastal climate stations), making coastal smoothness a plausible partial explanation alongside wind-map over-contrast without settling the cause (even_shake and coast_and_contrast in experiments/midas_gusts.yaml).

**coastal exposure for gusts** (adapted; read: secondhand). `S_b(d) / S_b(100 km), linear in log10(clip(d, 2, 100 km)) through BS 6399-2 table 4 knots at 10 m over country terrain` *Source:* BS 6399-2:1997 table 4. opt-in multiplier passed via coast_km in fifty_year_gust (1.099 at <=2 km, 1.068 at 10 km, 1.000 at >=100 km); tested on 22 British lowland build stations with explicit wind units (experiments/low_gusts.yaml), and on quality-controlled MIDAS records at 66 lowland build stations, where the leftover error is flat against distance to the sea (experiments/midas_gusts.yaml).

**strongest gust in 50 years, by altitude** (adapted; read: source). `G50 = gust_factor * v_map(x, y) * (1 + gust_height * height)` *Source:* SCI P394 (UK National Annex to BS EN 1991-1-4). an option. 28 % too strong above 700 m in Germany (experiments/hill_pairs.yaml).

**flood days of each year** (measured; read: own). `d = d_mean * F^flood_power / mean(F^flood_power), F the flow of October to March` an option. Fitted to 139 English gauges and not tested on others.

**flood days of each month** (adapted; read: own). `d(y, m) = d(y) (flood_winter w_m in October to March, 1 - flood_winter in the rest), w_m = F_m^flood_power over its sum in that half; y from October` an option. Days a year and winter's share are measured at 139 English gauges; that a month counts by the same power as a year is assumed.

**water a flood leaves in the soil** (prior; read: none). `in = min(K d, what soil and the water over the floor lack)` an option. K is the soil's own, wet through, under a head of 1. On riverbank and floodplain only. Booked as taken from the river.

**gust on a hill** (adapted; read: source). `gain = clip(hill_shear * ifft(fft(z) * mean((k.w)^2) / |k|), -shelter, hill_most); G / G_flat = (1 + gain + gust_shake) / (1 + gust_shake)` *Source:* Taylor and Lee 1984; Walmsley et al. 1989. their gain over single hills carried to any land by linear theory (Jackson and Hunt 1975, unread). Stores carry the lift of each habitat, on 200 m squares. Chosen on 13 German hills, right on average on 14 others (experiments/hill_pairs.yaml) Allowing negative lift down to a chosen loss of mean wind (shelter, default zero) is a prior; at MIDAS build stations in hollows it is the direction the records ask for (experiments/midas_gusts.yaml)..

**wind level from yearly peaks** (prior; read: none). `rise = mean over years of mean over reporting stations of observed peak / expected peak at unit rise. Optional tail fit uses mean peak at unit scaling plus (y(0.98) - Euler’s constant) times L2 / ln(2)` Estimate one multiplier for the period with equal weight per year. The mean of a standard Gumbel variable is Euler’s constant. For the optional 50-year fit, estimate L2 as half the mean absolute difference between years at the same station, averaging over common stations then over year pairs. Optional station weights apply within each year and each pair separately. Keep the simulated yearly spread fixed (experiments/midas_gusts.yaml).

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

**river depth** (adapted; read: source). `d = run_at_mean * Qm^depth_exp * S^depth_slope_exp * (Q / Qm)^station_depth_exp, times riffle_share on a riffle` *Source:* form and exponent at a station: Leopold and Maddock 1953; the rest fitted to the River Habitat Survey (experiments/river_size.py). water depth along a run or over a riffle, at any flow. Optional summer fits replace the first three factors with exp(intercept) times powers of mean flow and slope for each section, limiting riffle depth to run depth (experiments/summer_depth.yaml). An experimental riffle fit includes a power of mapped channel width where available. It lost six hits on previously scored sites (experiments/mapped_depth.yaml).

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

**ground at the start** (adapted; read: source). `one flat piece a square on 0.5 m of soil, texture by drift or rock; it drains too slowly for its rain where T tan(slope) / 2L is less than rain less evaporation` *Source:* Swinnen et al. 2019 for the soil; ground too slow for its rain from Darcy's law, own. what bogs start on.

**distance to a channel** (adapted; read: own). `mean over 25 points of a square of the distance to the nearest mapped channel` *Source:* own. how far a bog's water runs. The rivers are today's.

**growth of peat** (adapted; read: source). `made = 0.06006 T^1.134; reaches the water: P exp(-k d z / P); rots by OXIC above the water and ROT in it, both with warmth` *Source:* Swinnen et al. 2019 for growth, rot in air and warmth; Frolking et al. 2010 for litter; Clymo 1984, secondhand, for rot in water. thickens peat between moves of the ground. Keeps too much litter where water stands within 5 cm of the surface (experiments/peat_nation.yaml).

**bog as a class of ground** (prior; read: none). `share of bog = n / parts x the share of the slopes, n the parts that hold peat; its peat and water are those of the n // 2 + 1th wet part, slowest to drain first` *Source:* own. joined runs with peat grown in parts of a square (experiments/bog_class.yaml). A part is bog from 0.1 m until under 0.01 m is left.

**bog by the cell** (prior; read: none). `a cell is bog, whole, while its own peat holds; it takes the peat grown on the 100 m cell it lies in` *Source:* own. joined runs on cells finer than 1 km (experiments/bog_by_cell.yaml).

**litter by plant** (adapted; read: source). `each part m of the litter rots by dm/dt = -k m^2 / m0; way z buried with it: z L / 50 = sum of a ln(1 + k t) / k, so what is left of each is 1 / (1 + k t)` *Source:* Frolking et al. 2010, table 1; Mao et al. 2018, p. 3; Moore et al. 2007, p. 3. option by_plant of a bog run, off. k follows warmth month by month over its sum at Mer Bleue, with no rot in frost.

**litter under water and as roots** (adapted; read: source). `litter kept: P exp(-k d (z + 0.3 x 0.3) / P); a root put x under the surface has z - x + 0.09 m still to go, or 0.09 exp(-(x - z) / 0.3) under the water` *Source:* Frolking et al. 2010, equations 7 and 9, tables 1 and 2, section 2.1. options of a peat run, off (experiments/peat_rules.yaml). Each litter is taken to be buried at the rate of the whole.

**tree anchorage on gley and bog** (adapted; read: source). `gleyed = mapped share on mineral ground, zero on bog. creg_soil = 156.7 / 162 on bog, 1 elsewhere` *Source:* weald processes.rates.CREG_SOIL (Nicoll et al. 2006). Mapped or grown bog stands for deep peat regardless of depth. Use the fine soil map first, then its square, then zero in gaps. Omit gleyed where the whole window lacks data..

**water for trees on a map** (adapted; read: source). `years of water worked with the crowns of the block before; warm and cold month, degree days over 5 and 5.5 degC` *Source:* weald's ground contract. ground for a tree model over a window of the national map.

**water of mapped bog and its stream** (adapted; read: none). `a stream's water = what comes from upstream + the bog's shed x its share of the land; the rest of the square is worked on its own land alone` *Source:* own. on where rivers are given; bog_water=False is without. Mapped bog gets the engine, slope and distance to a stream that grown bog has, and the depth of soil the store gives it (experiments/bog_water.yaml). Not tested against wells or rivers.

**water of squares on finer cells** (prior; read: none). `a cell takes the water of its own kind of ground in its square; tas = its climate + LAPSE x (its height - the evened mean of its square); a square's parts that are bog lie on the cells that hold the same place in the order of slope` *Source:* own. a window on cells finer than 1 km, by name (experiments/arran_cells.yaml). Ground water passes between kinds of ground of a square and not between cells. Land from the sea comes with soil of no age, and grows a bog no sooner after than its square did from bare ground.

**land the sea has taken** (prior; read: none). `own height and drift; slopes, soil and rock of one of the 30 squares of the lowland nearest in slope on the same drift` *Source:* own. a guess by name, in a store of its own that is not passed on.

**flood days of the river in a square** (measured; read: own). `flood_days of bank and floodplain = rivers.flood_days(bare chalk, runoff, floodplain share), each the mean over the whole basin of the largest river in the square` *Source:* experiments/river_floods_ground.yaml. off by default (river_floods). Squares whose river drains under FLOOD_KM2, or whose basin is not on the map, keep the one number of their class. April to September takes 1 minus flood_winter_share of annual days on land. The rule was fitted on English gauges and is lent to Scotland and Wales.

**water handed down the river** (prior; read: none). `what a square may take in a month = what those above it had, less what they took, plus what they gave, over its own land` *Source:* own. a month of water balance along the net of squares, with no days on the way.

**the sea behind the rivers** (adapted; read: source). `level = mean sea level + POND * SPRING * the moon's tide; a river stands at it where every bed between it and the sea lies below. Silt fills what it stands over at SILT_M * exp(-far / SILT_E_M) a year` *Source:* Bradley et al. 2011 and Ward et al. 2016 in PALTIDE, Scourse et al. 2024; the backing up is landsim hydro.coastal_stage. an option of the fens' run, off (experiments/peat_sea.yaml). Beds and ground are today's, the silt and peat laid since in them, unless `laid_since` takes them off. By the name `shore` a map run also takes the change of this level since today as that of the mean sea, any change of the tide in it.

**bogs and fens through time** (adapted; read: own). `every EVERY years: YEARS years of water on the ground as it stands, then the peat of that time` *Source:* own. peat from bare soil to today. Bogs start too early; fens lie where the caller says. With monthly_rot, off, old peat rots at each month’s warmth and exposure (experiments/monthly_rot.yaml). With bound_peat, an experimental prior, the loose litter path ends at the bog floor and months below it count as exposure of the whole column. With `warmest`, off, no litter is kept while the warmest month is over it. With `closes`, off, what a tight layer lets down falls evenly to nothing over so much peat; it did not help the place of bogs (experiments/thin_floor.yaml). With `clog_ratio`, off, young hillside conductivity relaxes asymptotically toward `side_k` instead of pure exponential decay; with `raw_k`, off, mineral soil before `BOG_M` uses that initial litter rot rate instead of `LITTER_K`; with `spread_parts`, off, bog spreads laterally across ordered terrain parts carrying only leftover interval time after a crossing. With `spread_timed`, off, linear net growth (a prior) also limits travel to time after local establishment. With `spread_wet`, off, the wet share of eligible terrain scales front speed (rejected prior). With `spread_retreat`, off, dry years in the receiving part undo unfinished spread at a fraction of the wet advance rate (prior). With `start_band`, off, fresh input below BOG_M and front speed fall linearly to zero over a summer temperature band below `warmest` (prior, experiments/bog_starts.yaml).

**lateral spread of bog** (published; read: source). `m a year = exp(a + b_s * slope_deg + b_f * fines_pct + b_l * lat) / 100` *Source:* Juselius-Rajamaki et al. 2023, table 3 (27 mire margins in Finland, 61.8 to 69.3 N, CC BY). lateral paludification speed used when `spread_parts` couples ordered terrain parts inside a square (experiments/bog_starts.yaml).

**ground a stream feeds** (prior; read: none). `L = sqrt(K * DEEP_M * SEASON_D / yield); near = mean over 50 m pixels of exp(-distance to the nearest stream / L), less the riverbank share` *Source:* own; the reach of a change of level in ground of diffusivity K D / S after time t. the share of the land that may draw on its stream, at the levels limited and lent.

**seasons of a stream** (measured; read: own). `flow of a month = mean flow of the lines * runoff of 100 squares spread over the country that month / their mean, three years to settle` *Source:* experiments/dry_months.py. one swing for every stream, for its own land alone leaves a stream of the dry east too little in summer.

**bankfull flow by chalk, basin area and slope** (measured; read: own). `bankfull / mean flow = 1 + (R - 1) * (area / reference area)^a * (slope / reference slope)^b, where R varies linearly (or geometrically when `geometric` is true) with chalk share between the two supplied ratios` *Source:* experiments/gravel_floor.yaml, experiments/bankfull_shape.yaml and experiments/bare_chalk_floor.yaml. The first building trial used all-chalk bedrock ratios from gravel_floor and fitted the two powers on build gauges whose slope the map shows; slope came out at 0 and area did not help on areas left out, so neither power was adopted. Replacing all chalk with bare chalk (excluding confining drift, BARE_CHALK_BANKFULL = 7.7 to 1.95 from build medians) cuts mean error on 81 spent gauges from 0.336 to 0.299 (linear) or 0.303 (geometric) mean-flow depths, with 90% area-bootstrap deltas strictly below zero. Only three build gauges set the chalk end. Linear bare chalk improves five of fifteen spent areas and fares slightly worse on build. Neither bare rule beats all chalk on the six floodplains with upward flow at twenty steps..

**springs on chalk floodplains** (prior; read: own). `through = soil conductivity K on floodplain over local chalk and zero elsewhere. With tight cover and a limit use open_share * K + (1 - open_share) * min(K, tight_mm)` *Source:* experiments/upward_wood.yaml. An optional restriction on upward flow. The choice of chalk was fitted to building results. It retains support at Hunworth, Boxford and Upavon while excluding the gravel and sandstone where the simulated woods thinned. Local rock alone cannot tell us where springs rise. The optional limit uses the same cover classes as bare_chalk and a user-supplied conductivity. A user may leave a fraction of tight ground open in parallel under the same head. The fraction is assumed (experiments/bare_chalk_floor.yaml).

**ground water under a plain** (published; read: standard). `river below the plain = deep * (bankfull^b - (roughness * Q/Qm)^b); the ground water follows it by exp(-t / lag), lag = 4 S b2 / (pi2 T)` *Source:* the slowest term of drainage from a strip between two streams, standard; experiments/gravel_floor.yaml. For an open floor (off by default). The optional monthly mean integrates the exponential over each month at constant river stage and carries the end level into the next month (experiments/bare_chalk_floor.yaml). Optional seasonal channel roughness multiplies Manning's n relative to the bare winter channel (experiments/boxford_stage.yaml).

**warmth and rain on the coast that HadUK-Grid leaves out** (measured; read: data). `as averages of the air carried over land the sea has taken, for monthly warmth and rain; no rain under nil` *Source:* own. option `coast` of a store's cut and of the river lines', off by default. For the rivers the daily range of warmth is carried too, for the good and bad years alone (experiments/coast_air.yaml). 4,880 hidden coastal squares miss the year's rain by 30 mm and its warmth by 0.06 K, for 149 and 0.36 by CHELSA (experiments/coast_rain.yaml). Squares with little land lie further out than any hidden one.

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
| root_beta_grass | 0.943 | published | source | Jackson et al. 1996 table 1, temperate grassland |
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
| summer_run_log | -1.62249233 | measured | source | measured: log run depth in m at unit flow and slope, 240 summer build runs without reported ponding (Environment Agency River Habitat Survey, OGL v3, experiments/summer_depth.yaml) |
| summer_run_flow | 0.16075641 | measured | source | measured: as summer_run_log, exponent on mean flow in m3/s |
| summer_run_slope | -0.16567745 | measured | source | measured: as summer_run_log, exponent on slope |
| summer_riffle_log | -0.86323078 | measured | source | measured: as summer_run_log, 365 riffles |
| summer_riffle_flow | 0.25586961 | measured | source | measured: as summer_riffle_log, exponent on mean flow in m3/s |
| summer_riffle_slope | 0.08859797 | measured | source | measured: as summer_riffle_log, exponent on slope |
| mapped_riffle_log | -0.25847395 | measured | source | measured: experimental summer fit on 223 mapped riffles, experiments/mapped_depth.yaml |
| mapped_riffle_flow | 0.34143238 | measured | source | measured: as mapped_riffle_log, exponent on mean flow in m3/s |
| mapped_riffle_slope | 0.1077887 | measured | source | measured: as mapped_riffle_log, exponent on slope |
| mapped_riffle_width | -0.22193719 | measured | source | measured: as mapped_riffle_log, exponent on mapped width in m |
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
| engine.days.WET_MEMORY | in the code | fitted | own | likeness of the next day's wetness, in passing weather and in settled spells | experiments/drawn_days.yaml |
| engine.days.WET_SETTLED | 0.19 | fitted | own | share of the hidden wetness's variance that is settled spells | experiments/drawn_days.yaml |
| engine.days.WET_DAYS | in the code | fitted | own | a and b of the share of days with rain, by the month's mm a day | experiments/drawn_days.yaml |
| engine.days.WET_POWER | 1.9 | fitted | own | power by which rain grows with wetness over the level | experiments/drawn_days.yaml |
| engine.days.WET_WARM | in the code | fitted | own | likeness of wetness and warmth within a month: mean, swing, and months before mid January of its peak | experiments/drawn_days.yaml |
| engine.days.BACK_DAYS | 88 | prior | own | days of the past that count in the hidden wetness; older days weigh under 1e-5 | experiments/drawn_days.yaml |
| engine.water.BURST_PERSIST | 0.25 | prior | own | chance of repeating the wetness rank for drifts_bursts | experiments/daily_weather.yaml |
| engine.water.SPELL_SHAPE | 1.0 | fitted | own | gamma shape for drifts_spells and drifts_joined selected on MIDAS build stations | experiments/rain_spells.yaml |
| engine.water.BURST_SHAPE | 0.5 | prior | own | gamma shape for drifts_bursts wet-day amounts before monthly normalisation | experiments/daily_weather.yaml |
| engine.water.SNOW_WET_PERSIST | 0.5 | prior | own | chance of repeating yesterday wetness rank within a month for drifts_wet and drifts_spells, also across months for drifts_joined | experiments/snow_drifts.yaml |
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
| rivernet.FLOOD_KM2 | 10.0 | prior | none | km2, the least basin whose flood days are told; the least gauge behind the rule drains 10.5 | checks/data/flood_basins.csv |
| rivernet.KNOWN | 0.9 | prior | none | least share of a basin whose ground must be on the map | own |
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
| sources.records.GRID_REACH_M | 15000 | prior | none | m, how far a point may take its rain from the 5 km grid |  |
| sources.records.ISLAND_REACH_M | 75000 | prior | none | m, how far an island may take the good and bad years of the coast |  |
| sources.records.REACH | 3 | prior | none | nodes to look outward for land when the nearest is sea |  |
| habitat.CLASSES | in the code | prior | none | wetness, flood days, soil depth and scour by class | bank scour: Janes et al. 2017; bank flood days: Nixon 1959, p. 162 |
| engine.core.ROOTS_FIRST | in the code | prior | own | names of where roots draw before two-layer soil spills |  |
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
| engine.storm.COAST_KM | in the code | published | secondhand | distances to the sea for country-terrain coastal exposure at 10 m, km | BS 6399-2:1997 table 4 |
| engine.storm.COAST_EXPOSURE | in the code | adapted | secondhand | 10 m country-terrain gust factor S_b over its >=100 km inland value (1.78, 1.73, 1.62 over 1.62) | BS 6399-2:1997 table 4 |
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
| 2.2 | Open Government Licence v3: Natural England 2025 (England Peat Map), NatureScot (Carbon and Peatland 2016, James Hutton Institute). Peatlands of Wales, Welsh Government 2022. © Crown copyright. Mapping derived from soils data © Cranfield University (NSRI) and for the Controller of HMSO 2020 © Crown copyright 2020. Contains OS data © Crown copyright and database right 2020. Contains Natural Resources Wales information © Natural Resources Wales and Database Right. Contains data from BGS © UKRI. All rights Reserved. Licensed under the Open Government Licence v3.0. Changed: share of each 1 km square with an evidence score of 2 or more |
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

**Frozen evaluation.** The scores in chapters 1 and 10 are the recorded evaluation of the earlier model tagged `report-1` (commit `e07dedc8e5e597a854ce7eddcc1e817ce8364e7c` in the rewritten history). The run record at `2fb40e4cbcf49905bea18aaa278af6b6663c5f35` has identical model source and the check-data changes. The public table of scores is `checks/freeze.yaml`. The internal `checks/test_halves.yaml` records the earlier scorings and original commit IDs. The fine grid, deep and thin stores, and later defaults have their own evidence where discussed. The frozen scores do not measure them; section 2.5 lists each with its evidence. The tree results of 11.2 are older than the freeze. They are summaries kept from earlier versions of wold's water and of weald's tree rules, and cannot be made again from this version.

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
| Development set of an observational check | `wold cards 2.4 --build`, for example | Required observations and splits, where access is available |

**What the public copy leaves out.** Some figures require inputs beyond the plotted PNGs and summary CSVs. In particular the CSV beside a map may give totals or a transect only. Individual soil pits, some historical climate runs, and the test and sealed observations stay outside the export. Published scores for those checks are evidence records. An experiment may refer to a withheld script or input. Its command and access are given in the source record when available.

The test sets are not to be scored again, because this report has already used them. `--build` leaves them unopened. The tag `report-1` has no such flag, and its plain `wold cards` opens them.

**One check was altered after the frozen run.** Check 1.6 scored the river's bed as each pixel has it, 0.78 m, which is the score in this report. The store uses beds smoothed along the river, which gave 0.66 m in the same run, and the check now scores those. It fails either way.

## Appendix E. Words

| Word | Meaning here |
|---|---|
| base status | how limy the ground is, a score from 0, acid, to 1, chalk |
| basal area | the combined cross-section of the tree trunks on a hectare, m²; a measure of how much wood stands |
| bog, fen | peat fed by rain alone; peat fed by a river or springs |
| BP | "before present": years before 1950 |
| clayey, sandy, loamy | the three groups of soil texture used in the checks |
| conductivity | how fast water moves through ground, m a day or m/s |
| default, optional | a default rule runs unless told otherwise; an optional rule has to be asked for |
| development set, test set, sealed set | places divided at random: to make rules on, to score them on, and to leave unopened. The code and the experiment records call them the building, test and sealed parts |
| drought index | water that roots drew divided by the water plants could have used, 0 to 1, in months of 5.5 °C or more; 1 is no drought |
| gauge | a station that measures the flow of a river, or rain |
| gleyed | of soil: waterlogged for long enough each year to lose its rust colour |
| habitat | one of eight kinds of ground in a square, by height above the stream and slope |
| judged by | what a check measures wold against |
| lidar | ground height measured by laser from the air |
| median | the middle value of a list put in order; the records call it "the middle" |
| peat found, correct | the share of mapped peat that is found (recall), and the share of what is called peat that is mapped as peat (precision) |
| percentage point | the difference between two percentages: from 40 % to 45 % is 5 points |
| potential evaporation | what well-watered short grass would lose, by a formula, mm |
| river lines | the published file of river pixels with their flow in each month |
| scour | a flood strips the ground and its trees |
| simplest rule | the plain guess that a score is compared with: one number for every place, the commonest class, or chance |
| specific yield | the share of the ground's volume that drains when the water falls |
| store | the folder of files that holds every square's ground and climate |
| transmissivity | how much water a metre's width of ground passes sideways, m² a day |
| trial sites | twelve squares of 1 km used to try rules with trees |
| water table | the level below which the ground is full of water |
| wetness | the share of roots that lie below the water |

## References

Works are listed by the name they go by in the text. *Read* says how we read each one: the source itself, part of it, as data, or only through another work. The list serves both the main report and the methods supplement; many of the works are cited only in the supplement, its tables or its gap register.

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
