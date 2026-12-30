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

{{trust}}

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
- **Drained, embanked or pumped land.** The model includes no drains, embankments or pumps ([`GAP 4`](../gaps.md)).
- **Soil pH on lowland sand.** The model fails there: the site at Thursley ends at pH 6.1 under pine, where British heath soils measure 4 to 5 (`GAP 13`).
- **A forecast for a given year.** Weather is drawn at random from the record.
- **The age of a bog, or the presence of bog in a past century, as a fact** (section 8.1).

### 1.4 How much of it is assumed

About half the rules, numbers and lookup tables have no source and are assumed. Chapter 3 counts them and explains how each kind is marked. Every known gap has a number and is listed in [gaps.md](../gaps.md).
