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

{{trust}}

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
- **Drained, embanked or pumped land.** None of these is in the model ([`GAP 4`](../gaps.md)).
- **Soil pH on lowland sand.** The model fails there: Thursley ends at pH 6.1 under pine, where British heath soils measure 4 to 5 (`GAP 13`).
- **A forecast for a given year.** Weather is drawn at random from the record.
- **The age of a bog, or bog in a past century, as a fact** (section 8.1).

### 1.4 How much of it is assumed

About half the rules, numbers and lookup tables have no source and are assumed; chapter 3 counts them and says how each kind is marked. Every gap that is known has a number and stands in [gaps.md](../gaps.md).
