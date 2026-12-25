<!-- built from paper/chapters by scripts/paper.py; edit those -->

# wold: the ground, water and weather of Britain under a model forest

## 1. What wold is, and what it must not be used for

**wold describes the ground under a forest, and how water moves through it from month to month.** It covers Great Britain in squares of one kilometre. It was built so that a model of trees, called weald, could be run on real ground, now and since the end of the last ice age.

**Why the ground needs a model of its own.** In one square kilometre of Britain a river bank, a wet flat and a thin-soiled slope can lie side by side, and each suits different trees. Many forest models give each site one climate and one store of soil water. wold splits each square into as many as eight habitats and follows the water in each.

**What goes in:** open maps of terrain, rivers, lakes, rock and its loose cover; averages of warmth, rain and sunshine; the recorded weather of 1950 to 2025; and, for the past, a climate model's months at every thousand years.

**What comes out,** for each habitat in each square:
- how dry the growing season is, as water had over water wanted, from 0 to 1;
- how far down the water stands in each month, and how much of the rooted soil it wets;
- soil depth, texture and lime; days under flood; the strongest gust of the year;
- for the past, where bog and fen peat lie and how deep, and where the coast runs.

It has two parts. The *cutter* turns maps into squares and habitats (chapter 4). The *engine* steps water through them, month by month (chapter 5). Trees drink from this water, and their crowns change it (chapter 9).

### 1.1 How far it can be trusted for today

**Rivers, heights and weather mostly hold. Water in the soil, wet ground and what the soil is made of mostly do not.** Each line below is a check of chapter 10. "Read before" means that the places it is scored on had been looked at in earlier versions, so a pass says that the rule still holds, not that it was proved on fresh ground.

| What wold says | Score | Asked | |
|---|---|---|---|
| Height of low ground, against lidar | 94 % of pixels within 1 m | 90 % | still holds, read before |
| Depth of peat where there is some, from maps | 1.65 times out in the middle | 2, and better than one depth for all | still holds, read before |
| Yearly flow of rivers | 96 % within a factor of 2 | 95 % | still holds, read before |
| Winter flow over summer flow | 1.19 times out in the middle | 1.3 | still holds, read before |
| Rivers in the right place, joined in the right order | 96.4 % of length within 100 m | 95 % | pass |
| Runs of dry and cold years, against English records since 1766 | 16 of 16 measures within wold's spread | all | still holds, read before |
| Strongest gust on hills, in Germany | 11 % out, typically | 12 % | still holds, read before |
| Slope at 50 m, against lidar | 1.17 times too steep on low ground, the worst | 1.10 on every kind of ground | **fails** |
| Level of the river beside the ground, against lidar | 0.78 m out in the middle | 0.5 m | **fails** |
| Which squares are peat today, from the geology map | finds 32 %; 83 % of those named are right | 80 and 70 % | **fails** |
| How deep the water lies in summer, in wells, by three classes | 72 % right | better than always saying deep | **fails** |
| Width of rivers | 64 % within a factor of 1.5 | 70 % | **fails** |
| Depth of rivers in summer | 46 % within a factor of 1.5 | 50 % | **fails** |
| Days a year a river stands over its bank, by a rule of rock and season | 1.51 times out | a fifth better than one number | **fails** |
| Soil as shallow, gleyed, peat or deep | deep and peat mostly right; none of 41 gleyed soils found | 2 in 3 of every class | **fails** |
| Topsoil as sandy, loamy or clayey | 35 % right in the worst class; 74 % over all | 2 in 3 of every class | **fails** |
| How deep trees root | 39 % within a factor of 1.5 | 50 %, and 10 points over the species alone | **fails** |
| Strongest gust in ten and in fifty years, British low ground | 13 % out at the worst of three stations | 10 % | **fails** |

So wold can be used to compare kinds of ground, or one choice of rule with another, over many squares. It cannot say what one field, wood or bog is like.

### 1.2 How far it can be trusted for the past

**Much less far, and most of what it says of the past has not been tested at all.** A run through 11,700 years starts from bare ground, is driven by a climate model's months, and arrives at the present. Only the arrival can be compared with maps.

| Question | What can be said | Trust |
|---|---|---|
| Where is there bog today, if 11,700 years are run? | 70.9 % of mapped peat is found and 45.5 % of what is named is right. Taking as many of the rainiest squares does as well: 73.3 and 47.1 % | no better than rain |
| When did a bog begin? | Starts miss 27 dated bases by 5,130 years on average, mostly too early. One age for every bog misses by 2,030 | do not use |
| How deep is the peat on hills? | 0.98 m in the middle, for 0.68 m probed | too deep |
| How much of Britain was bog 9,000 years ago? | 27.5 or 23.0 % of squares, by which dates of the climate model are used; a second set of bog rules gives far less | a wide range, never one number |
| What was the climate? | One model's months, with a correction that is borrowed at seven of its thirteen dates. It makes a wet summer in the south-east of England 9,000 years ago and a hot, dry 7,000 that must not be told as history | the broad course only |
| What was the weather of a given century? | The years 1950 to 2025, shifted to that century's average. No cold spell 8,200 years ago, no drought worse than those on record | not known |
| Where were rivers, lakes and floodplains? | Where they are today, in every century | assumed |
| What was the ground before peat and river silt covered it? | Bare rock or a guess | assumed |

**For the past, use wold as a set of stated assumptions, and run every result under more than one of them:** both sets of bog rules, and the climate with and without its seven borrowed dates. Where those disagree, wold has no answer. Where they agree, it may still be wrong in a way they share.

### 1.3 What it must not be used for

- **Flood risk or river levels.** The river in the engine never moves.
- **The state of a real field, farm or nature reserve.** Soil depth, texture and lime come from rules, not from a survey of the place.
- **Drained, embanked or pumped land.** None of these is in the model ([`GAP 4`](gaps.md)).
- **Soil pH on lowland sand.** The model fails there (section 10.3).
- **A forecast for a given year.** Weather is drawn at random from the record.
- **The age of a bog, or bog in a past century, as a fact** (section 8.1).

### 1.4 How much of it is assumed

About half the rules, numbers and lookup tables have no source and are assumed; chapter 3 counts them and says how each kind is marked. Every gap that is known has a number and stands in [gaps.md](gaps.md).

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

## 3. How to read a rule

Every rule and number in the modelling code has a record of its source and a status: *measured*, *published*, *adapted*, or *prior*, a value assumed without a source. The records are listed as [rules](tables/rules.md), [constants](tables/constants.md) and [lookup tables](tables/tables.md):

| of | measured | published | adapted | prior |
|---|---|---|---|---|
| rules | 11 | 29 | 35 | 38 |
| constants | 17 | 34 | 5 | 45 |
| tables | 20 | 42 | 10 | 115 |

Many published values are cited through other works (`GAP 18`). Some come from landsim, a related landscape model.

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

**Two potential evaporations are in use.** The habitats' channels, and the default water balance, take Thornthwaite's. The river lines take Penman and Monteith's (FAO-56), from the Met Office's averages of warmth, sun, damp and wind for 1981 to 2010.

**Potential evaporation** follows Thornthwaite (1948), because ForClim's drought tolerances assume it:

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

**Bankfull width**, which sets the riverbank, is another number: $W = 3.33\,\sqrt{5\,Q_m}$, m, with $Q_m$ in m³/s, where the 5 is bankfull over mean flow (assumed). The 3.33 lies between grassy and wooded banks in Hey and Thorne (1986), secondhand. *A known fault:* the banks here stand under forest, where the same source, as Soar and Thorne (2001) give it, has 2.45 for 33 sites under trees and 3.69 for 29 under grass. Wooded channels should then be about a quarter narrower than here.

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

Shares are of the squares that are half land or more. **The limits are assumed.** The bands follow an idea of Swenson et al. (2019), not read. No measurement of habitat areas has been set against them (check 1.3, not built).

**Height over the stream** is a pixel's height less that of the channel pixel it drains to (Nobre et al. 2011, not read). These bands use the ground of that pixel. How far roots stand over the water is another height, corrected for the bank: section 5.1.

**Floodplain** (rule `floodplain by flow path`). Ground is flooded if it stands no higher over its river than

$$h = A^{0.3}$$

$h$ in m, $A$ the drained area in km², for rivers that drain 10 km² or more (assumed). Nardi et al. (2019, eq. 1) say only that $h$ is *in proportion to* $A^{0.3}$ and give no coefficient. The 1 is that of the program pyflwdir and is assumed here. **It gives a 15 m flood for the Trent at Newark** (`GAP 3`). *A known fault:* land beside a great river is judged by the small stream it drains to, so great floodplains are too narrow. Beside the Thames the floodplain holds 62 % of the mapped river silt (`checks/LIMITS.md`).

**Riverbank.** The least and greatest width are assumed. A strip narrower than a pixel keeps its true area. Mapped water over 200 m wide counts as lake or estuary and has no bank (assumed).

**A habitat has an area and not a place** (`GAP 6`). What the store does not say is where in the square it lies.

**Conditions fixed by habitat** (table `habitat.CLASSES`):

| Habitat | Flood days a year | Scour, chance a year | Soil depth | Basis |
|---|---:|---:|---|---|
| riverbank | 2 | 0.003 | 1.5 m | below |
| floodplain | 2.2 | 0.002 | 1.5 m | days measured, below; scour and depth assumed |
| steep | 0 | 0.005 | by slope | assumed |
| other land | 0 | 0 | by slope | assumed |

- *Bank scour.* Janes et al. (2017, table 5) mapped 0.0023 to 0.0091 of a channel's width worn away each year, as means of seven groups of English and Welsh rivers. Shared over a strip one channel wide on both banks, that is a yearly chance of 0.0012 to 0.0046 of losing a stand. The value is near the middle. Where the strip is held at 5 or 30 m and not one channel wide, the true chance differs.
- *Bank flood days.* 29 rivers of England and Wales flow over their banks 0.6 % of the time, just over 2 days a year (Nixon 1959, by way of Soar and Thorne 2001, p. 158; `GAP 7`).
- *Floodplain flood days.* The land beside a river floods when the river tops its bank. Gauges cannot show where a natural bank stood: most stand where the river keeps to its bed. The bank is taken as the flood passed in two years of three, close to the average for natural rivers, though rivers fed by ground water top theirs less often (Petit and Pauquet 1997). At the middle of 139 English gauges flow stood over it on 2.2 days a year, and on another 89, 2.4 (`checks/c3_7_flood_days.py`). So the floodplain is given 2.2 days. Runs with weald also let each year's days follow the cube of the flow in October to March, with the same mean; that power is fitted to the first 139 gauges and not tested on others (`experiments/floods_years.py`). The flow is that of the stream beside the place. Trees feel these days; the soil gets no water from them (`GAP 25`). Days with water left standing in hollows are not counted (`GAP 23`).

**Parts.** The ground that is neither water, bank nor floodplain is also kept in five equal parts, sorted by how fast they drain: slope over the way to the nearest channel (rule `five parts of a square`). Only the peat of section 8.1 uses them, by name.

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

### 4.9 Crossings and narrow places

**wold can say where the ways across a piece of land squeeze together.** This is for whoever moves over it, beast or trader, and nothing in the water or the trees uses it (rule `gates`).

1. One starting place is set in each square of 2 km. The cheapest way between every pair is found, over a map of what each pixel costs to cross.
2. The busiest pixels are shut, one spot at a time, each 500 m across. The spot that adds most to the cost of all ways is the first *gate*.
3. Its *stretch* is the ground that 0.8 of its ways pass one after the other.

All its numbers are assumed. **It is not steady:** on coarser pixels or in a larger box it finds too few of the same gates (checks 6.11 and 6.12, chapter 10). No gate has been checked against a record of movement.

### 4.10 The store

**A store is a folder that explains itself.** It holds the fields as GeoTIFF files, a manifest, a licence and a card. The national one is 80 map files, 190 MB. Any program that reads GeoTIFF and JSON can use it; the format is `wold-tiles/2`, set out in `docs/tile-format.md`.

- *The manifest* holds every option the cut was given, the commit that made it, the sha256 of every raw file and of every block, and for each field its unit, its sources and whether it is a rule or a measurement. `wold recut` makes the store again from it and names what differs.
- *Nothing is filled in silently.* A field with no source is marked `missing` and has no band. The national store lacks a depth to bedrock and a share of gleyed soil.
- *Fields that come from an assumed rule* carry `confidence: prior`: among them soil depth, base status, the lakes given back and the five parts.
- *The same input gives the same store.* A proof of sameness (`scripts/same.py`) cuts small pieces and compares every field. At the frozen commit c4efd11 cuts, rivers and gates come out as recorded, so the code that cut the store and the code of this report agree.

Cutting Britain took 14 minutes and 9 GB of memory on a laptop.

## 5. Water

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

Mapped water keeps the terrain's own height. The class limits in 7.2 use $z - z_c$.

**What it leaves out:** each habitat has one mean height, though its ground varies. To test this, each habitat was split into height bands of equal area and the water run without trees (`experiments/height_bands.py`). A habitat counts as moved if the share of its area and years too dry for oak and ash, or for alder, changes by 5 points or more.

- *30 of 34 habitats do not move.* On most slopes no band reaches the water; on most low ground every band is wet enough.
- *Four move, all through alder's limit:*

| Habitat | Years too dry for alder, one height | 20 bands |
|---|---|---|
| Holkham, lower slope | 78 % | 61 % |
| Thursley, lower slope | 66 % | 53 % |
| Newark, floodplain | 25 % | 18 % |
| Wicken, floodplain | 0 % | 6 % |

- *Oak and ash move most at Holkham's lower slope,* from 25 to 19 %.
- *The bands share one flat water table.* A real one rises under higher ground, so the driest bands are probably too dry. Bands also cannot show what 50 m terrain misses (`GAP 6`).

### 5.2 Canopy, rain and snow

**Leaves catch a share of rain, and open ground wants less water.** For crown cover $c$ from 0 to 1:

$$I = 0.3\,c\,P, \qquad D = \left[0.4 + 0.6\,c\right]\max(PET - I,\,0)$$

$I$ is rain caught, lost at once; $D$ is what plants want to draw. The 0.3 is ForClim's. The 0.4 is a prior shared with weald. The canopy has three levels: closed, $c = 1$ (`off`); weald's crown cover with bare ground between crowns (`bare`); and the same with grass between them, which draws as a closed canopy does but catches no rain (`on`). Runs with trees use `on`.

*What it leaves out:* the catch can exceed what the air could evaporate. It does so by 280 to 335 mm a year at the four wettest places (`experiments/water_budget.py`, `GAP 11`).

**Snow.** All of it falls as snow at −1 °C or below and none at 3 °C or above, in proportion between (ForClim; Huber 2019). In the open 3.51 mm melts for each degree-day above 0 °C, and 0.16 mm less for each tenth of canopy cover, as measured at 12 Finnish stations (Kuusisto 1980, abstract). Models fitted to Scottish snow surveys take 2 to 4.5 mm (Spencer 2016). Days are taken to spread round the month's mean by 2.7 °C, as winter days do in central England, so a month at 0 °C still melts some snow. ForClim's own rule, 0.5 mm above −1 °C on monthly means, stays as an option. It was fitted to American snow on 1 April, and it kept snow in the Scottish hills a month too long: the Findhorn carries 2.7 times more water in winter than in summer, and the model gave 1.0. It now gives 2.4 (`experiments/snow.yaml`).

### 5.3 Soil water

**One store** (`simple`, monthly, and in four steps under weald's trees; `fine`, in 20 steps) is ForClim's:

$$E = \min\!\left(120\,\frac{W_s}{W_{max}},\ D\right), \qquad W_s \leftarrow \min(W_s + P - I - E,\ W_{max})$$

$W_s$ is water in the soil and $E$ what roots draw, mm a month. Roots draw from what was held before the step's rain; the excess then drains. Source: Bugmann (1996, pp. 2060 to 2061). A test holds it to weald's own copy within 1 part in 10¹².

**Two layers** (`detailed`, 20 steps) split the store at 0.3 m. Rain fills them and drains through before roots draw. The top layer is asked for the share of demand that matches its share of roots. The layer below is asked for whatever is still wanted. Each gives all that is asked until half empty, then less in proportion to what is left. For a layer of capacity $K$ holding $w$, asked for $d$:

$$w' = \begin{cases} w - d & \text{if } w - d \ge K/2 \\ w\,\dfrac{K/2}{K/2 + d} & \text{otherwise} \end{cases}$$

The layer thickness, the half and the order of drawing are priors. The share of roots above depth $z$ cm is $1 - 0.966^{z}$ (Jackson et al. 1996, table 1, temperate deciduous forest).

**How much a soil holds.** The default is 150 mm a metre (prior). The runs in section 11 mostly use measured values by texture instead (Agricultural Land Classification JP069, 2025, table 14), at moderate structure and without stones. `GAP 5`.

**Soil depth** (m) falls with slope $s$ in degrees: $1.5\,e^{-s/20}$. Both the form and the 1.5 are priors. Riverbank and floodplain are 1.5 m. Where a map of depth to rock is supplied, no habitat's soil is deeper than it; the runs here use none. No soil survey is behind this (`GAP 8`).

**Drought index**, passed to weald: water drawn over water wanted, over months of 5.5 °C or more (Bugmann 1996, eq. 6). weald stops a tree's growth when it falls to a limit set by species: 0.75 for oak and ash, 0.92 for alder.

### 5.4 Water table

**One store for each cell, drained by its stream.** With $S$ in mm over stream level and $G$ the net gain from all habitats:

$$\frac{dS}{dt} = G - \frac{S}{45\ \text{days}}, \qquad \text{level} = \frac{S}{1000\,S_y}$$

$S_y$ is specific yield, the share of the ground that drains (Johnson 1967, table 29). The 45 days is from Brutsaert (2008), who gives 45 ± 15. The step is solved exactly.

**The table has a cap**, where the whole place would be saturated: $S \le 1000\,S_y \sum_h a_h z_h$, with $a_h$ a habitat's share of the land and $z_h$ its height over the stream. What would lift it further goes to the stream in the same step. The cap uses the mean height, so low ground can be under water while the table is still below it.

**The table can fall below the stream, and then the stream feeds the ground without limit.** At the fen it does so on balance in 88 % of years, lending 111 mm a year. On the coast the figures are 75 % and 61 mm, at Newark 74 % and 52 mm (`experiments/water_budget.py out/e1-river river`).

**A limit can be switched on** (level `limited`), and the runs with trees use it. The stream then lends no more than it carries that month, and only for the share of the land it reaches. The riverbank takes its water first. For single places, what one square takes is not missed in the next.

**On a map the water is handed down.** Squares are worked from the hills to the sea, month by month. What came to a square, less what it took, plus what it gave, comes to the next one down, which the largest stream of each square names. Over 15 recorded years this cuts what the Fens take from their rivers in summer from 11.5 to 1.7 m³/s, and changes nothing in Wales or the Highlands (`experiments/river_pass.py`). There are no days on the way, and a river is one square wide (`GAP 27`).

In the test the reach fades as $e^{-x/L}$ with distance $x$, and $L = \sqrt{K_s D t / S_y}$ is 25 to 60 m, for assumed $D = 5$ m and $t$ = half a year. Mean drought index of the ground away from the bank, 76 recorded years, closed forest (`experiments/stream_limit.py`):

| Place | No limit | Limited | Years too dry for alder | Lent, mm a year |
|---|---:|---:|---:|---:|
| Wicken | 1.00 | 0.84 | 0 to 59 % | 100 to 10 |
| Holkham | 0.95 | 0.90 | 22 to 47 % | 41 to 0 |
| Newark | 0.95 | 0.93 | 26 to 33 % | 47 to 39 |

- The other nine places do not change.
- *Distance does the work, not flow.* The stream's own flow binds only at Wicken, where alone it lowers the index to 0.97.
- *Halving or doubling $L$* gives 0.83 to 0.89 at Wicken and 0.91 to 0.94 at Newark.
- With the limit, the one shared table falls 3 to 5 m below the stream at Wicken and Holkham. No level has been measured against it (`GAP 2`).

**Over a whole map**, the streams are read off the national river lines, with channels people dug left out (`wold.engine.stream`). The ground of each square kilometre may draw on the largest stream beside it. At 13 places this gives the share of land fed to within 0.05 of routing each place's basin by itself, and the same flow at 10 of them (`experiments/square_streams.py`). It differs in flow at Wicken, 2.8 times as much, at Newark, 12 times, and on the chalk, 0.8 times. Flow swings with the year's weather as it does for the country as a whole: in the driest month of twenty it is 0.20 of the mean, where 36 gauges have 0.16 to 0.19 (`experiments/dry_months.py`). What one square takes is not missed by the next downstream.

**By the sea the table has a floor** (`sea_floor`): it falls no lower than mean sea level, taken as 0 m over Ordnance Datum, and the sea gives what that needs. The tide is taken to reach squares that hold tidal water, and squares whose ground lies on the mean under the sea, as if there were no walls or pumps. That is 8.8 % of the squares with land (`experiments/sea_squares.py`). At Holkham, under grass, summer water then lies 2.55 m down and never more than 2.86; without the floor, 4.07 and 5.44 (`experiments/sea_level.py`). The sea's height under a square's streams is within 0.5 m of that on 50 m ground for 80 % of 244 coastal squares (`experiments/sea_pixels.py`). Salt, the daily tide and floods by the sea are left out.

**Rise.** Water rises from the table to the foot of the soil, $z$ m above it, at no more than (Gardner 1958):

$$q = K_s \left(\frac{\pi/n}{\sin(\pi/n)}\,\frac{h_b}{z}\right)^{n}, \qquad n = 2 + 3\lambda, \quad q \le K_s$$

$K_s$ is saturated conductivity, $h_b$ bubbling pressure and $\lambda$ the pore-size index, by texture (Rawls et al.). In silt loam that is 8 mm a day over 1 m and 1.3 over 2 m; in clay, 2.5 and 0.4 (`experiments/height_need.py`). Texture is what the British soil parent material map names for the topsoil, the first name, or the coarsest where rain is over 800 mm; a lookup on rock and cover where it names none, and on ground the river laid (`GAP 9`). It puts 0.74 of measured topsoils in the right one of three groups, the lookup alone 0.33. Rise only meets demand the soil could not. It never refills the soil (`GAP 10`).

**Held floodplain water** (`held_floodplain`). Soil tubes at five floodplains (House et al. 2016; Stutter et al. 2026) show summer water 0.2 to 0.9 m under the ground, and a table that falls to the stream puts it 1.7 to 3.4 m down (`experiments/floodplain_level.yaml`). So floodplain soil has a floor at its foot. Water over it leaves only sideways, in a time of $4 S_y L^2 / (\pi^2 K D)$, where $L$ is half the floodplain's width along one kilometre of river and $D$ the soil's depth. $S_y$ and $K$ are those of the soil's texture, so no number is fitted. At two floodplains not used in choosing the rule, the mean miss is 0.36 m, against 2.0 m where the soil drains to the table. It is too wet in winter at three of the five, by 0.35 to 0.55 m. wold's figures are for floodplain squares near four of the sites, whose own coordinates are not published.

**Fen.** Mapped peat where rain does not exceed evaporation is fen. On its floodplain and valley floor, with or without trees, a floor lies at the foot of the soil and lets nothing through. The peat holds 0.33 of its volume for plants (JP069, table 14) and yields 0.12 (Gilman 1990, secondhand). While there is room above the floor the stream gives up to 10 mm a month (Catfield Fen, Gilvear 1997, secondhand), and never more than it carries. Water above the surface runs off. The 10 mm is one site's and provisional: with grass, the summer level at Wicken is right to 0.05 m and the winter level 0.33 m too deep (`experiments/wicken.yaml`). These rules hold the right depth of water where a floodplain or fen is, and do not say which ground is one: off peat, land they keep within 0.5 m of water in summer takes in 26 % of England's mapped fen, the lowest ground of the same area 36 % (`experiments/wet_ground.yaml`).

**River under the bank** (level `river`). Under the riverbank the water stands at the river's level, whatever the shared table does. The bank draws from the river and drains to it. By default the river does not rise or fall with the season. A monthly level can be given instead. With one made from runoff, seven banks were tested without trees: six stay fully supplied, and at Newark, where the bank is 2.9 m high, a third of years become too dry for alder. Summer flow in that test comes from one 45-day store with no deep groundwater, so summer levels are probably too low (`experiments/river_stage.py`, `GAP 7`).

**Wetness** is the share of roots below the water: $0.966^{100 z}$, where $z$ is here the depth of the water in m. weald reads it as waterlogging. In wold, waterlogged roots still draw water at the full rate.

### 5.5 Slope wetness (tiles only)

The tiles also carry a wetness for weald's one-way coupling, from the slope and the land above it:

$$w = \min\!\left(\frac{R\,a}{T \tan s},\ 1\right)$$

$R$ is runoff, $a$ the area drained per metre of contour, $T$ transmissivity (O'Loughlin 1986; Montgomery and Dietrich 1994). $T$ is assumed: 5 to 100 m² a day by rock. Trust the pattern, not the level. The engine does not use it.

## 6. Weather and storms

### 6.1 Recorded years

**How drawn weather is made.** Let $x_{ym}$ be the record in year $y$, month $m$, and $\hat x_{ym}$ its straight-line trend. Then

$$T = \bar T_m + (x_{ym} - \hat x_{ym}), \qquad P = \bar P_m \, \frac{x_{ym}/\hat x_{ym}}{\langle x_m/\hat x_m \rangle},$$

with evaporation treated as rain is. $\bar T_m$ and $\bar P_m$ are the average climate above. Departures average to nothing, so variability does not shift the mean. A year keeps its twelve months. Years are dealt in runs of five that follow each other in the record, so that cold years clump as they do in the long English series. All 76 are dealt out before any comes again.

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

$B$ is exchangeable bases (eq/m²), $q$ drainage (m) and $[BC]$ bases in the draining water. Three relations close it, all from the VSD model (Posch and Reinds 2003):

- *Exchange* (Gapon), $E_B$ being the share of exchange sites held by bases:
$$E_B = \frac{1}{1 + \left(K_H[H] + K_{Al}[Al]^{1/3}\right)/\sqrt{[BC]}}$$
- *Charge:* $[BC] = [HCO_3^-] + [\text{organic anions}] - [H^+] - [Al^{3+}]$, plus bases that balance sea salt and strong acids.
- *Aluminium* as a power of $[H^+]$, by soil group.

A solver finds the pH at which held, drained and taken bases add up. **What we added to VSD:** a second layer, litter and uptake, carbonate, and calcite as an upper limit to pH.

**Organic acids** follow Oliver et al. (1983; Mapping Manual 2004, eq. 5.47). A second set (Santore) carries a tenth of the charge at pH 4. We chose Oliver's because it fits soil water from two Scottish podzols. That is a choice on two sites, not a validation.

*What it leaves out:* podzol formation, humus build-up, nitrogen, and any effect on the trees. The carbonic acid constant is fixed at 8 °C, while calcite's follows the site's temperature (`GAP 13`).

**Nitrogen is a fixed table, not a process.** For ground never farmed, wold gives a low, middle and high supply (kg N/ha a year) by kind of ground (`params.NITROGEN`). The middles are 60 on sand, 80 on chalk and till, 90 on limestone, clay and hard rock, 120 on river-laid ground, 85 in fen and 10 on bog. Only sand and hard rock rest on two or more measured woods; most of the others are guesses. Nitrogen from polluted air is not added (`GAP 24`).

## 8. Through time

### 8.1 Peat that grows (runs through time)

**The ground can change during a run.** Area, soil depth, height, texture, distance to a channel and what is bog are the engine's state (`Engine.ground`). `reshape` changes them between steps. Each habitat keeps its water; what the new ground cannot hold runs off and is booked.

**Growth.** Bog plants make 60.06 T^1.134 g/m² a year, T the mean temperature in °C, a fit at Moor House (Swinnen et al. 2019). Litter rots slower the more of it has rotted, dm/dt = −k m²/m₀, with k = 0.22 a year for bog plants and 0.57 for sedges (Frolking et al. 2010). Part of it is roots, laid down through the depth they reach: 0.80 of the growth of sedges, and 0.28 of a bog's. What reaches old peat depends on how long it lay above the water, with fresh litter at 50 kg/m³. Under the water litter rots on at 0.3 of the best rate, falling by e every 0.3 m. Old peat rots at 10⁻⁴ a year in water (Clymo 1984) and at 2.15 % a year where it is dry. All rates are for 10 °C, move with temperature as in Swinnen et al., and stop where the year's mean is under −4 °C. Peat weighs 128 kg/m³.

**Start.** A square begins as 0.5 m of mineral soil, its texture that of the rock or drift, and with no peat. Where the ground can carry away less than rain leaves over from evaporation, the soil has a floor at its foot and water stands on it. A square is bog from 0.1 m of peat. Bogs drain down their slope as well as to the stream. Peat can also wash off them, 3 t/km² a year in the runs shown here, the middle of six catchments under whole vegetation (Li et al. 2018; Pawson et al. 2008).

**Fens and the sea.** The sea's level and tides each thousand years (Scourse et al. 2024) hold up the rivers that reach it, over beds as they are today. A fresh river meets the sea halfway between its mean level and high water of spring tides. A floodplain trades water with its river both ways. Where the river stands over the ground, sedges and reeds lay peat under up to 2 m of water, and silt fills the ground at up to 5 mm a year, less by e for every 25 km from the mouth. Peat 1 m over its river lives on rain, as a bog.

**The slow clock.** The ground moves once a century, after 20 years of water worked in 20 steps a month. The litter of those years is averaged, not their water: it falls off so fast with depth that wet years bring most of it. Against moving the ground every ten years, 99.4 % of squares are alike in being bog or not, and nine depths in ten are within 1.9 % (`experiments/peat_nation.yaml`).

**Climate.** Each month's change since then comes from a climate model, laid on today's averages by way of the measured step from 1901–1930 to 1981–2010, with straight lines between dates. Wet and dry months are drawn on top. The default is HadCM3's snapshots every thousand years (Beyer et al. 2020). Other past climates exist, and the usual one has artefacts. Seven of its dates carry a correction borrowed from other dates, so the same snapshots are also run without those. With all of them there is a hot, dry 7,000 BP, a cool, wet 11,000 and, in the south-east of England, a wet summer at 9,000: on Breckland the rain of May to September then falls 119 mm short of evaporation, and 255 mm without the seven dates (`experiments/finer_air.yaml`). These spells must not be told as history.

**Where bogs are today.** Run over all Britain at 1 km, from bare ground, wold grows bog on 29.6 % of squares, 1.56 m deep at the middle one and 0.98 m on hills. It is held against the mapped peat of 94,235 squares that took no part in making it, though the bog rule for present-day runs had been scored on them, and against a plain rule: as many of the squares where rain most exceeds evaporation. landsim, the other model here, is set beside both at equal ground.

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

The oldest radiocarbon dates of 208 British peats can show a climate to be late, since a date means peat by then. They cannot show it to be early, as most are not from the base of the peat. Where wold has peat today, it has it by the date at 93 % of them under HadCM3 and 92 % without the seven dates (`experiments/peat_dates.py`; dates from Payne et al. 2016, calibrated by Reimer et al. 2020).

Dates from the base of the peat show that wold cannot tell when a bog began. Against 27 dated bases in 14 places its starts are 5,130 years out on average, and 4,400 years too early in the middle place. One age given to every bog in Britain is 2,030 years out (`experiments/bog_mark.py`, output in `bog_mark_time.txt`). Nor does it tell which dated peats had begun, against ground 10 to 50 km from them: it does so no better than chance, and no better than the rainiest squares do (`bog_mark_place.txt`). Soils that clog with age, water that drains to the nearest hollow and squares worked in five parts were tried, and all fail the same test. They start bogs 1,200 to 2,300 years too late in the middle place, because many places never get one.

No model at 1 km could be told the date of a single bog. Cores from one bog are 2,300 years apart in the middle, two bogs in different places 2,650 (`experiments/bog_dates_apart.py`). What can fairly be asked is the share of bogs begun by each date. There wold has 79 % begun by 6,000 years ago, where 43 % of the dated places had.

**Depth.** Hill bogs are 0.98 m deep in the middle, and the middle of 81 probes on hills with mapped peat is 0.68 m: too deep. In the Fens peat is thin and late on today's ground, since the silt that lies there now keeps the sea out.

**A second set, for runs with trees.** The bogs above cover too much ground, and no tree stands on them, so a second set can be had by name (`experiments/bog_set.py`). A square's dry ground is worked in five equal parts, each with its own way to the nearest hollow and its own slope, as cut from the 50 m ground. Soils clog with age, and tight rock or drift under a part keeps its water in. Moss and other litter rot apart. With trees, the parts that hold peat are a class of ground of their own.

| 7,971 squares; ranges over blocks of 50 km | Bogs above | Second set | Mapped |
|---|---|---|---|
| Bog, share of all ground today | 28.0 % | 15.4 % (12.4 to 18.9) | 17.6 % |
| Bog, 6,000 years ago | 26.3 % | 8.3 % (6.6 to 10.2) | |
| Mean miss of 27 dated bases | 5,130 years | 4,091 years | |
| Middle place begins | 4,400 years too early | 3,100 years too late | |
| Right, over the rainiest squares | | −0.8 to +11.5 points | |

The second set fails for time, too late; it is nearer the mapped amount of bog, and is not shown to beat rain on where bogs are. The choice matters to woods. In three boxes of 10 km the stand after 600 years goes from 1 to 26 m²/ha in the Lake District 6,000 years ago, from 15 to 19 on Rannoch Moor and from 25 to 33 in the Fylde, nearly all of it on ground set free of bog (`experiments/peat_early.yaml`). Early in the Holocene the first set gives too little wood and the second too much, so a result that hangs on it needs both.

### 8.2 The coast through time

**Land is what stands above the sea of its day.** For each century, a square of 1 km is sea if its height is under the sea's level there and the sea can reach it from the edge of the map (`wold.history.coast`; `experiments/coast.yaml`).

- *Height* is that of the national store where there is land today, and of GEBCO's 2024 grid of the sea floor elsewhere.
- *The sea's level* by thousand years and place is that of Bradley et al. (2011), as the PALTIDE data give it (Scourse et al. 2024; CC BY 4.0), with straight lines between dates.
- *What is left out.* The sea floor is today's. No bank, mud or cliff has moved, so where the sea has laid mud since, the model floods the land too late or too early by an amount nobody has measured here.

Land nearer to Britain than to Ireland, Man or the Continent, against today's (`experiments/coast.py`):

| Years ago | 11,000 | 10,000 | 9,000 | 8,000 | 7,000 | 5,000 |
|---|---:|---:|---:|---:|---:|---:|
| Land, times today's | 1.29 | 1.21 | 1.16 | 1.09 | 1.04 | 1.02 |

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

There are two couplings. They differ in who owns soil water and whether anything flows back, so they are kept apart.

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
  2. wold draws year $y$'s weather and steps its water for 12 months. The crown cover it uses is the one weald handed over at the end of $y-1$, zero in the first year. wold uses that cover only when its canopy switch is `on` (bare ground between crowns) or `grass` (grass between them). Runs with trees use `on`. When it is `off`, wold assumes a closed canopy.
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

### Who owns what

| Quantity | A (tiles) | B (engine) |
|---|---|---|
| weather | wold: one average year | wold: each year |
| soil water, drought index | weald | wold |
| snow, water table | none | wold |
| flood days, scour, wetness | wold (class bundle, fixed) | wold (fixed) |
| soil depth, base status | wold (fixed) | wold (fixed) |
| trees, crown cover | weald | weald, handed to wold each year |
| the year's strongest gust | none | wold, by habitat, sent as `gust`, with the place's 50-year gust as `gust_50`, when a run asks for storms; which trees fall is weald's |
| river level | none | wold, fixed at the water level of bank surveys, under the riverbank only (`table=river`) |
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
| Grass between crowns; floodplain and fen that hold water; the sea's level as a floor; 2.2 flood days | Bare ground; soil that drains to the stream; 10 flood days (`DRY_GROUND`, canopy `bare`) | Fen winters 0.33 m too dry; three of five floodplains 0.35 to 0.55 m too wet in winter; beech takes 20 % on clay and sand floodplains; wet woods thin, 13 to 20 m²/ha |
| Flood days by the winters of the stream beside the place | By the square's own runoff, which gave dry squares no flood in half their years and 40 to 50 days in one (`--no-flood-river`) | None found: woods change by under 3 points of share and 2 m²/ha. The stream swings with the whole country's winters, which fit the days counted at 141 gauges better than each basin's own do |
| Rain's swing by the Met Office's grid | TerraClimate (`--rain terraclimate`) | Alder in wet woods, 15 to 11 % at Wicken, 58 to 27 at Swaton with scarce seed; upland beech 34 to 25 |
| Snow melts by degree-days | ForClim's rule (`melt="forclim"`) | Cold basins a little too wet in winter, 1.18 of the flow seen |
| Gusts by the hill's shape | By altitude (`--wind altitude`) | Three lowland stations 10 to 13 % too calm |
| Topsoil named by the parent material map | Lookup by rock (`--texture lookup`) | None found; always saying coarse still scores better |
| Rivers follow the map's arrows | The terrain (`follow="terrain"`) | River level 0.81 m out on squares held back, from 0.73; floodplain on the Thames matches mapped silt at 0.46, from 0.52 |
| Runoff waits once | Twice (`waits="twice"`) | Chalk streams rise 0.7 months early |
| Years dealt in runs of five | One by one (`--block 1`) | None measured |

## 10. Does it work?

### 10.1 Every check

**The evidence is mixed.** Of 25 checks 11 pass, one passes in part and 13 fail. Rivers, heights and weather mostly hold. Water in and under the soil, wet ground, what soil is made of and the acidity of lowland sand do not.

**How to read the table.** Places were dealt by chance into a building part, a test part and, where there are enough, a sealed part that no one has opened. Rules were made on the building part. The scores are of the test part, or of all places where the check has no parts. *Looks before* says how often the same test part had been scored by earlier versions; it was then read once more, all checks together, at the version this report describes, and nothing was changed for what came out. After a look a test part is no longer fresh, so a pass on it means that the rule still holds, not that it is proved. *Changed after a look* names what was. In one case, winter against summer flow, a pass followed two failures on the same gauges. In another, days over the bank, the test part itself chose the rule. The *simplest rule* is one number for all, the commonest class, or luck. The marks are the project's own, set before the first look but where the table says otherwise.

| | Check | Score | Asked | Simplest rule | Places | Looks before | Changed after a look | Verdict |
|---|---|---|---|---|---|---|---|---|
| 0.1 | No water or soil bases go missing | 2 in ten thousand million | to rounding |  |  |  |  | pass |
| 0.2 | The same run gives the same answer, alone, in a batch or cut in pieces | exact on 64 places | exact |  | 64 |  | rivers cut from a box have not been compared with the national run | in part |
| 0.4 | Every number has a source or is marked as assumed | none without a record; 49 % assumed | all |  |  |  |  | pass |
| 0.5 | The licence follows from the data used | no source at fault | all |  |  |  |  | pass |
| 1.1 | Height of low ground, against lidar | 94 % of pixels within 1 m | 90 % |  | 10,000 pixels | 2 |  | pass |
| 1.2 | Slope at 50 m, against lidar | 1.17 times too steep on low ground, the worst | 1.10 on every kind of ground |  | 125 squares | 2 |  | **fails** |
| 1.6 | Level of the river beside the ground, against lidar | 0.78 m out in the middle | 0.5 m | 1.23 m | 986 pixels | 5 | which way rivers run | **fails** |
| 2.2 | Which squares are peat today, from the geology map | finds 32 %; 83 % of those named are right | 80 and 70 % | 18 and 47 % | 16,357 squares of peat | 5 | nothing that is in use | **fails** |
| 2.4 | How deep the water lies in summer, in wells, by three classes | 72 % right | better than always saying deep | 75 % | 330 wells | 7 | the mark; and a fault in the check | **fails** |
| 2.5 | Depth of peat where there is some, from maps | 1.65 times out in the middle | 2, and better than one depth for all | 1.79 | 1,229 squares | 3 |  | pass |
| 3.1 | Yearly flow of rivers | 96 % within a factor of 2 | 95 % | 63 % | 197 gauges | 13 | which way rivers run; how months are made | pass |
| 3.2 | Winter flow over summer flow | 1.19 times out in the middle | 1.3 | 1.25 | 197 gauges | 12 | the rule itself, twice, after failing at 1.68 and 1.35 on these gauges | pass |
| 3.3 | Width of rivers | 64 % within a factor of 1.5 | 70 % | 33 % | 933 sites | 9 | the rule, after a first 32 % | **fails** |
| 3.4 | Depth of rivers in summer | 46 % within a factor of 1.5 | 50 % | 40 % | 793 sites | 9 | the mark, from 70 %, after a first 32 % | **fails** |
| 3.7 | Days a year a river stands over its bank, by a rule of rock and season | 1.51 times out | a fifth better than one number | 1.48 | 89 gauges | 4 | the rule was dropped for one number, 2.2 days, because it failed here | **fails** |
| 3.13 | Rivers in the right place, joined in the right order | 96.4 % of length within 100 m | 95 % |  | 712,691 pixels |  | its rule, after a first score. Mapped rivers steer the routing, so this tests following and not finding | pass |
| 3.15 | Rivers run the way the map says | 0.23 % of length against the arrows | 0.5 % |  | 82,327 links |  |  | pass |
| 4.1 | Soil as shallow, gleyed, peat or deep | deep and peat mostly right; none of 41 gleyed soils found | 2 in 3 of every class |  | 101 profiles | 3 | peat made a class of its own | **fails** |
| 4.2 | Topsoil as sandy, loamy or clayey | 35 % right in the worst class; 74 % over all | 2 in 3 of every class | 79 % over all, by always saying sandy | 241 profiles | 3 | texture now comes from the soil map; before, 17 % in the worst class | **fails** |
| 4.5a | How deep trees root | 39 % within a factor of 1.5 | 50 %, and 10 points over the species alone | 37 % | 137 trees | 3 | the mark, from two in three, after a first 39 % | **fails** |
| 5.2 | Runs of dry and cold years, against English records since 1766 | 16 of 16 measures within wold's spread | all | 15 of 16 | 16 | 4 | measures were added after a first pass | pass |
| 5.4 | Strongest gust in ten and in fifty years, British low ground | 13 % out at the worst of three stations | 10 % | 12 % | 3 stations |  | the spread between years was fitted to these stations | **fails** |
| 5.5 | Strongest gust on hills, in Germany | 11 % out, typically | 12 % | 26 % | 14 hills | 6 |  | pass |
| 6.11 | Choke points for a walker stay put when pixels grow from 50 to 100 and 250 m | 14 and 12 of 20 found again | 15 of 20 | 0.6 by luck | 20 |  |  | **fails** |
| 6.12 | Choke points stay put when the box doubles | 8 of 20, 14 with 10 km of land counted round the box | 15 of 20 | 0.7 by luck | 20 |  |  | **fails** |

`wold cards` runs them (chapter 14). Earlier scores, the forecasts and the list of looks are in `checks/test_halves.yaml`.

**Bogs grown through time** were scored once, on 94,235 squares held back, and tie with rain: 45.5 % of the squares named are right, for 47.1 % by taking as many of the rainiest (section 8.1).

**Gleyed soil** was also looked for in 2,531 pits of the building part of the National Soil Inventory. wold's winter water tells them from other soils no better than luck, 0.51 where 0.5 is luck (`experiments/pits_gley.yaml`).

### 10.2 Verification

The test suite checks these, on made-up data:

- Water balances to 10⁻⁷ mm. Over the 800-year runs with trees it is out by under 2 × 10⁻⁷ mm (`experiments/switches.py`).
- Bases balance to 10⁻⁷ eq/m². Halving the step moves final pH by under 0.02.
- The one-store bucket equals weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain cut in pieces equals Britain cut whole, to the last bit.
- Bank and water strips have the area their rule says.
- The water table's rise agrees with a numerical integral within 2 %.
- Drawn weather has the mean of the average year.
- Every rule and number has a record of its source.

### 10.3 Other evidence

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

**Acidity (partly fails).**
- After 30 years under 14 species (Reich et al. 2005), the correlation is 0.54 for base saturation and 0.63 for pH. Model pH is 0.1 to 1.1 too high.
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
| June to September, measured | 0.10 | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

All four marks were met. This does not prove the flood rule: the meadow was full by January 2010, before its one flood that winter. Without floods wold leaves it at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

**Bogs need more than a floor.** Six British bogs were chosen by a rule, in two sets. For each set the model's levels and a pass mark were fixed before the published levels were read (`experiments/bogs.yaml`). Depth of water below ground, m:

| Bog | Measured mean | Floor alone | Floor, loose peat and moss | Lowest of a year: measured | Floor alone | With loose peat and moss |
|---|---|---|---|---|---|---|
| *First set* | | | | | | |
| Whim, blanket | 0.11 | 0.19 | 0.09 | | 0.56 | 0.29 |
| Whitendale, blanket | 0.10 | 0.04 | 0.04 | | 0.19 | 0.13 |
| Whixall, raised | about 0.10 (middle) | 0.62 | 0.18 | | 0.92 | 0.37 |
| *Second set* | | | | | | |
| Portmoak, raised | 0.22 | 0.22 | 0.15 | 0.33 | 0.59 | 0.31 |
| Cross Lochs, blanket | 0.08 | 0.11 | 0.07 | 0.18 | 0.46 | 0.25 |
| Auchencorth, blanket | 0.04 | 0.13 | 0.12 | 0.35 | 0.61 | 0.30 |

- *The floor alone fails.* It misses the raised bog Whixall by half a metre, and in summer its table falls about twice too far everywhere.
- *Two things were added.* **Loose surface peat** yields 0.40 at the surface, falling to that of the peat below at 0.15 m, and lets water run off sideways fast when the table is high (van der Schaaf 1999, Irish raised bogs). **Bog moss** evaporates 30 % less when water is more than 0.15 m down (Schouwenaars 1990, through van der Schaaf). No number was fitted, but both were chosen knowing how the floor missed the first set; only the second set tests them.
- *Together they pass on the second set:* means within 0.10 m and yearly lows within 0.15 m at all three.
- *The gain is in dry summers, not in the mean.* On the second set the mean error is 0.05 m with or without them, and 0.07 m for a guess of 0.10 m everywhere.
- *The loose peat sheds too much near channels.* At Auchencorth water is within 0.04 m of the surface in 62 % of months and never in the model; at Whixall within 0.10 m 53 % of the time, and 2 % in the model. The head that drives the flow is probably too large. So the model should not be used to say how often water stands at a bog's surface.
- *All three are the default on open bog:* peat on the map where the average year has more rain than evaporation, with no trees, and with the water table on. They come with peat's own storage and conductivity, and need the land's mean distance to a channel. Under trees, on fens and with `bog=False`, peat is silt loam with nothing under it. The rain rule is an assumption; a fen in a wet place would be taken for a bog.
- *Limits.* At Cross Lochs the model does not tell dry years from wet ones. Whixall and Portmoak were drained and later dammed. Auchencorth is 3 km from Whim. The map gives Portmoak gravel and Auchencorth till; both were run as peat, and by default the model would not know them for bogs (`GAP 20`). Several levels are read off figures.
- *Sources:* Leeson et al. 2025, Heinemeyer 2023, Laing 2023, Levy and Gray 2015, Helfter et al. 2015, Portmoak Community Woodland (`bogs.py`, `bogs_score.py`, `bogs_second.py`).

**Yearly gusts, against three stations** (`experiments/gusts.py`). The size of the gusts is not fitted to them; the spread from year to year is.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern lowland | 35 every 9 years, 42 every 90 | 8 % low |
| Eskdalemuir, southern uplands | 35 every 4 years, 45 every 58 | 5 to 7 % high |
| Tiree, western coast | 40 every 3 years, 49 every 31 | 13 to 14 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years where its figure shows about 9.

**Not evaluated:** habitat areas, flood days, drainage in mm, the water table's level anywhere but on bogs (`GAP 15`).

### 10.4 Why the checks of ground, rivers and crossings fail

Scores are of the test parts at the freeze, where a check has parts. Causes marked *likely* have not been tested.

**Slope on low ground (1.2).** The 50 m map makes low ground 1.17 times too steep. On chalk valleys, other river valleys, hills and all other ground it is right within 2 %. The likely cause is small errors of the survey, which show as slope where the land has almost none. *What it touches:* slope wetness and the fifths of a square, on flat land. A square of low ground is also smoother than a foot would find it: at 50 m only 0.65 of the slope seen at 10 m is left.

**Level of the river (1.6).** The check scored each river pixel's own ground, and the water came out 0.78 m off in the middle. The cuts use beds evened along the river, which gave 0.66 m in the same run; the check was put right after it. Either way it fails, and it leans high, by 0.39 m with evened beds. Most of the miss comes with the pixel: lidar averaged to the same 50 m is 0.54 m out by the same rule. With evened beds chalk rivers are best, 0.42 m, and hill rivers worst, 2.12 m. Hill rivers did better here on their own ground, 1.32 m, though on the building part evening had helped them. That is a finding and no ground for changing the rule, until squares not yet read can judge it. *What it touches:* how far roots and floods stand from the water. Within 250 m of a river the height of the land over it is 0.69 m out in the middle.

**Width (3.3).** 64 % of surveyed sites are within a factor of 1.5, against 70 % asked. The rule does not lean, at 1.05 times the survey in the middle: single rivers scatter about it. The flow on the day of the survey is not known, and the check takes the month's mean. Drained area alone gives 51 %.

**Summer depth (3.4).** 46 % are within a factor of 1.5, against 50 % asked. The survey measures one cross-section, and the model gives the mean of a stretch. Two surveys of the same site agree this well on only 63 % of depths, so a rule can hardly be asked for more than that. Drained area alone gives 40 %.

**Flood days (3.7).** A rule by rock and season did better than one number on the building part and worse on the test part, 1.51 times out for 1.48. It gives chalk rivers 8.8 days a year over their banks where gauges have 2.9. It was dropped, and wold gives every floodplain 2.2 days. That number is within a factor of 2 at 76 % of the test gauges.

**Narrow places (6.11, 6.12).** Of the 20 costliest gates found on pixels of 50 m, 13 are found again at 100 m and 11 at 250 m, where 15 were asked and luck gives fewer than one. A likely cause is that a river that can be waded and one that cannot fall into one pixel. **Gates should be read as places to look at and not as findings,** and worked on 50 m pixels with at least 10 km of land about the box.

## 11. What matters and what does not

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

**Floods decide what grows by the river** (`experiments/bank_steps.py`; yearly weather, seed plentiful and scarce, m² a hectare). Harm to trees by the day is weald's rule, and has no source.

| Riverbank | Newark | Glen Affric | Carrifran |
|---|---:|---:|---:|
| 40 flood days, scour 0.003 a year | 3.6 / 4.8 | 1.5 / 2.9 | 2.3 / 3.5 |
| 12 flood days | 12.3 / 14.0 | 7.8 / 10.3 | 9.2 / 10.0 |
| 2 flood days | 29.7 / 31.6 | 22.4 / 26.1 | 26.6 / 28.8 |
| no flood harm | 37.0 / 38.1 | 36.4 / 44.2 | 37.3 / 42.7 |

Ten times less scour adds 1 to 2 m² a hectare while the bank floods 40 days a year.

## 12. Open

- **About half the rules, numbers and lookup tables are assumed.** Section 3 counts them. Some sit inside functions (`GAP 17`).
- **Ground is static in runs with weald.** Rivers do not move, peat does not grow (section 8.1 grows it by itself, too early, and too deep on hills), soil does not form. Terrain is today's, whatever the period of the climate.
- **One height and one soil depth stand for each habitat in a square kilometre.** For height this matters in 4 habitats of 34 (section 5.1). For soil depth it is untested.
- **Places were chosen, not sampled.** Twelve cells cannot speak for Britain.
- **No animals and no people**, by design.

## 13. Rules tried and dropped

Each of these can be switched on by name, or lives in `experiments/`. None is a default.

| Rule | What it gave | Why it is off |
|---|---|---|
| **Evaporation from sun, damp, wind and warmth** (FAO-56, `--evaporation sun`, `sun_soil`) | Yearly evaporation within 7 % at 50 weather stations at every height, where Thornthwaite is up to 18 % too high on hills. Yearly flow within a tenth at 48 % of building gauges, from 32 | Asks 40 % more from March to June on low ground: fens dry, alder falls from 11 to 2 % at Wicken with trees (`sun_wind_evaporation.yaml`) |
| **A flood that soaks the soil** (`--flood-soak`) | With 20 steps a month, winter water at Wicken 0.06 m from 0.32, measured 0.11; summer 0.27 from 0.48, measured 0.48 | Over an open floor it moves no season by more than 0.02 m, so on gravel it stands in for water from below. No fair run with trees yet: with one step a month a flood counts as a whole month at the surface (`flood_soak.yaml`, `GAP 26`) |
| **An open floor over chalk, sand and gravel** (`through`), the river's height from bankfull flows measured at 141 gauges | With 20 steps a month, Hunworth's summers 0.26, 0.42 and 0.53 m, measured 0.10, 0.33 and 0.57; Boxford 0.49 in summer and 0.20 in winter, measured 0.18 and 0.11. Nearer than a shut floor at both, in both seasons | Under weald's trees the floodplain at Upavon, on chalk, goes from 15 m²/ha led by alder to 42 led by beech (`bench_floor.yaml`); its own test, at another meadow, is unread |
| **A water table by rock** (`rock_table`) | The swing within a year is right on four rocks of five | Depth class right at 68 % of wells, from 73 (`rock_water.yaml`) |
| **Water perched on tight subsoil** (`perch`) | Finds gleyed soil at 0.67, but the share of tight ground alone gives 0.60 and adds nearly all of it | Makes rivers no better; the leak it needs is 100 to 1,000 times under those measured near the surface (`perched.yaml`) |
| **Peat on wet hills** (`--peat hill`) | Finds 60 % of mapped peat from 32; 68 % right from 83 | Short of its marks, 80 and 70 % |
| **Snow by drawn days** (`snow="drawn_days"`) | Days of lying snow right to 400 m | Coldest rivers worse, 1.29 times out from 1.27 (`snow_days.yaml`) |
| **Wider swings of rain** (`--rain-swing`) | Mends TerraClimate's spread at gauges | Not needed with the Met Office's grid; up to a fifth too wide where the swing was right (`rain_swing.yaml`) |
| **Hollows on floodplains** | Closed hollows are 8 % of floodplain, 0.21 m deep, by 10 m terrain | Not run with trees (`backswamps.yaml`) |
| **Seepage at the foot of slopes** | Places wet ground worse: 3.3 times better than chance at finding fen, from 4.2 | Dropped (`seepage.yaml`) |
| **Forest water by type of tree** (branch `leaves-by-type`) | No better at Balquhidder | Not merged |
| **Flood days by rock and season** | No better than one number on gauges held back | Dropped (`floods.yaml`) |
| **Season of floods by size of basin** | Winter has 0.91 of flood days under 50 km² and 0.90 over 1,000 | One number stays (`flood_season.yaml`) |
| **Peat that creeps over its neighbours** | Starts nearer the dates; no better map, order or depth | Kept as an experiment (`bog_history.yaml`) |
| **Texture rules for water held** | Five rules miss by 44 to 60 mm a metre; 150 mm everywhere misses by 40 | 150 mm stays (`water_held.yaml`) |
| **Heights from lidar** for cells under 1 km in England (`ea_lidar`) | Mends crags: slope in the Lakes nearer the truth | Shows today's drained and banked plain: on the Humber floodplain falls from 81 to 52 % of the box and wetness rises by 21 % (`lidar_cells.yaml`) |
| **Great floods that back up side streams** (branch `backwater`) | By the Thames finds 77 % of mapped river silt, from 62 | Calls 23 % of that land floodplain, and only 27 % of it is silt (`store_recut.yaml`) |
| **Rivers as the terrain lets them run** (`follow="terrain"`) | A better floodplain by the Thames, 71 % of its silt | Great rivers ran backwards: 2.9 % of length against the map's arrows where flow is over 10 m³/s (`river_arrows.yaml`) |
| **Rivers of the drowned land from the shape of the sea floor** | 27 % of their length near a mapped old channel; shifted at random, 21 % | Mark was 60 %. Old channels of the North Sea are buried (`drowned_rivers.yaml`) |
| **Valley floors under dammed lakes** by rule | The middle reservoir gets 0.37 of its known volume | Mark was 0.67 to 1.5; the ground there stays flat (`drowned_valleys.yaml`) |

## 14. Using it

**The code runs on macOS and Linux with Python 3.12 and [uv](https://docs.astral.sh/uv/).** The quickest way to see it work needs no account and no large file:

```sh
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

HadUK-Grid needs a free account at CEDA. Without it, `--use climate=chelsa_v21` gives CHELSA's climate instead.

### 14.2 From Python

`import wold` gives everything that is promised to stay; `docs/public.md` has a line on each name. To read a box of a store and run its water for an average year:

```python
import wold

tile = wold.fetch((575000, 5180000, 585000, 5190000), root="out/first")
places, fields = wold.read_cells("out/first", tile.grid.bounds, [3, 4], [5, 5])
water = wold.Engine(places, ["simple"], ["simple"], ["on"])
year = water.year({k: fields[k][None] for k in ("tas", "pr", "pet")})
year["water_depth"]  # m under the ground: (runs, places, habitats, months)
```

A store can also lie behind a web address: `fetch` then reads only the blocks it needs.

### 14.3 The licence follows from the data

**No licence is typed in.** Each source in the registry carries its own, read at the maker's page, with the day it was read. A cut works out what its output must carry from the sources it used, writes it into the store with the credits, and refuses a mix that no licence allows, such as share-alike with non-commercial (`wold.licence`).

- *The national store of this report* carries CC BY 4.0 with the credits of its ten sources, listed in Appendix C.
- *A source with unclear terms* counts as closed. It may be used on the machine that holds it, by name, and what is made with it says so.
- *The code* is under Apache 2.0. That does not cover the data.

### 14.4 What is not given out

| What | Why |
|---|---|
| river gauges' flows (National River Flow Archive) | its terms do not let them be passed on. Scores and credits are given |
| soil pits and the soil map of LandIS, used for scoring | whether every file read was open to any user is not settled |
| soil profiles of the SPADE collection within WoSIS | for non-commercial use only. The rest of WoSIS is open, CC BY 3.0 or 4.0 by profile |
| stores with a depth to bedrock from the BGS thickness model | for non-commercial use only |
| stores with drowned land | a guess (section 8.3) |
| runs on two past climates whose makers state no terms | no permission. No figure from them is in this report |
| data kept back for tests not yet made | a test read beforehand is no test |

`wold release build` lays out one folder for each kind of licence and `wold release check` looks for closed sources, personal names, keys and home folders before anything may go. `wold release publish` works only for a person at a keyboard.

## References

*Consulted directly:* Allen et al. 1998, FAO-56, chapters 3 and 4. Clilverd et al. 2013, doi 10.1080/02626667.2013.774089. Agricultural Land Classification JP069 2025, tables 14 and 15, p. 52. Bugmann 1996, pp. 2060 to 2061. EN 1991-1-4, equations 4.7 and 4.8. Environment Agency 2009, flood storage report, table 4.1. Forestry Commission Bulletin 114, figures 2.2 and 2.12, pp. 13 to 14. Gilman et al. 1992, section 3.2. Grimm et al. 2020. Heinemeyer 2023, table A5.4. Helfter et al. 2015, table 2. Jackson et al. 1996, table 1. Janes et al. 2017. Johnson 1967, table 29. Laing 2023, figures 2.3.5 to 2.3.8. Leeson et al. 2025 (data). Levy and Gray 2015, figure 1. Leopold and Maddock 1953, p. 9. Mapping Manual 2004, chapter 5.3. McCartney and de la Hera 2004 (abstract). Nardi et al. 2019, eq. 1. Peacock et al. 2019. Posch and Reinds 2003. Rawls et al. 1983, table 2. Reich et al. 2005. SCI P394, figure 5.1, p. 20. Smart et al. 2013. Stutter et al. 2011. UBA 03/2021. Van der Schaaf 1999, chapter 6 and appendix D. Petit and Pauquet 1997. Spencer 2016, sections 5.1 and 5.5. House et al. 2016, Boxford groundwater levels, doi 10.5285/f4b8ca09-31a7-4f20-9fc1-eb35744e28d6. Stutter et al. 2026, riparian water tables, doi 10.5285/70109fe8-a415-4aeb-8184-d82f7c334fe2. Frolking et al. 2010, Earth System Dynamics 1. Swinnen et al. 2019, Biogeosciences 16.

*Cited through other works:* Bradley et al. 2011 and Ward et al. 2016, as data in PALTIDE. Murray and Pullar 1910, areas of lochs alone. Nobre et al. 2011, doi 10.1016/j.jhydrol.2011.03.051. Soar and Thorne 2001, p. 158 and section 5. Li et al. 2018. Pawson et al. 2008. Payne et al. 2016, its table of dates alone. Reimer et al. 2020, the curve alone. Scourse et al. 2024, the data alone. Beyer, Krapp and Manica 2020. Brutsaert 2008. Clymo 1984. Gardner 1958. Hargreaves and Samani 1985. Hey and Thorne 1986. Huber 2019. Montgomery and Dietrich 1994. Nixon 1959. O'Loughlin 1986. Oliver et al. 1983. Pike 1964. Plummer and Busenberg 1982. Rawls et al. 1992. Santore et al. 1995. Schouwenaars 1990. Swenson et al. 2019. Thornthwaite 1948. Turc 1954. Willmott et al. 1985. Kuusisto 1980 (its abstract).
