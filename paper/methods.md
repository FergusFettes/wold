<!-- methods.md is built from methods.src.md by scripts/paper.py; edit the latter -->

# wold: the ground under a model forest

*Working draft, 2026-12-22. Not a submission. Authors and affiliations: blank for now.*

Marks used here. `GAP n` points to an entry in [gaps.md](gaps.md): something we could not justify. "Prior" means a number we assumed. A script named in brackets produced the number before it; its saved output is in `out/`, which is not in the repository.

**Two warnings that hold throughout.**

1. Every result in m² of basal area rests on weald's growth rule. weald's own tests found that 76 to 81 % of basal area in closed forest is trees stuck at the rule's largest diameter (weald's report on native pinewoods, section 4). That rule may be replaced. All basal-area results here, the drought losses included, will then be rechecked.
2. On 2026-12-22 we corrected the heights of ground over its water (section 7.3). Results grown on the old heights are marked.

## Introduction

**A model forest is only as good as the ground it stands on.** Many forest models give each site a climate and a store of soil water. The ground between two sites can still differ more than their climates do. In one square kilometre of Britain, a river bank, a wet flat and a thin-soiled slope can lie side by side, and each suits different trees.

**wold describes that ground, and how water moves through it from month to month.** It turns maps of terrain, rock, rivers and climate into square cells, each split into up to eight habitats. It then follows the water: rain, snow, leaves, soil, roots, the water table, and what the river takes or lends. A separate forest model, weald, grows the trees. The two can run apart or together.

**The question behind it is how much of this detail trees need.** Detail costs little computer time here: water is about a tenth of a run with trees. What it costs is assumptions, since each new part needs numbers that somebody has to find or guess. So the soil, the water table and the crowns' effect on water can each be switched off or run at one or more levels of detail, and the effect on the forest measured. A part that changes nothing, anywhere, can be left out. A part that matters only on wet ground can be kept for wet ground.

**We want it for two jobs.** The first is to help people think about restoring woodland on real land. The second is to run Britain's landscape forward from the end of the last ice age and compare it with what pollen and peat record. The second is the harder test, because the answers are already in the ground.

**It is not ready for either.** More than half its rules and numbers are assumptions, two of its tests fail, and no result here has yet been confirmed with a sound rule for how trees grow. This paper sets out what the model does, where each part came from, and where it is weak, so that others can check it and so that we can.

**How to read it.** Section 3 walks through one simulated year, and is the best place to start. Section 7 gives every rule. Section 9 says how the model compares with measurements, and section 11 where it should not be trusted.

## 1. Purpose and patterns

**wold says what the ground offers trees.** It has two parts. The *cutter* turns open maps into a grid of cells, each with shares of eight habitats and their conditions. The *engine* steps soil water, and separately soil acidity, on such cells through time. A forest model, weald, grows the trees.

It is for asking how ground, water and weather change which trees grow in Britain over centuries.

**Do not use it for:**
- flood risk or river levels: the river in the engine never moves;
- the state of a real field, farm or nature reserve: soil depth, texture and base status come from rules, not a survey;
- drained, embanked or pumped land: none of these is represented (`GAP 5`);
- soil pH on lowland sand: the model fails there (section 9);
- a forecast for a given year: weather is drawn at random from the record.

**Patterns it is judged by**, and where each stands:

| Pattern | Source | Status |
|---|---|---|
| Height of river banks by channel width | River Habitat Survey | fitted on half the sites, tested on the rest |
| Width of the mapped river | OS VectorMap | checked at 5 places, not fitted |
| Timing of soil moisture, by month and between summers | COSMOS-UK, 43 sites | checked, not fitted |
| Soil pH under 14 tree species after 30 years | Reich et al. 2005 | checked, moderate |
| Topsoil pH of British heath and pinewood | published surveys | fails on lowland sand |
| Wet ground at Wicken Fen | the site is a fen | fails |

wold does not use the national river gauges or the Priority Habitat map. A sister project, landsim, scores itself on both.

## 2. Entities, state variables and scales

**The entity is a habitat within a cell.** Habitats in a cell share its weather and one water table. They do not otherwise exchange water.

**Space.** Any box, any cell size. The experiments use single 1 km cells at twelve places. Terrain pixels are 50 m in Britain (10 m is possible in England). A habitat has an area, not a position (`GAP 1`).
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

## 3. Process overview and scheduling

**The cutter runs once, before any simulation.** In order: read terrain, water, rock and climate; find flow directions with mapped rivers cut in; add up drained area and runoff; mark channels and floodplains; measure heights; share each pixel between water, bank and one other habitat; average each habitat over the cell.

**The engine's year** (`engine/core.py`):

1. Take the year's twelve months of temperature, rain and potential evaporation.
2. For each month, 20 times (once at the level `simple`):
   1. For each habitat, find the depth to water from the table as it stands, and how fast water can rise from there.
   2. Take off rain caught by leaves. Split the rest into rain and snow. Melt snow.
   3. Fill, draw and drain the soil, in an order that depends on the level:
      - *one store* (`simple`, `fine`): set what roots draw from the water held before this step's rain; add the rain and take the draw; then drain what is over capacity;
      - *two layers* (`detailed`): add the rain to the top layer; pass what is over its capacity to the layer below, and drain what is over capacity there; only then let roots draw, from the top layer first.
   4. Let water rise to meet demand the soil did not.
   5. Add all habitats' drainage to the shared table, less what rose. Let the table drain to the stream, and send there anything that would lift the table above its cap (section 7.6).
3. At the year's end return, for each habitat, the drought index and the wetness, both over months of 5.5 °C or more.

Habitats are treated in turn, but all see the table as it stood at the start of the step, so their order does not matter.

Acidity is not in this loop. It runs alone, on average drainage and prescribed litter.

## 4. The boundary with weald

The rest of this section is shared, word for word, with the weald paper.

*Shared section: the same wording appears in the weald and wold papers. Agreed with wold-v0 by mail, 2026-12-22.*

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

- **What wold owns:** the year's weather, soil water, snow and the water table.
- **Habitat rows.** Each row of the grid is one habitat of one place, so the site fraction is 1. Areas are applied afterwards.
- **Each year, in this order:**
  1. weald asks for `forcing(y)`.
  2. wold draws year $y$'s weather and steps its water for 12 months. The crown cover it uses is the one weald handed over at the end of $y-1$, zero in the first year. wold uses that cover only when its canopy switch is `on` (bare ground between crowns) or `grass` (grass between them). When it is `off`, the default in the runs so far, wold assumes a closed canopy.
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
| river level | none | wold, fixed: mean water level, under the riverbank only (`table=river`) |
| soil pH and bases, humus, nutrients, a changing river stage | nobody | nobody; wold's chemistry runs alone (its experiment E2) with prescribed litter |

weald reads only a static base status. Nothing yet couples soil chemistry to the trees.

**Class values depend on the store.** Stores cut from 2026-12-22 carry riverbank scour 0.003 a year and 2 flood days; older stores keep 0.03 and 40 in their manifest. The values reach weald in both A and B, so every result names the store it came from.

### The same number in two places

The bucket is coded twice, on purpose, so that weald never imports wold:
- 150 mm of water per metre of soil, a 0.3 m top layer and an open-ground demand of 0.4;
- Thornthwaite PET;
- the ForClim one-layer bucket.

A wold test checks that the two ForClim one-layer buckets agree, in the average year, to a relative $10^{-12}$. Nothing checks the 0.3 m layer, the 0.4 open-ground demand or the PET against each other (a gap).

## 5. Design concepts

- **Basic principles.** Water balance by bucket, as in the ForClim forest model, extended with a second soil layer and a shared water table. Every process has a level `off`, so its effect can be measured by switching it.
- **Emergence.** Drought, and which habitats draw on groundwater, follow from weather, soil and height. Habitat areas and flood days do not emerge: they are imposed.
- **Interaction.** Habitats in a cell interact only through the water table.
- **Stochasticity.** Which recorded year comes next is random. Nothing else in wold is.
- **Observation.** Drought index, wetness, every store and flux, and two checks: water and bases unaccounted for.
- **Do not apply.** Adaptation, objectives, learning, prediction, sensing and collectives: ground makes no decisions.

## 6. Initialisation and input data

**Start.** Soil full, no snow, table at stream level, no crowns. Acidity starts with exchange sites full of bases and a carbonate share that we assume. Runs from full and from 1 % base saturation end within 0.02 pH at all twelve places (reviewer's check, E2 report), so that start is forgotten. The carbonate share is not.

**Sources for Britain:**

| Input | Source |
|---|---|
| terrain | OS Terrain 50, 50 m |
| water, rivers, names of water | OS VectorMap District, Open Rivers, Open Names; HydroLAKES |
| rock and its cover | BGS Geology 625k |
| average climate, 1981 to 2010 | HadUK-Grid 1 km; CHELSA 2.1 where it has none, and for sunshine |
| year-to-year departures, 1950 to 2025 (76 years) | TerraClimate, about 4 km |

Every raw file is checked against a recorded sha256. `wold sources` lists versions and licences.

**Windows.** Each place was cut in a 21 km window with one more kilometre around it. Rivers that rise outside a window are cut off by it. This affects two of twelve places: Newark (344 of the Trent's 7,914 km²) and Glen Affric. Both are now cut with their upstream land included (`experiments/cut_rivers.sh`). `wold cut` now warns when a mapped river in the cut loses more than a tenth of its upstream channels, by length in OS Open Rivers. At the twelve places it picks out these two and no other (`experiments/cut_off.py`). It works only in Britain.

**How drawn weather is made.** Let $x_{ym}$ be the record in year $y$, month $m$, and $\hat x_{ym}$ its straight-line trend. Then

$$T = \bar T_m + (x_{ym} - \hat x_{ym}), \qquad P = \bar P_m \, \frac{x_{ym}/\hat x_{ym}}{\langle x_m/\hat x_m \rangle},$$

with evaporation treated as rain is. $\bar T_m$ and $\bar P_m$ are the average climate above. Departures average to nothing, so variability does not shift the mean. A year keeps its twelve months. All 76 years are dealt out before any comes again.
*What this leaves out:* dry years do not cluster more than by chance (`GAP 16`). TerraClimate's evaporation is Penman-Monteith, and its ratios are put on a Thornthwaite mean (`GAP 12`).

## 7. Submodels

**How to read this section.** Each rule has a plain statement, its equation, its source and what it leaves out. Statuses and constants are generated from the code: [rules](tables/rules.md), [constants](tables/constants.md), [lookup tables](tables/tables.md). A test fails if a function or number in the modelling code has no record. The count:

| of | measured | published | adapted | prior |
|---|---|---|---|---|
| rules | 1 | 15 | 8 | 16 |
| constants | 4 | 17 | 1 | 31 |
| tables | 0 | 10 | 1 | 28 |

The column `read` in those tables says whether we read the source itself. Many we did not (`GAP 18`).

### 7.1 Rivers and runoff

**Yearly runoff** sizes channels and slope wetness. The engine has its own water balance and does not use it.

$$Q = P - \frac{P}{\left(1 + (P/PET)^{2}\right)^{1/2}}$$

$P$ and $PET$ are yearly rain and potential evaporation, mm (Turc 1954; Pike 1964; neither read).

**Potential evaporation** follows Thornthwaite (1948), because ForClim's drought tolerances assume it:

$$PET_m = 16 \left(\frac{10\,T_m}{I}\right)^{a} \frac{L_m}{12}\frac{d_m}{30}, \qquad I = \sum_m \left(\frac{T_m}{5}\right)^{1.514}$$

$T_m$ is the month's mean temperature (°C, not below 0), $L_m$ day length in hours, $d_m$ days in the month, and $a$ a cubic in $I$. It knows nothing of wind, humidity or sunshine.

**Flow directions** come from the terrain with mapped rivers lowered by 30 m (prior), for routing only. This keeps rivers on flat land in their beds.

**Channels** begin where 1 km² drains to a point, or 16 km² on bare chalk. The first is a prior. The second is the median for natural river heads on chalk in OS Open Rivers.

**Channel width** (m), from Hey and Thorne (1986), as landsim quotes it:

$$W = 3.33\,\sqrt{5\,\bar q}$$

$\bar q$ is mean flow, m³/s. The factor 5, bankfull over mean flow, is a prior. The width constant sits midway between grassy (4.33) and wooded (2.34) banks.

### 7.2 Habitats

**Rules, in the order they win:** steep ground is 30° or more. Floodplain is ground a flood reaches. The rest goes by height over its stream: valley floor under 2 m, lower slope under 10 m, middle slope under 40 m, upper slope above. All limits are priors; the bands follow an idea of Swenson et al. (2019, not read).

**Floodplain.** Ground is flooded if it stands no higher over its river than

$$h = A^{0.3}$$

with $A$ the drained area in km², for rivers draining 10 km² or more. Nardi et al. (2019, eq. 1) say only that $h$ is *in proportion to* $A^{0.3}$. They give no coefficient. Ours is 1, the software library's choice, and so a prior. **It gives a 15 m flood for the Trent at Newark** (`GAP 4`).

**Riverbank.** A strip as wide as the channel on each side, at least 5 m and at most 30 m (priors). A strip narrower than a pixel keeps its true area. Mapped water over 200 m wide counts as a lake or estuary and has no bank.

**Water before people.** All experiments use the option `natural`. It removes canals, drains, reservoirs and pits by name, form or straightness, with eight assumed limits. It cannot restore what was there before.

**Conditions fixed by habitat.** Flood days and scour are single values:

| Habitat | Flood days a year | Scour, chance a year | Basis |
|---|---|---|---|
| riverbank | 2 | 0.003 | see below |
| floodplain | 10 | 0.002 | priors |
| steep | 0 | 0.005 | prior |
| other land | 0 | 0 | prior |

- *Bank scour* was 0.03 until 2026-12-22. Janes et al. (2017) mapped erosion over up to 150 years; as a yearly chance of losing a bank stand it comes to 0.0012 to 0.0046. We use 0.003. The value 0.03 fits only an actively moving bend.
- *Bank flood days* were 40. British rivers top their banks on about 2 days a year, with 0.4 to 11 across 29 rivers (Nixon 1959, secondhand; the range from a search summary). `GAP 6`.

### 7.3 Height over the water

**This sets how far roots are from the water table.** Until 2026-12-22 it was the height of a terrain pixel over the pixel holding its stream. On 50 m terrain a stream's pixel is mostly bank, so heights came out too low, and a bank's own height meant nothing: 8.6 m at Glen Affric, 0 at Ennerdale.

**Bank height**, $H$ in m over the water, is now a line fitted to the River Habitat Survey (`experiments/bank_height.py`):

$$H = 0.497\,W^{0.421}, \qquad W \ge 1$$

- *Data:* 2,703 surveys where both bank tops are where the river spills out and people have changed the channel little. The line is fitted to 1,355 of them.
- *Test:* on the other 1,348, 70 to 89 % lie within a factor of 2, in every class of width.
- *Why not a formula:* Nixon's, with flow at a fifth of bankfull, puts only 21 % within a factor of 2 for channels under 3 m wide, and 83 % above 50 m.
- *What "water" means:* the level on the day of survey. If surveyors went out when rivers were low, $H$ is too large measured from mean flow. We do not know by how much (`GAP 2`).

**Other ground.** For a pixel at height $z$ whose water runs to a channel pixel at $z_c$, with pixel size $r$:

$$\text{height} = z - z_c + H\,\max(1 - W/r,\ 0)$$

Mapped water keeps the terrain's own height. The class limits in 7.2 still use the uncorrected $z - z_c$.

**What it leaves out:** each habitat has one mean height, though its ground varies. We split each habitat into height bands of equal area and ran the water again, without trees (`experiments/height_bands.py`). The bar was set first: a change of 5 points or more in the share of area and years too dry for oak and ash, or for alder.

- *30 of 34 habitats do not move.* On most slopes no band reaches the water; on most low ground every band is wet enough.
- *Four move, all through alder's limit:*

| Habitat | Years too dry for alder, one height | 20 bands |
|---|---|---|
| Holkham, lower slope | 78 % | 61 % |
| Thursley, lower slope | 66 % | 53 % |
| Newark, floodplain | 25 % | 18 % |
| Wicken, floodplain | 0 % | 6 % |

- *Oak and ash move most at Holkham's lower slope,* from 25 to 19 %.
- *We had expected low ground to come out drier and slopes not to move.* That was right only at Wicken.
- *The bands share one flat water table.* A real one rises under higher ground, so the driest bands are probably too dry. Bands also cannot show what 50 m terrain misses (`GAP 1`).

### 7.4 Canopy, rain and snow

**Leaves catch a share of rain, and open ground wants less water.** For crown cover $c$ from 0 to 1:

$$I = 0.3\,c\,P, \qquad D = \left[0.4 + 0.6\,c\right]\max(PET - I,\,0)$$

$I$ is rain caught, lost at once; $D$ is what plants want to draw. The 0.3 is ForClim's. The 0.4 is a prior, weald's. By default the canopy is closed, $c = 1$. Two other levels take weald's crown cover, with bare ground or grass between crowns.

*What it leaves out:* the catch can exceed what the air could evaporate. It does so by 280 to 335 mm a year at the four wettest places (`experiments/water_budget.py`, `GAP 11`).

**Snow.** All of it falls as snow at −1 °C or below and none at 3 °C or above, in proportion between. It melts at 0.5 mm per degree-day above −1 °C. Any left melts in the first month of 5.5 °C or more (ForClim, through Huber 2019).

### 7.5 Soil water

**One store** (`simple`, monthly; `fine`, in 20 steps) is ForClim's:

$$E = \min\!\left(120\,\frac{W_s}{W_{max}},\ D\right), \qquad W_s \leftarrow \min(W_s + P - I - E,\ W_{max})$$

$W_s$ is water in the soil and $E$ what roots draw, mm a month. Roots draw from what was held before the step's rain; the excess then drains. Source: Bugmann (1996, pp. 2060 to 2061). A test holds it to weald's own copy within 1 part in 10¹².

**Two layers** (`detailed`, 20 steps) split the store at 0.3 m. Rain fills them and drains through before roots draw. The top layer is asked for the share of demand that matches its share of roots. The layer below is asked for whatever is still wanted. Each gives all that is asked until half empty, then less in proportion to what is left. For a layer of capacity $K$ holding $w$, asked for $d$:

$$w' = \begin{cases} w - d & \text{if } w - d \ge K/2 \\ w\,\dfrac{K/2}{K/2 + d} & \text{otherwise} \end{cases}$$

The layer thickness, the half and the order of drawing are priors. The share of roots above depth $z$ cm is $1 - 0.966^{z}$ (Jackson et al. 1996, table 1, temperate deciduous forest).

**How much a soil holds.** The default is 150 mm a metre (prior). The final drought runs use measured values by texture instead (Agricultural Land Classification JP069, 2025, table 14), at moderate structure and without stones. `GAP 7`.

**Soil depth** (m) falls with slope $s$ in degrees: $1.5\,e^{-s/20}$. Both the form and the 1.5 are priors. Riverbank and floodplain are 1.5 m. Where a map of depth to rock is supplied, no habitat's soil is deeper than it; no run here used one. No soil survey is behind this (`GAP 8`).

**Drought index**, passed to weald: water drawn over water wanted, over months of 5.5 °C or more (Bugmann 1996, eq. 6). weald stops a tree's growth when it falls to a limit set by species: 0.75 for oak and ash, 0.92 for alder.

### 7.6 Water table

**One store for each cell, drained by its stream.** With $S$ in mm over stream level and $G$ the net gain from all habitats:

$$\frac{dS}{dt} = G - \frac{S}{45\ \text{days}}, \qquad \text{level} = \frac{S}{1000\,S_y}$$

$S_y$ is specific yield, the share of the ground that drains (Johnson 1967, table 29). The 45 days is Brutsaert's (2008) figure, secondhand, given as 45 ± 15. The step is solved exactly.

**The table has a cap**, where the whole place would be saturated: $S \le 1000\,S_y \sum_h a_h z_h$, with $a_h$ a habitat's share of the land and $z_h$ its height over the stream. What would lift it further goes to the stream in the same step. The cap uses the mean height, so low ground can be under water while the table is still below it.

**The table can fall below the stream, and then the stream feeds the ground without limit.** At the fen it does so on balance in 88 % of years, lending 111 mm a year. On the coast the figures are 75 % and 61 mm, at Newark 74 % and 52 mm (`experiments/water_budget.py out/e1-river river`). `GAP 3`.

**Rise.** Water rises from the table to the foot of the soil, $z$ m above it, at no more than (Gardner 1958, not read; checked against a numerical integral in a test):

$$q = K_s \left(\frac{\pi/n}{\sin(\pi/n)}\,\frac{h_b}{z}\right)^{n}, \qquad n = 2 + 3\lambda, \quad q \le K_s$$

$K_s$ is saturated conductivity, $h_b$ bubbling pressure and $\lambda$ the pore-size index, by texture (Rawls et al.). In silt loam that is 8 mm a day over 1 m and 1.3 over 2 m; in clay, 2.5 and 0.4 (`experiments/height_need.py`). Texture comes from a lookup on rock type (`GAP 9`). Rise only meets demand the soil could not. It never refills the soil (`GAP 10`).

**River under the bank** (level `river`, new). Under the riverbank the water stands at the river's level, whatever the shared table does. The bank draws from the river and drains to it. The river does not rise or fall with the season (`GAP 6`).

**Wetness** is the share of roots below the water: $0.966^{100 z}$, $z$ now being the depth of the water in m. weald reads it as waterlogging. Waterlogged roots still draw water at the full rate here.

### 7.7 Slope wetness (tiles only)

The tiles also carry a wetness for weald's one-way coupling, from the slope and the land above it:

$$w = \min\!\left(\frac{R\,a}{T \tan s},\ 1\right)$$

$R$ is runoff, $a$ the area drained per metre of contour, $T$ transmissivity (O'Loughlin 1986; Montgomery and Dietrich 1994; not read). $T$ is assumed: 5 to 100 m² a day by rock. Trust the pattern, not the level. The engine does not use it.

### 7.8 Soil acidity (runs alone)

**Bases are counted; pH follows.** Each year, in each of two layers (top 0.2 m, and below):

$$B_{t+1} = B_t + \text{litter} + \text{air} + \text{weathering} + \text{dissolved carbonate} - \text{uptake} - q\,[BC]$$

$B$ is exchangeable bases (eq/m²), $q$ drainage (m) and $[BC]$ bases in the draining water. Three relations close it, all from the VSD model (Posch and Reinds 2003):

- *Exchange* (Gapon), $E_B$ being the share of exchange sites held by bases:
$$E_B = \frac{1}{1 + \left(K_H[H] + K_{Al}[Al]^{1/3}\right)/\sqrt{[BC]}}$$
- *Charge:* $[BC] = [HCO_3^-] + [\text{organic anions}] - [H^+] - [Al^{3+}]$, plus bases that balance sea salt and strong acids.
- *Aluminium* as a power of $[H^+]$, by soil group.

A solver finds the pH at which held, drained and taken bases add up. **What we added to VSD:** a second layer, litter and uptake, carbonate, and calcite as an upper limit to pH.

**Organic acids** follow Oliver et al. (1983, through the Mapping Manual, eq. 5.47). A second set (Santore) carries a tenth of the charge at pH 4. We chose Oliver's because it fits soil water from two Scottish podzols. That is a choice on two sites, not a validation.

*What it leaves out:* podzol formation, humus build-up, nitrogen, and any effect on the trees. The carbonic acid constant is fixed at 8 °C, while calcite's follows the site's temperature (`GAP 13`).

## 8. Verification: does the code do what this says?

All of these run in the test suite, on made-up data, in about a minute:

- Water balances to under 10⁻⁸ mm in tests; over the 800-year E1 runs it was out by under 2 × 10⁻⁷ mm.
- Bases balance to 10⁻⁷ eq/m². Halving the step moves final pH by under 0.02 (E2 report).
- The one-store bucket equals weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain cut in pieces equals Britain cut whole, to the last bit.
- Bank and water strips have the area their rule says.
- The water table's rise agrees with a numerical integral within 2 %.
- Drawn weather has the mean of the average year.
- Every rule and number has a record, and the tables in this paper match the code.

## 9. Evaluation so far

**Most of this is weak evidence, and two tests fail.**

**Channel width (not fitted).** Rule against mapped river (`experiments/river_width.py`):

| Place | Rule, m | Mapped, m |
|---|---|---|
| Newark, Trent | 63 | 63 |
| Glen Affric, river | 20 | 19 |
| Knepp | 5.6 | 6.3 |
| Carrifran | 3.6 | 6.2 |
| Moor House | 2.3 | 5.3 |

It is good for the three larger rivers and half the mapped width or a little more on two upland streams. With five places this is a sense check. The match at Newark is closer than the rule deserves (`GAP 19`).

**Soil moisture (not fitted).** Against 43 COSMOS-UK sites, 2015 to 2022, median correlation is 0.94 for the yearly cycle, 0.61 for monthly departures and 0.75 for differences between summers. Organic soils do worse: 0.83, 0.40 and 0.61. This tests timing, not how many mm a soil holds. The three soil levels score nearly alike, so it cannot choose between them (`experiments/moisture_check.py`; water table off).

**Acidity (partly fails).**
- After 30 years under 14 species (Reich et al. 2005), the correlation is 0.54 for base saturation and 0.63 for pH. Model pH is 0.1 to 1.1 too high.
- Wet, base-poor ground turns acid as it should: 4.0 to 4.8 at Ennerdale and Glen Affric, whichever tree stands there.
- **Lowland sand fails.** Thursley ends at 6.1 under pine. British heath soils measure 4 to 5. We added nothing to rescue it (`experiments/acidity.py`, `GAP 13`).

**Wicken Fen fails.** The surface stands 1.8 m over the water on average and no roots reach it. With height bands, the lowest twentieth of the ground is 0.3 m over the water, but still only 7 % of roots are in it.
- *It is not only drainage.* With drainage to the stream switched off, the model's table falls further, to more than 4 m below the stream, because nothing refills it. Rain is 557 mm a year and potential evaporation 649.
- *In reality* the fen is drying too: summer lows are 0.20 to 0.45 m below those of 1928 to 1931, and ditches supply under 10 % of summer input in most years (McCartney and de la Hera 2004, abstract).
- *What the model lacks:* water levels held by people, peat's own storage and conductivity (it is treated as silt loam), and an impermeable base close under the peat. We have not tested which matters most, and set no number to make it wet (`GAP 5`).

**The trees at Carrifran.** Drier years move the model towards the pollen record there: more hazel, less elm. But it has no oak, which the record may hold, and about 12 % lime, which is wrong for that valley (E1 report). Lime depends on weald's seed rule more than on wold.

**Not evaluated:** habitat areas, flood days, drainage in mm, and the water table's level anywhere (`GAP 15`).

## 10. What moves the result

**Do dry years change the forest?** Twelve places, individual trees, 800 years, five seeds, real year-to-year weather against the average year. Storage is from measurements. Ranges span three soil levels and two seed supplies.

| Place | Loss of basal area | Water table |
|---|---|---|
| Carrifran | 19 to 39 % | off |
| Bradfield (dry east) | 17 to 26 % | off |
| Knepp (clay) | 12 to 23 % | on, old heights |
| Martin Down (chalk) | 24 to 30 % with chalk below the topsoil, 7 to 17 % with silt loam | off |
| Thursley | 8 to 11 % | on, old heights |
| Holkham (coast) | 7 to 9 % | on, old heights |
| Ingleborough | 5 to 19 % | off |
| Ennerdale; Moor House | no clear loss | off |
| Newark; Wicken; Glen Affric | not quoted | see below |

Read these as "dry years cost forest in the dry lowlands and on thin soils", not as sizes. They rest on weald's growth rule (warning 1).

- *Old heights.* On the new heights, the share of years too dry for oak and ash is unchanged on low ground at Knepp, Thursley and Holkham (`experiments/bank_checks.py`). The trees have not been rerun.
- *Newark is left out.* Its floodplain moves from 3.1 to 4.1 m over the water, and years too dry for alder rise from 8 to 25 %.
- *Glen Affric* is held back for a test of weald, and its sign depends on the seed supply. *Wicken* is not a fen in the model.

**No dry-year change of the leading species holds up.** None appears both in weald's height bins and in its individual trees (E1 report).

**Which choices move basal area most** (E1 report; old heights):

| Choice | Effect |
|---|---|
| Water table on or off | cuts the drought loss to between a half and a quarter on wet ground |
| Water a soil holds, 150 to 300 mm a metre | moves the loss at Carrifran from 47 to 25 %, and on clay from 25 to 11 %, with one monthly store and scarce seed |
| Two layers or one | up to 19 %, in dry places |
| Monthly or finer steps | up to 15 %, at worst |
| Crown cover fed back | up to 43 % on wet ground if gaps are bare, almost nothing if they are grassy |

**Not yet run:** bank height, scour and flood days with trees. The design and our expectations were written first (`experiments/bank_steps.yaml`). One of them already looks wrong. We expected scour to matter more than flood days, and two short trials, on a bank height since corrected, showed the reverse.

## 11. Limits

- **More than half the rules, numbers and lookup tables are assumed.** Section 7 counts them. Some sit inside functions (`GAP 17`).
- **Ground is static.** Rivers do not move, peat does not grow, soil does not form. Terrain is today's, whatever the period of the climate.
- **One height and one soil depth stand for each habitat in a square kilometre.** For height this matters in 4 habitats of 34 (section 7.3). For soil depth we have not looked.
- **Places were chosen, not sampled.** Twelve cells cannot speak for Britain.
- **No animals and no people**, by design.

The five gaps that worry us most head the list in [gaps.md](gaps.md).

## Sources read

*At the source:* Agricultural Land Classification JP069 (2025), tables 14, 15, p. 52. Bugmann 1996, pp. 2060 to 2061. Environment Agency flood storage report (2009), table 4.1. FAO-56, chapter 3. Grimm et al. 2020. Jackson et al. 1996, table 1. Janes et al. 2017. Johnson 1967, table 29. Mapping Manual 2004, ch. 5.3. McCartney and de la Hera 2004, abstract only. Nardi et al. 2019, eq. 1. Posch and Reinds 2003 (VSD). Rawls et al. 1983, table 2. Reich et al. 2005. River Habitat Survey manual, section L, as a search summary. Stutter et al. 2011. UBA 03/2021.
*Secondhand:* Brutsaert 2008. Hey and Thorne 1986. Huber 2019. Nixon 1959. Oliver et al. 1983. Plummer and Busenberg 1982. Rawls et al. 1992. Santore et al. 1995.
*Not read:* Gardner 1958. Hargreaves and Samani 1985. Montgomery and Dietrich 1994. O'Loughlin 1986. Pike 1964. Swenson et al. 2019. Thornthwaite 1948. Turc 1954. Willmott et al. 1985.
