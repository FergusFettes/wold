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

![Rivers of Britain by their mean flow](../figures/rivers.png)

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

![Habitats of a valley, from above and in section](../figures/valley.png)

*Figure 4.2. The rules applied to 50 m pixels in Wensleydale, 8 km by 8 km. The cross-section follows the dashed line. A pixel is drawn as water if water fills half of it, and as riverbank if it holds any bank; the store keeps the true shares. The habitats were not checked on the ground. Contains OS data © Crown copyright and database right. Channels rest on HadUK-Grid (Met Office) and the British Geological Survey's 1:625,000 geology. Numbers along the line: `figures/valley.csv`.*

![Where three groups of habitats lie in Britain](../figures/habitats.png)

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
