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

![Rivers of Britain by their mean flow](../figures/rivers.png)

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

**Floodplain** (rule `floodplain by flow path`). Ground is flooded if it stands no higher over its river than

$$h = A^{0.3}$$

$h$ in m, $A$ the drained area in km², for rivers that drain 10 km² or more (assumed). Nardi et al. (2019, eq. 1) say only that $h$ is *in proportion to* $A^{0.3}$ and give no coefficient. The 1 is that of the program pyflwdir and is assumed here. **It gives a 15 m flood for the Trent at Newark** (`GAP 3`). *A known fault:* land beside a great river is judged by the small stream it drains to, so great floodplains are too narrow. Beside the Thames the floodplain holds 62 % of the mapped river silt (`checks/LIMITS.md`).

**Riverbank.** The least and greatest width are assumed. For a channel drawn as a line we fit its direction locally and count the part of each pixel inside the water and bank strips. Both strips end half a grid step beyond the last channel centre, measured along the line. This keeps the area of a straight strip even when it is narrower than a pixel and runs diagonally. The fitted direction is approximate on bends and stepped lines. Mapped water over 200 m wide counts as lake or estuary and has no bank (assumed).

**Estimated change for Britain (building).** The table gives the old cut of `gb-68f4a91` (230,292 squares at least half land). That cut lost 29 % of the area of narrow strips at 45°. We estimate that riverbank would rise from 0.641 % to about 0.673 % of the area and open water from 1.952 % to about 1.959 %. We have not recut Britain.

The comparison of the old and new rules on the 2,790,612 channel pixels of `britain-recorded-3f8ee24f` at 50 m gave gains of 8.3 % for bank and 8.7 % for water on lines. We apply those averages only to the estimated contributions from lines in the old cut, leaving mapped water and its banks fixed.

- About 61 % of riverbank came from lines, giving $0.641 × (1 + 0.61 × 0.083) = 0.673$ % after rounding.
- Lines supplied 0.080 percentage points of open water, giving $1.952 + 0.080 × 0.087 = 1.959$ % after rounding.

This assumes that the lines left after mapped rivers take precedence have the same mix of widths and directions as the comparison network. The comparison preceded the correction at channel ends. We assume that correction has little effect on national shares.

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

![Habitats of a valley, from above and in section](../figures/valley.png)

*Figure 4.2. The rules at work on 50 m pixels in Wensleydale, 8 km by 8 km. The section follows the dashed line. A pixel is drawn as water if water fills half of it, and as riverbank if it holds any bank; the store keeps the true shares. No habitat was checked on the ground. Contains OS data © Crown copyright and database right. Channels rest on HadUK-Grid (Met Office) and the British Geological Survey's 1:625,000 geology. Numbers along the line: `figures/valley.csv`.*

![Where three groups of habitats lie in Britain](../figures/habitats.png)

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
