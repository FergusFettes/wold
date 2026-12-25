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

**How much a soil holds.** The default is 150 mm a metre (prior). The runs in chapter 11 mostly use measured values by texture instead (Agricultural Land Classification JP069, 2025, table 14), at moderate structure and without stones. `GAP 5`.

**Soil depth** is assumed, 1.5 m on the flat and less with slope (section 4.7, `GAP 8`).

**Drought index**, passed to weald: water drawn over water wanted, over months of 5.5 °C or more. It is adapted from Bugmann (1996, eq. 6), who gives the shortfall and not the share met, and over the whole year. weald stops a tree's growth when it falls to a limit set by species: 0.75 for oak and ash, 0.92 for alder.

### 5.4 Water table

**One store for each cell, drained by its stream.** With $S$ in mm over stream level and $G$ the net gain from all habitats:

$$\frac{dS}{dt} = G - \frac{S}{45\ \text{days}}, \qquad \text{level} = \frac{S}{1000\,S_y}$$

$S_y$ is specific yield, the share of the ground that drains (Johnson 1967, table 29). The 45 days is from Brutsaert (2008), who gives 45 ± 15. The step is solved exactly.

**The table has a cap**, where the whole place would be saturated: $S \le 1000\,S_y \sum_h a_h z_h$, with $a_h$ a habitat's share of the land and $z_h$ its height over the stream. What would lift it further goes to the stream in the same step. The cap uses the mean height, so low ground can be under water while the table is still below it.

**The table can fall below the stream, and then the stream feeds the ground without limit.** At the fen it does so on balance in 88 % of years, lending 111 mm a year. On the coast the figures are 75 % and 61 mm, at Newark 74 % and 52 mm (`experiments/water_budget.py out/e1-river river`).

**A limit can be switched on** (level `limited`), and the runs with trees use it. The stream then lends no more than it carries that month, and only for the share of the land it reaches. The riverbank takes its water first. For single places, what one square takes is not missed in the next.

**On a map the water is handed down.** Squares are worked from the hills to the sea, month by month. What came to a square, less what it took, plus what it gave, comes to the next one down, which the largest stream of each square names. Over 15 recorded years this cuts what the Fens take from their rivers in summer from 11.5 to 1.7 m³/s, and changes nothing in Wales or the Highlands (`experiments/river_pass.py`). That run, and all runs with trees quoted in this report, read an earlier file of river lines, `britain-280331b6`. It has the same rivers and differs only in their months of flow, which such a run reads for no river but those that come in over the edge of its box. On a box that cuts the four great rivers of the Fens the two files put summer water within 0.0002 m of each other (`experiments/fens_networks.yaml`). There are no days on the way, and a river is one square wide (`GAP 27`).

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

**What the ground under the soil carries** (rule `measured flows of the ground`). Rocks and loose covers are sorted into 27 and 15 units, finer than the classes of 4.7. Each has a flow from tests. Rock has a transmissivity $T$, what a metre of its width passes sideways, m² a day. Loose cover has $T = K\,D$, with $K$ its conductivity, m a day, and $D$ the metres of it that are wet, 10 (assumed) or 2 for peat, hillwash and brickearth. What it lets *down* is told apart where tests do so.

| Ground | $T$ of rock, or $K$ of cover | Source |
|---|---:|---|
| Permo-Triassic sandstone | 206 | Allen et al. 1997, 763 sites |
| Old Red Sandstone, Scotland; Wales | 61; 14 | Graham et al. 2009; Jones et al. 2000 |
| Millstone Grit; older hard rock | 26; 19 | Jones et al. 2000 |
| Mercia Mudstone | 0.1 | Hobbs et al. 2002 |
| London Clay and the other soft clays | 0.003 | Dixon 2018; Chandler 1990 |
| glacial sand and gravel; river terrace, as glacial | 3.4 | MacDonald et al. 2012, 8 sites |
| till, sandy; clayey | 0.027; 0.0025 | MacDonald et al. 2012, 13 sites; Klinck et al. and Wealthall et al. |
| chalk, limestone; other sandstone; river mud, peat | 100; 20; 1 and 0.5 | assumed |

Most rock values are middles of pumped holes, which are sunk where water is hoped for, so they lean high. The Scottish values for cover come from one county, Moray. **Today's water does not use this rule.** Peat grown through time does (8.1), to tell where rain cannot get away, and so does a map of tight subsoils that can be asked for by name.

**Rise.** Water rises from the table to the foot of the soil, $z$ m above it, at no more than (Gardner 1958):

$$q = K_s \left(\frac{\pi/n}{\sin(\pi/n)}\,\frac{h_b}{z}\right)^{n}, \qquad n = 2 + 3\lambda, \quad q \le K_s$$

$K_s$ is saturated conductivity, $h_b$ bubbling pressure and $\lambda$ the pore-size index, by texture (Rawls et al. 1983, whose printed conductivity is half the full one and is doubled here; Rawls et al. 1992, secondhand). In silt loam that is 8 mm a day over 1 m and 1.3 over 2 m; in clay, 2.5 and 0.4 (`experiments/height_need.py`). Of the textures that the parent material map names for a square (section 4.7), the engine takes the first, or the coarsest where yearly rain is over 800 mm. Where none is named, and on ground a river laid, it takes one by rock and loose cover (`GAP 9`). It puts 74 % of measured topsoils in the right one of three groups; the rock and cover alone, 33 %; always saying sandy, 79 % (check 4.2). Rise only meets demand the soil could not. It never refills the soil (`GAP 10`).

**Held floodplain water** (`held_floodplain`). Soil tubes at five floodplains (House et al. 2016; Stutter et al. 2026) show summer water 0.2 to 0.9 m under the ground, and a table that falls to the stream puts it 1.7 to 3.4 m down (`experiments/floodplain_level.yaml`). So floodplain soil has a floor at its foot. Water over it leaves only sideways, in a time of $4 S_y L^2 / (\pi^2 K D)$, where $L$ is half the floodplain's width along one kilometre of river and $D$ the soil's depth. $S_y$ and $K$ are those of the soil's texture, so no number is fitted. At two floodplains not used in choosing the rule, the mean miss is 0.36 m, against 2.0 m where the soil drains to the table. It is too wet in winter at three of the five, by 0.35 to 0.55 m. wold's figures are for floodplain squares near four of the sites, whose own coordinates are not published.

**Fen.** Mapped peat where rain does not exceed evaporation is fen. On its floodplain and valley floor, with or without trees, a floor lies at the foot of the soil and lets nothing through. The peat holds 0.33 of its volume for plants (JP069, table 14) and yields 0.12 (West Sedgemoor on the Somerset Levels, 0.10 to 0.14, Gilman 1990, secondhand). While there is room above the floor the stream gives up to 10 mm a month (Catfield Fen, Gilvear 1997, secondhand), and never more than it carries. Water above the surface runs off. The 10 mm is one site's and provisional: with grass, the summer level at Wicken is right to 0.05 m and the winter level 0.33 m too deep (`experiments/wicken.yaml`). These rules hold the right depth of water where a floodplain or fen is, and do not say which ground is one: off peat, land they keep within 0.5 m of water in summer takes in 26 % of England's mapped fen, the lowest ground of the same area 36 % (`experiments/wet_ground.yaml`).

**River under the bank** (level `river`). Under the riverbank the water stands at the river's level, whatever the shared table does. The bank draws from the river and drains to it. By default the river does not rise or fall with the season. A monthly level can be given instead. With one made from runoff, seven banks were tested without trees: six stay fully supplied, and at Newark, where the bank is 2.9 m high, a third of years become too dry for alder. Summer flow in that test comes from one 45-day store with no deep groundwater, so summer levels are probably too low (`experiments/river_stage.py`, `GAP 7`).

**Wetness** is the share of roots below the water: $0.966^{100 z}$, where $z$ is here the depth of the water in m. weald reads it as waterlogging. In wold, waterlogged roots still draw water at the full rate.

### 5.5 Slope wetness (tiles only)

The tiles also carry a wetness for weald's one-way coupling, from the slope and the land above it:

$$w = \min\!\left(\frac{R\,a}{T \tan s},\ 1\right)$$

$R$ is runoff, $a$ the area drained per metre of contour, $T$ transmissivity (O'Loughlin 1986; Montgomery and Dietrich 1994). $T$ is assumed: 5 to 100 m² a day by rock. Trust the pattern, not the level. The engine does not use it.
