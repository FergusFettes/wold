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
