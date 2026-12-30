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
