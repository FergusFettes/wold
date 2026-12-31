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
