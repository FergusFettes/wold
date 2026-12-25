## 13. Rules tried and dropped

Each of these can be switched on by name, or lives in `experiments/`. None is a default.

| Rule | What it gave | Why it is off |
|---|---|---|
| **Evaporation from sun, damp, wind and warmth** (FAO-56, `--evaporation sun`, `sun_soil`) | Yearly evaporation within 7 % at 50 weather stations at every height, where Thornthwaite is up to 18 % too high on hills. Yearly flow within a tenth at 48 % of building gauges, from 32 | Asks 40 % more from March to June on low ground: fens dry, alder falls from 11 to 2 % at Wicken with trees (`sun_wind_evaporation.yaml`) |
| **River months over thirty recorded years** (`waits="recorded"`) | On 198 gauges held back, each month 0.11 of the mean flow out, from 0.24; autumn on time, from 0.68 months late; year within a tenth at 54 %, from 36 | Goes with the evaporation above. Under 800 mm of rain, winter over summer is worse, 1.56 times out from 1.46 (`river_recorded.yaml`) |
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
