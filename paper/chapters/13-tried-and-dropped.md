## 13. Rules tried and dropped

None of these is a default. A name in brackets with two dashes is an option of `experiments/switches.py`, which runs single places; one without is an argument of the Python function. The rest live in `experiments/`.

| Rule | What it gave | Why it is off |
|---|---|---|
| **Evaporation from sun, damp, wind and warmth** (FAO-56, `--evaporation sun`, `sun_soil`) | Yearly evaporation within 7 % at 50 weather stations at every height, where Thornthwaite is up to 18 % too high on hills. Yearly flow within a tenth at 48 % of building gauges, from 32 | Open. It asks some 40 mm more from March to June on low ground, 15 to 18 %. In weald's trees alder fell from 11 to 2 % of the wood at a fen, and dry woods did not change. The fens it was tried on were too dry before it, 0.5 m down in winter where 0.12 was measured. That rule has been mended since (5.4). On the mended rule the wells tie and soil moisture at 43 stations follows the year better, 0.96 for 0.93, but the trees have not been run again (`evaporation_again.yaml`) |
| **A flood that soaks the soil** (`--flood-soak`) | With 20 steps a month, winter water at Wicken 0.06 m from 0.32, measured 0.11; summer 0.27 from 0.48, measured 0.48 | Over an open floor it moves no season by more than 0.02 m, so on gravel it stands in for water from below. No fair run with trees yet: with one step a month a flood counts as a whole month at the surface (`flood_soak.yaml`, `GAP 26`) |
| **An open floor over chalk, sand and gravel** (`through`), the river's height from bankfull flows measured at 141 gauges | With 20 steps a month, Hunworth's summers 0.26, 0.42 and 0.53 m, measured 0.10, 0.33 and 0.57; Boxford 0.49 in summer and 0.20 in winter, measured 0.18 and 0.11. Nearer than a shut floor at both, in both seasons | Under weald's trees the floodplain at Upavon, on chalk, goes from 15 m²/ha led by alder to 42 led by beech (`bench_floor.yaml`); its own test, at another meadow, is unread |
| **A water table by rock** (`rock_table`) | The swing within a year is right on four rocks of five | Depth class right at 68 % of wells, from 73 (`rock_water.yaml`) |
| **Water perched on tight subsoil** (`perch`) | Little more than the share of tight ground says by itself, without any water worked | Makes rivers no better; the leak it needs is 100 to 1,000 times under those measured near the surface (`perched.yaml`) |
| **Peat on wet hills** (`--peat hill`) | Finds 60 % of mapped peat from 32; 68 % right from 83 | Short of its marks, 80 and 70 % |
| **Snow by drawn days** (`snow="drawn_days"`) | Days of lying snow right to 400 m | Coldest rivers worse, 1.29 times out from 1.27 (`snow_days.yaml`) |
| **Wider swings of rain** (`--rain-swing`) | Mends TerraClimate's spread at gauges | Not needed with the Met Office's grid; up to a fifth too wide where the swing was right (`rain_swing.yaml`) |
| **Hollows on floodplains** | Closed hollows are 8 % of floodplain, 0.21 m deep, by 10 m terrain | Not run with trees (`backswamps.yaml`) |
| **Seepage at the foot of slopes** | Places wet ground worse: 3.3 times better than chance at finding fen, from 4.2 | Dropped (`seepage.yaml`) |
| **Forest water by type of tree**: rain caught and water breathed told apart for needles and broad leaves | Neither of two rules was nearer the paired streams at Balquhidder, one forested and one moor, than one share of rain for all | Dropped |
| **Flood days by rock and season** | No better than one number on gauges held back | Dropped (`floods.yaml`) |
| **Season of floods by size of basin** | Winter has 0.91 of flood days under 50 km² and 0.90 over 1,000 | One number stays (`flood_season.yaml`) |
| **Peat that creeps over its neighbours** | Starts nearer the dates; no better map, order or depth | Kept as an experiment (`bog_history.yaml`) |
| **Texture rules for water held** | Five rules miss by 44 to 60 mm a metre; 150 mm everywhere misses by 40 | 150 mm stays (`water_held.yaml`) |
| **Heights from lidar** for cells under 1 km in England (`ea_lidar`) | Mends crags: slope in the Lakes nearer the truth | Shows today's drained and banked plain: on the Humber floodplain falls from 81 to 52 % of the box and wetness rises by 21 % (`lidar_cells.yaml`) |
| **Great floods that back up side streams** (branch `backwater`) | By the Thames finds 77 % of mapped river silt, from 62 | Calls 23 % of that land floodplain, and only 27 % of it is silt (`store_recut.yaml`) |
| **Rivers as the terrain lets them run** (`follow="terrain"`) | A better floodplain by the Thames, 71 % of its silt | Great rivers ran backwards: 2.9 % of length against the map's arrows where flow is over 10 m³/s (`river_arrows.yaml`) |
| **Rivers of the drowned land from the shape of the sea floor** | 27 % of their length near a mapped old channel; shifted at random, 21 % | Mark was 60 %. Old channels of the North Sea are buried (`drowned_rivers.yaml`) |
| **Valley floors under dammed lakes** by rule | The middle reservoir gets 0.37 of its known volume | Mark was 0.67 to 1.5; the ground there stays flat (`drowned_valleys.yaml`) |
