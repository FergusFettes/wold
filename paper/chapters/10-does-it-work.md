## 10. Does it work?

### 10.1 Verification

The test suite checks these, on made-up data:

- Water balances to 10⁻⁷ mm. Over the 800-year runs with trees it is out by under 2 × 10⁻⁷ mm (`experiments/switches.py`).
- Bases balance to 10⁻⁷ eq/m². Halving the step moves final pH by under 0.02.
- The one-store bucket equals weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain cut in pieces equals Britain cut whole, to the last bit.
- Bank and water strips have the area their rule says.
- The water table's rise agrees with a numerical integral within 2 %.
- Drawn weather has the mean of the average year.
- Every rule and number has a record of its source.

### 10.2 Evaluation

**The evidence is mixed.** Rivers, heights and weather mostly hold. Water in and under the soil, wet ground, soil texture and the acidity of lowland sand do not.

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

**Rules against measurements held back.** Pass marks are the project's own, set before the look; the full list is `checks/SCORECARDS.md`.

| What | Result on held-back data | |
|---|---|---|
| Heights of low ground, lidar | 94 % of pixels within 1 m | pass |
| Slope of low ground at 50 m, lidar | 1.17 times too steep | fail |
| River level beside the ground, lidar | 0.78 m out in the middle; mark 0.5 | fail |
| Yearly flow | 96 % of rivers within a factor of 2; mark 95 | pass; 94.9 % on the building half |
| Winter over summer flow | 1.20 times out; mark 1.3 | pass |
| River width; summer depth | 63 % and 45 % within 1.5; marks 70 and 50 | fail |
| Flood days, a rule by rock and season | 1.51 times out, one number for all 1.48 | fail; one number used |
| Rivers run as the map says | 0.23 % of length against the arrows | pass |
| Summer water table by three classes, wells | 73 % right, always saying deep 75 % | fail |
| Bog or fen, England Peat Map | finds 32 %, 83 % right | fail |
| Peat depth from maps | a factor of 1.65 out, one depth for all 1.79 | pass, by a little |
| Topsoil in three groups | 74 % right, always saying coarse 79 % | fail |
| Gleyed soil, 2,531 pits (building half only) | told from other soil no better than luck, 0.51 | fail |
| Rain's spread between years | 0.97 and 0.99 of the gauges' | pass |
| Gusts on German hills | right on average, typically 11 % out | pass; 11 % too calm on four British hills |

**A floodplain not used in building.** Hunworth Meadow in Norfolk (Clilverd et al. 2013) was foretold with the options of section 13, a flood that soaks the soil and evaporation from sun and wind, and read once. Water in the one well with published depths, m under the ground:

| | 2007 | 2008 | 2009 |
|---|---:|---:|---:|
| June to September, measured | 0.10 | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

All four marks were met. This does not prove the flood rule: the meadow was full by January 2010, before its one flood that winter. Without floods wold leaves it at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

**A floor mends Moor House.** With silt loam's properties the water table is 20 m down. With a floor at the foot of the soil, water stands within 0.05 m of the surface in 88 % of months. The published figure is 83 % of the time, rarely deeper than 0.20 m (Smart et al. 2013); the model is deeper than that in 9 % of months. Peat's own storage, yield and conductivity change this by a point at most. Nothing was fitted (`experiments/peat.py`).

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

**The trees at Carrifran.** Drier years move the model towards the pollen record there: more hazel, less elm. But it has no oak, which the record may hold, and about 12 % lime, which is wrong for that valley (`experiments/storage.py`). Lime depends on weald's seed rule more than on wold.

**Yearly gusts, against three stations** (`experiments/gusts.py`). The size of the gusts is not fitted to them; the spread from year to year is.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern lowland | 35 every 9 years, 42 every 90 | 8 % low |
| Eskdalemuir, southern uplands | 35 every 4 years, 45 every 58 | 5 to 7 % high |
| Tiree, western coast | 40 every 3 years, 49 every 31 | 13 to 14 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years where its figure shows about 9.

**Not evaluated:** habitat areas, flood days, drainage in mm, the water table's level anywhere but on bogs (`GAP 15`).
