## 10. Does it work?

### 10.1 Every check

**The evidence is mixed.** Of 25 checks 11 pass, one passes in part and 13 fail. How much water rivers carry in a year, and where they run, mostly holds; their width, depth and level do not. The height of low ground holds and its slope does not. Runs of dry and cold years hold, as do gusts on German hills; gusts on British low ground do not. Water in the soil, wet ground, and what the soil is made of mostly fail.

**How to read the table.** Places were dealt by chance into a building part, a test part and, where there are enough, a sealed part that no one has opened. Rules were made on the building part. The scores are of the test part, or of all places where the check has no parts. *Looks before* says how often the same test part had been scored by earlier versions; it was then read once more, all checks together, at the version this report describes, and nothing was changed for what came out. After a look a test part is no longer fresh, so a pass on it means that the rule still holds, not that it is proved. *Changed after a look* names what was. In one case, winter against summer flow, a pass followed two failures on the same gauges. In another, days over the bank, the test part itself chose the rule. The *simplest rule* is one number for all, the commonest class, or luck. The marks are the project's own, set before the first look but where the table says otherwise.

{{scores}}

**Rooting depth was fitted too closely.** It is within a factor of 1.5 at 63 % of the trees it was built on and at 39 % of the others.

`wold cards` runs them (chapter 14). Earlier scores, the forecasts and the list of looks are in `checks/test_halves.yaml`.

**Bogs grown through time** were scored once, on 94,235 squares held back, and tie with rain: 45.5 % of the squares named are right, for 47.1 % by taking as many of the rainiest (section 8.1).

### 10.2 What fails, and what that means

**Water in the ground (2.4, 4.1).** wold has one water table for each square kilometre, drained by its stream. In chalk and sandstone the true table lies deep under hills and swings with the rock; in clay country rain stands on tight subsoil far above any table. wold has neither, so it says less than the plain guess of "deep" about wells, and finds none of 41 gleyed soils, those wet long enough each year to lose their rust colour. Two repairs were tried and are off: a table by rock, and water perched on subsoil (chapter 13). *Do not use wold for how wet a clay soil is, or for how deep a well stands.*

**Where peat is today (2.2).** The rule reads peat from the geology map, which shows only thick peat. What it names is right five times in six, and it misses two squares in three. Hill peat is missed most. A rule by rain and slope finds 60 % and is wrong a third of the time, so it stays off. *Do not take ground without mapped peat for dry ground in the hills.*

**Soil (4.2, 4.5a).** Texture is one name for a square kilometre, and most British topsoils in the check are sandy, so always saying sandy wins. The rooting rule takes the least of what the tree's kind, the soil's depth and the summer water allow. It did well on the trees it was made on and no better than the kind alone on others. The likely reason is that soil depth, one of the three, is itself a guess.

**Width, depth and level of rivers (1.6, 3.3, 3.4).** Width and depth come from flow alone, and rivers of one flow differ by more than the mark allows, by bank, bed and what people did to them. Both rules are far better than one number for all rivers. The level of the river beside the ground is a middle over 50 m pixels, which are wider than most rivers. *Floodplains, whose limits hang on that level, are drawn from it and share its error.*

**Days over the bank (3.7).** A rule by rock and by the river's own seasons was no better on other gauges than one number, 2.2 days a year for all. The engine uses the one number. Rivers run from 0.4 to 11 days, so *a flashy or a chalk stream is wrong by a factor of up to five.*

**Slope (1.2).** On low ground pixels of 50 m, whose heights are given to a tenth of a metre, are 1.17 times steeper than lidar has them, by noise. On steep ground they agree. It matters little to trees and more to where water stands.

**Gusts on low ground (5.4).** Two of three stations are 10 to 13 % windier than wold has them, read from an old figure. Hills do better (5.5). A tenth more wind changes the years between damaging storms three- to fivefold.

**Narrow places on the way of a walker (6.11, 6.12).** They move when the pixels or the box change, so they are not a map of anything yet (section 4.9).

**The same answer (0.2)** passes in the part tested, places alone, in a batch and in pieces. Rivers cut from a box have not been compared with the national run.

### 10.3 What the test suite holds

The test suite checks these, on made-up data:

- Water balances to 10⁻⁷ mm. Over the 800-year runs with trees it is out by under 2 × 10⁻⁷ mm (`experiments/switches.py`).
- Bases balance to 10⁻⁷ eq/m². Halving the step moves final pH by under 0.02.
- The one-store bucket equals weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain cut in pieces equals Britain cut whole, to the last bit.
- Bank and water strips have the area their rule says.
- The water table's rise agrees with a numerical integral within 2 %.
- Drawn weather has the mean of the average year.
- Every rule and number has a record of its source.

### 10.4 Other evidence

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

**A floodplain not used in building.** Hunworth Meadow in Norfolk (Clilverd et al. 2013) was foretold with the options of section 13, a flood that soaks the soil and evaporation from sun and wind, and read once. Water in the one well with published depths, m under the ground:

| | 2007 | 2008 | 2009 |
|---|---:|---:|---:|
| June to September, measured | 0.10 | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

All four marks were met. This does not prove the flood rule: the meadow was full by January 2010, before its one flood that winter. Without floods wold leaves it at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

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

**Yearly gusts, against three stations** (`experiments/gusts.py`). The size of the gusts is not fitted to them; the spread from year to year is.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern lowland | 35 every 9 years, 42 every 90 | 8 % low |
| Eskdalemuir, southern uplands | 35 every 4 years, 45 every 58 | 5 to 7 % high |
| Tiree, western coast | 40 every 3 years, 49 every 31 | 13 to 14 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years where its figure shows about 9.

**Not evaluated:** habitat areas, flood days, drainage in mm, the water table's level anywhere but on bogs (`GAP 15`).
