## 10. Does it work?

### 10.1 Every check

**The evidence is mixed.** Of 25 checks 11 pass, one passes in part and 13 fail. How much water rivers carry in a year, and where they run, mostly holds; their width, depth and level do not. The height of low ground holds and its slope does not. Runs of dry and cold years hold, as do gusts on German hills; gusts on British low ground do not. Water in the soil, wet ground, and what the soil is made of mostly fail.

**How to read the table.** Places were dealt by chance into a building part, a test part and, where there are enough, a sealed part that no one has opened. Rules were made on the building part. The scores are of the test part, or of all places where the check has no parts. *Looks before* says how often the same test part had been scored by earlier versions; it was then read once more, all sixteen checks that have one together, at the frozen evaluation version (Appendix D), and nothing was changed for what came out. The counts for 3.1 and 3.2 hold one look made outside the checks, for the rule of how a river's months are made. After a look a test part is no longer fresh, so a pass on it means that the rule still holds, not that it is proved. *Changed after a look* names what was. In one case, winter against summer flow, a pass followed two failures on the same gauges. In another, days over the bank, the test part itself chose the rule. The *simplest rule* is one number for all, the commonest class, or luck. The marks are the project's own, set before the first look but where the table says otherwise.

**The sealed part is still shut.** Where a check has 30 places or more, a tenth were put away, to be opened only for a release or a claim that is published, and the result kept whatever it says. None has been opened for version 0.1.0. Every score here is therefore of places already open, most of them looked at before, and a pass on a sealed part would be stronger evidence than any in this table. With 13 of 25 checks failing, the sealed places are worth more to a later version that mends them.

"Judged by" names what wold was measured against, not another model; section 1.1 says more, and why lidar is there.

{{scores}}

![Scores against their marks and the simplest rule](../figures/scores.png)

*Figure 10.1. Thirteen checks whose score and mark are single numbers of one kind; three have no simplest rule and so no ring. Three do worse than their ring: wells, days over the bank and gusts. A fourth, topsoil, is left out as its mark is by class. wold passes where its point lies on the better side of the bar. Its distance from the open ring is what the model adds to a plain guess. Numbers: `figures/scores.csv`.*

**Rooting depth was fitted too closely.** It is within a factor of 1.5 at 63 % of the trees it was built on and at 39 % of the others.

`wold cards` runs them (chapter 14). Earlier scores, the forecasts and the list of looks are in `checks/test_halves.yaml`.

**Bogs grown through time** were scored once, on 94,235 squares held back, and tie with rain: 45.5 % of the squares named are right, for 47.1 % by taking as many of the rainiest (section 8.1).

**Gleyed soil** was also looked for in 2,531 pits of the National Soil Inventory of England and Wales, all from the building part. How much of a square wold has wet in winter tells them from other soils no better than luck, 0.51 where 0.5 is luck. The mean depth of its winter water gives 0.62, and flatness alone 0.61 (`experiments/pits_gley.yaml`).

### 10.2 What the test suite holds

The test suite checks these, on made-up data:

- Water balances to $10^{-7}$ mm. Over the 800-year runs with trees it is out by under $2 \times 10^{-7}$ mm (`experiments/switches.py`).
- Bases balance to $10^{-7}$ eq/m². Halving the step moves final pH by under 0.02.
- The one-store bucket equals weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain cut in pieces equals Britain cut whole, to the last bit.
- Bank and water strips have the area their rule says.
- The water table's rise agrees with a numerical integral within 2 %.
- Drawn weather has the mean of the average year.
- Every rule and number has a record of its source.

### 10.3 Other evidence

Soil moisture from the engine tracks the seasonal cycle at the 43 COSMOS-UK sites better than monthly departures. River widths work better on the three larger rivers checked than on the two upland streams. Also in the methods supplement are separate checks on acidity, fen and bog water, floodplains and gusts. They describe where the model falls short even when a rule improves an aggregate score.

<!-- supplement-only -->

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

**Acidity fails in its level, and has some skill in ranking trees.**
- *Thirty years under 14 kinds of tree* in one garden in Poland (Reich et al. 2005). The run begins from 0.29 of the exchange sites held by bases, as the garden's own Scots pine plots have it, so that level is given and not foretold. How much acid came down is not known, so three guesses were run:

| Guess of acid, eq/m² a year | pH of the soil's water, less measured: mean, and by species | pH as measured in water, less measured | Base saturation, less measured, points |
|---:|---:|---:|---:|
| 0 | +1.08 (+0.45 to +1.41) | +1.73 | −6 |
| 0.1 | +0.56 (−0.05 to +0.87) | +1.24 | −16 |
| 0.2 | +0.10 (−0.45 to +0.41) | +0.77 | −25 |

- *No guess gets both right.* What Reich measured is pH in water, the harder of the two columns. Over the species the model follows base saturation with a correlation of 0.54 and pH with 0.63, and spreads them over 16 points of base saturation where 25 were measured.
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
| June to September, measured | under 0.10 for most of it | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

The winters are read off a figure. All four marks were met, but they were on means of years: winters within 0.20 m, met at 0.12, and summers within 0.25, met at 0.22; a third was passed by the letter only. Single years miss by more, as the table shows. This does not prove the flood rule: the meadow was full by January 2010, before its one flood that winter. Without floods wold leaves it at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

**Correction to drainage.** The bog results below predate the correction in #63. For a strip from a channel to a divide, the mean distance to the channel is half the strip length $L$. The engine now uses the whole length in the mound term $\pi^2/(4L^2)$ for loose and deep bog peat and for soil over tight ground. Earlier runs used the mean there, giving four times the mound flow at the same water level. The slope term already used the whole length. The scores below stand as recorded.

**Bogs need more than a floor.** Six British bogs were chosen by a rule, in two sets. For each set the model's levels and a pass mark were fixed before the published levels were read (`experiments/bogs.yaml`). Depth of water below ground, m:

| Bog | Measured mean | Floor alone | Floor, loose peat and moss | Lowest of a year: measured | Floor alone | With loose peat and moss |
|---|---|---|---|---|---|---|
| *First set* | | | | | | |
| Whim, blanket | 0.11 | 0.19 | 0.09 | | 0.56 | 0.29 |
| Whitendale, blanket | 0.10 | 0.04 | 0.04 | | 0.19 | 0.13 |
| Whixall, raised | about 0.10 (middle) | 0.62 | 0.18 (middle; mean 0.23) | | 0.92 | 0.37 |
| *Second set* | | | | | | |
| Portmoak, raised | 0.22 | 0.22 | 0.15 | 0.33 | 0.59 | 0.31 |
| Cross Lochs, blanket | 0.08 | 0.11 | 0.07 | 0.18 | 0.46 | 0.25 |
| Auchencorth, blanket | 0.04 | 0.13 | 0.12 | 0.35 | 0.61 | 0.30 |

- *The floor alone fails.* It misses the raised bog Whixall by half a metre, and in summer its table falls about twice too far everywhere.
- *Two things were added.* **Loose surface peat** yields 0.40 at the surface, falling to that of the peat below at 0.15 m, and lets water run off sideways fast when the table is high (van der Schaaf 1999, Irish raised bogs). **Bog moss** evaporates 30 % less when water is more than 0.15 m down (Schouwenaars 1990, through van der Schaaf). No number was fitted, but both were chosen knowing how the floor missed the first set; only the second set tests them.
- *Together they pass on the second set:* means within 0.10 m and yearly lows within 0.15 m at all three.
- *The gain is in dry summers, not in the mean.* On the second set the mean error is 0.05 m with or without them, and 0.07 m for a guess of 0.10 m everywhere.
- *How well the numbers are known.* All that is said of loose peat comes from two raised bogs in the Irish Midlands. The 0.15 m is read off a figure that ends there. The side-flow was measured with water no deeper than some 0.2 m, and at the surface it runs from 16 to 160,000 m² a day between 35 sites, about a middle of 800, so one bog may be a hundred times off. The moss's 0.15 m and 30 % are of one kind, *Sphagnum papillosum*, in a tank in the Netherlands. Peat under the loose top lets $4.4 \times 10^{-10}$ m/s through (Morris et al. 2022, with their term for the wettest climates, which rests on three samples of blanket peat). Without that term it would be 28 times more; on 1,520 bog habitats that moves the mean water by under 0.1 mm at nine in ten (`experiments/bog_flow.py`).
- *The loose peat sheds too much near channels.* At Auchencorth water is within 0.04 m of the surface in 62 % of months and never in the model; at Whixall within 0.10 m 53 % of the time, and 2 % in the model. The head that drives the flow is probably too large. So the model should not be used to say how often water stands at a bog's surface.
- *All three are the default on open bog:* peat on the map where the average year has more rain than evaporation, with no trees, and with the water table on. They come with peat's own storage and conductivity, and need the land's mean distance to a channel. Under trees, on fens and with `bog=False`, peat is silt loam with nothing under it. The rain rule is an assumption; a fen in a wet place would be taken for a bog.
- *The measured side is uneven.* Auchencorth's 0.35 is the mean of only the three years with dry spells. Whixall's 0.10 is worked out from the share of wells within a depth and is not printed.
- *Limits.* At Cross Lochs the model does not tell dry years from wet ones. Whixall and Portmoak were drained and later dammed. Auchencorth is 3 km from Whim. The map gives Portmoak gravel and Auchencorth till; both were run as peat, and by default the model would not know them for bogs (`GAP 20`). Several levels are read off figures.
- *Sources:* Leeson et al. 2025, Heinemeyer 2023, Laing and Williams 2023, Levy and Gray 2015, Helfter et al. 2015, Portmoak Community Woodland (`bogs.py`, `bogs_score.py`, `bogs_second.py`).

**Yearly gusts, against three stations** (check 5.4). The size of the gusts is not fitted to them; the spread from year to year is. Model figures are for the gust of ten years, and of fifty.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern England | 35 every 9 years, 42 every 90 | 12 and 12 % low |
| Eskdalemuir, a valley in the Southern Uplands | 35 every 4 years, 45 every 58 | 12 and 13 % low |
| Tiree, a low western island | 40 every 3 years, 49 every 31 | 11 and 10 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years where its figure shows about 9.

**Places already looked at.** Their measurements have been read, or a number of the model comes from them, so none can test wold again: the six bogs above; Hunworth, and the five floodplains of section 5.4; Wicken Fen, with Chippenham and Catfield Fens; two Irish raised bogs and West Sedgemoor, whose peat gave numbers; the paired streams of Balquhidder; and one more bog, whose published share of time near the surface was seen when the floor was made. No water level of the Irish bogs or of West Sedgemoor has set or judged anything in wold, and none may.

**Not evaluated:** habitat areas, and drainage in mm (`GAP 15`).
<!-- end-supplement-only -->
