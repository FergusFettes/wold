## 10. Does it work?

### 10.1 Every check

**The evidence is mixed.** Of 25 checks, 11 pass, one passes in part and 13 fail. wold is mostly reliable on how much water rivers carry in a year and on where they run, but not on their width, depth or level. It gets the height of low ground right, but not its slope. It reproduces runs of dry and cold years, and gusts on German hills, but not gusts on British low ground. It mostly fails on water in the soil, on wet ground, and on what the soil is made of.

**How to read the table.** Measured places were divided at random into a development set, a test set and, where there are enough places, a sealed set that no one has opened. Rules were made on the development set. The scores are for the test set, or for all places where the check has no such division.

- *Times scored before* says how often earlier versions had been scored on the same test set. For this report, all sixteen checks that have a test set were scored once more, together, on one fixed version (Appendix D). Nothing was changed in response to the results. The counts for 3.1 and 3.2 include one scoring made outside the checks, for the rule of how a river's months are made. Once a test set has been scored it is no longer fresh, so a pass on it means that the rule still works, not that it is proved.
- *Changed after a scoring* says what was altered once a result had been seen. In one case, winter flow against summer flow, a pass followed two failures on the same gauges. In another, days of flow over the bank, the test set itself decided which rule was used.
- The *simplest rule* is one number for every place, the commonest class, or chance.
- The *pass marks* are our own, set before the first scoring except where the table says otherwise.

**The sealed set is still unopened.** Where a check has 30 places or more, a tenth were put aside. They are to be opened only for a release or a published claim, and the result will be kept whatever it says. None has been opened for version 0.1.0. Every score here therefore comes from places that are already open, most of them scored before. A pass on a sealed set would be stronger evidence than any in this table. With 13 of 25 checks failing, the sealed places are better saved for a later version that fixes those faults.

"Judged by" names what wold was measured against, not another model. Section 1.1 says more, and explains the use of lidar.

{{scores}}

![Scores against their marks and the simplest rule](../figures/scores.png)

*Figure 10.1. The thirteen checks whose score and mark are single numbers of the same kind. The bar is the pass mark, the open ring is the simplest rule, and wold's score is a blue dot where it passes and an orange cross where it fails; three checks have no simplest rule and so no ring. The distance from the ring shows what the model adds to a plain guess. Three do worse than their ring: wells, days over the bank and gusts. A fourth, topsoil, is left out because its mark is set class by class. Numbers: `figures/scores.csv`.*

**The rule for rooting depth was fitted too closely to its own data.** It is within a factor of 1.5 at 63 % of the trees it was built on and at 39 % of the others.

The command `wold cards` runs the checks (chapter 14). Earlier scores, the results expected beforehand and the list of scorings are in `checks/test_halves.yaml`.

**Bogs grown through time** were scored once, on 94,235 squares kept back, and tie with rainfall: 45.5 % of the squares called bog are correct, against 47.1 % when the same number of the rainiest squares is taken (section 8.1).

**Gleyed soil**, which is waterlogged for long enough each year to lose its rust colour, was also looked for in 2,531 pits of the National Soil Inventory of England and Wales, all from the development set. The share of a square that wold makes wet in winter does no better than chance at telling these soils from others: it scores 0.51, where chance scores 0.5. The mean depth of wold's winter water scores 0.62, and flatness of the ground alone scores 0.61 (`experiments/pits_gley.yaml`).

### 10.2 What the automatic tests check

These tests use made-up data. They check that the software does what it should, not that the model matches nature:

- Water balances to $10^{-7}$ mm. Over the 800-year runs with trees it is out by under $2 \times 10^{-7}$ mm (`experiments/switches.py`).
- Bases balance to $10^{-7}$ eq/m². Halving the time step changes final pH by under 0.02.
- The one-store soil rule gives the same result as weald's. No other shared rule is compared between the two codes (`GAP 14`).
- Britain calculated in pieces equals Britain calculated whole, to the last bit.
- Bank and water strips have the area that their rule says.
- The rate at which water rises from the water table agrees with a numerical integral within 2 %.
- Randomly drawn weather has the same mean as the average year.
- Every rule and number has a record of its source.

### 10.3 Other evidence

At the 43 COSMOS-UK sites, wold follows the seasonal cycle of soil moisture better than it follows month-to-month departures from it. River widths are better on the three larger rivers checked than on the two upland streams. The methods supplement gives these results, with separate checks on acidity, fen and bog water, floodplains and gusts. They also show where the model still falls short when a rule improves the overall score.

<!-- supplement-only -->

**Channel width (not fitted).** The rule compared with the mapped river (`experiments/river_width.py`):

| Place | Rule, m | Mapped, m |
|---|---|---|
| Newark, Trent | 63 | 63 |
| Glen Affric, river | 20 | 19 |
| Knepp | 5.6 | 6.3 |
| Carrifran | 3.6 | 6.2 |
| Moor House | 2.3 | 5.3 |

The rule is good for the three larger rivers. On the two upland streams it gives half the mapped width or a little more. Five places can reveal a gross error but cannot confirm the rule (`GAP 19`).

**Soil moisture (not fitted).** At 43 COSMOS-UK sites, 2015 to 2022, the median correlation is 0.94 for the yearly cycle, 0.61 for monthly departures and 0.75 for differences between summers. Organic soils do worse: 0.83, 0.40 and 0.61. This tests timing, not how many mm a soil holds. The three levels of detail for soil score nearly the same, so the test cannot choose between them (`experiments/moisture_check.py`; water table off).

**Acidity: the level is wrong, but there is some skill in ranking trees.**
- *Thirty years under 14 kinds of tree* in one garden in Poland (Reich et al. 2005). The run starts with 0.29 of the exchange sites held by bases, as measured in the garden's own Scots pine plots, so the starting level is given and not predicted. The amount of acid that fell with the rain is not known, so three guesses were run. The table gives the model's value less the measured one:

| Guess of acid, eq/m² a year | pH of the soil's water: mean, and range over species | pH as measured in water | Base saturation, percentage points |
|---:|---:|---:|---:|
| 0 | +1.08 (+0.45 to +1.41) | +1.73 | −6 |
| 0.1 | +0.56 (−0.05 to +0.87) | +1.24 | −16 |
| 0.2 | +0.10 (−0.45 to +0.41) | +0.77 | −25 |

- *No guess gets both pH and base saturation right.* Reich measured pH in water, which is the column where the model does worse. Across the species, the model's values correlate with measured base saturation at 0.54 and with measured pH at 0.63. The model spreads the species over 16 points of base saturation, where 25 were measured.
- Wet, base-poor ground becomes acid as it should: pH 4.0 to 4.8 at Ennerdale and Glen Affric, whichever tree stands there.
- **Lowland sand fails.** Thursley ends at pH 6.1 under pine. British heath soils measure 4 to 5 (`experiments/acidity.py`, `GAP 13`).

**A fen is only as wet as its supply of water.** On low fen peat the soil has a watertight base, the storage of peat, and up to a set amount of water a month from the stream (section 5.4). The table gives depth to water in m in Wicken's square, under forest, from 1950 on (`experiments/fens.py`):

| Supply, mm a month | Winter | Summer mean | Lowest in a year, median |
|---:|---:|---:|---:|
| 0 | 1.50 | 1.50 | 1.50 |
| 10 (default) | 0.63 | 0.70 | 0.82 |
| 20 | 0.13 | 0.30 | 0.41 |
| 40 | 0.00 | 0.14 | 0.18 |

- *This is consistent with other fens, but does not confirm the rule.* Chippenham Fen, 10 km away, has water at 0.05 m in winter and 0.43 in summer, falling to 1.0 (Environment Agency, secondhand). That lies between supplies of 10 and 40, which is a wide range. Fens fed by springs and rivers have summer means of 0.07 to 0.23 (Wheeler et al. 2004).
- *Without a supply the fen never refills.* Rain is 557 mm a year and potential evaporation 649.
- *Wet ground does not produce alder woodland in the model.* At 10 to 40 mm a month, lime, beech, elm and pine still lead and alder holds 1 to 3 % (`experiments/fens.yaml`). weald's wetness slows growth but kills no tree and stops no seedling. Even with every root in water all year, alder and willows reach only 12 %.
- *What really supplies a fen* is its springs, its river or outfall, and the land above it (`GAP 4`). The model has none of these.
- *Wicken's own water levels* were predicted first, then read once. Under open grass, from April 2010 to March 2011, summer water is predicted at 0.53 m against 0.48 measured, and winter at 0.44 against 0.11. Winter fails (`experiments/wicken.yaml`).

**A floodplain not used in development.** The water at Hunworth Meadow in Norfolk (Clilverd et al. 2013) was predicted first, using options from chapter 13 (a flood that soaks the soil, and evaporation from sun and wind), and the measurements were read once. Depth to water in the one well with published depths, in m below the ground:

| | 2007 | 2008 | 2009 |
|---|---:|---:|---:|
| June to September, measured | under 0.10 for most of it | 0.33 | 0.57 |
| wold | 0.16 | 0.82 | 0.68 |
| December to February after, measured | 0.04 | 0.04 | 0.10 |
| wold | 0.06 | 0.06 | 0.41 |

The winter values are read off a figure. All four pass marks were met, but they were set on averages over years: winters within 0.20 m, met at 0.12, and summers within 0.25, met at 0.22. A third was passed only on a technicality. Single years are further out, as the table shows.

This does not prove the flood rule. The meadow was full by January 2010, before its one flood that winter. Without floods wold leaves the water at 1.26 m, because it goes into winter too dry (`experiments/hunworth.yaml`, `experiments/refill.yaml`, `GAP 25`).

**A correction to drainage.** The bog results below were made before an error was corrected. For a strip of ground from a channel to a divide, the mean distance to the channel is half the strip length $L$. The code now uses the whole length in the term for a mound of water, $\pi^2/(4L^2)$, for loose and deep bog peat and for soil over watertight ground. Earlier runs used the mean distance there, which gave four times the flow at the same water level. The slope term already used the whole length. The scores below stand as recorded.

**Bogs need more than a watertight base.** Six British bogs were chosen by a fixed rule, in two sets. For each set the model's levels and a pass mark were fixed before the published levels were read (`experiments/bogs.yaml`). Depth of water below ground, m:

| Bog | Measured mean | Watertight base alone | With loose peat and moss added | Lowest in a year: measured | Watertight base alone | With loose peat and moss added |
|---|---|---|---|---|---|---|
| *First set* | | | | | | |
| Whim, blanket | 0.11 | 0.19 | 0.09 | | 0.56 | 0.29 |
| Whitendale, blanket | 0.10 | 0.04 | 0.04 | | 0.19 | 0.13 |
| Whixall, raised | about 0.10 (middle) | 0.62 | 0.18 (middle; mean 0.23) | | 0.92 | 0.37 |
| *Second set* | | | | | | |
| Portmoak, raised | 0.22 | 0.22 | 0.15 | 0.33 | 0.59 | 0.31 |
| Cross Lochs, blanket | 0.08 | 0.11 | 0.07 | 0.18 | 0.46 | 0.25 |
| Auchencorth, blanket | 0.04 | 0.13 | 0.12 | 0.35 | 0.61 | 0.30 |

- *The watertight base alone fails.* It misses the raised bog Whixall by half a metre, and in summer its water table falls about twice too far everywhere.
- *Two things were added.* **Loose surface peat** releases 0.40 of its volume as water at the surface, falling to the value of the peat below at 0.15 m, and lets water run off sideways fast when the water table is high (van der Schaaf 1999, Irish raised bogs). **Bog moss** evaporates 30 % less when water is more than 0.15 m down (Schouwenaars 1990, through van der Schaaf). No number was fitted, but both were chosen in the knowledge of how the first set had failed. Only the second set tests them.
- *Together they pass on the second set:* means within 0.10 m and yearly lows within 0.15 m at all three.
- *The gain is in dry summers, not in the mean.* On the second set the mean error is 0.05 m with or without them, and 0.07 m for a guess of 0.10 m everywhere.
- *How well the numbers are known.* Everything about loose peat comes from two raised bogs in the Irish Midlands. The 0.15 m is read off a figure that ends there. The sideways flow was measured with water no deeper than some 0.2 m. At the surface it ranges from 16 to 160,000 m² a day between 35 sites, with a median of about 800, so a single bog may be a hundred times off. The moss's 0.15 m and 30 % are for one species, *Sphagnum papillosum*, in a tank in the Netherlands. Peat under the loose top lets $4.4 \times 10^{-10}$ m/s through (Morris et al. 2022, with their term for the wettest climates, which is based on three samples of blanket peat). Without that term it would be 28 times more. On 1,520 bog habitats that changes the mean water level by under 0.1 mm at nine in ten (`experiments/bog_flow.py`).
- *The loose peat sheds too much water near channels.* At Auchencorth the water is within 0.04 m of the surface in 62 % of months, but never in the model. At Whixall it is within 0.10 m for 53 % of the time, against 2 % in the model. The difference in water level that drives the flow is probably too large. So the model should not be used to say how often water stands at a bog's surface.
- *All three rules are the default on open bog:* peat on the map where the average year has more rain than evaporation, with no trees, and with the water table on. They use peat's own storage and conductivity, and need the land's mean distance to a channel. Under trees, on fens and with `bog=False`, peat is treated as silt loam with nothing under it. The rain rule is an assumption; a fen in a wet place would be taken for a bog.
- *The measurements are uneven.* Auchencorth's 0.35 is the mean of only the three years with dry spells. Whixall's 0.10 is worked out from the share of wells within a depth and is not printed in the source.
- *Limits.* At Cross Lochs the model does not tell dry years from wet ones. Whixall and Portmoak were drained and later dammed. Auchencorth is 3 km from Whim. The map gives Portmoak as gravel and Auchencorth as till; both were run as peat, and by default the model would not recognise them as bogs (`GAP 20`). Several levels are read off figures.
- *Sources:* Leeson et al. 2025, Heinemeyer 2023, Laing and Williams 2023, Levy and Gray 2015, Helfter et al. 2015, Portmoak Community Woodland (`bogs.py`, `bogs_score.py`, `bogs_second.py`).

**Yearly gusts, compared with three stations** (check 5.4). The size of the gusts is not fitted to these stations; the spread from year to year is. The model's figures are for the gust expected once in ten years, and once in fifty.

| Station | Published, m/s | Model |
|---|---|---|
| Larkhill, southern England | 35 every 9 years, 42 every 90 | 12 and 12 % low |
| Eskdalemuir, a valley in the Southern Uplands | 35 every 4 years, 45 every 58 | 12 and 13 % low |
| Tiree, a low western island | 40 every 3 years, 49 every 31 | 11 and 10 % low |

The bulletin's own text puts 35 m/s at Larkhill once in 20 years, where its figure shows about 9.

**Places that can no longer serve as a test.** Their measurements have been read, or a number in the model comes from them:

- the six bogs above;
- Hunworth, and the five floodplains of section 5.4;
- Wicken Fen, with Chippenham and Catfield Fens;
- two Irish raised bogs and West Sedgemoor, whose peat gave numbers;
- the paired streams of Balquhidder;
- one more bog, whose published share of time near the surface was seen when the watertight base was added.

No water level from the Irish bogs or from West Sedgemoor has set or judged anything in wold, and none may.

**Not evaluated:** habitat areas, and drainage in mm (`GAP 15`).
<!-- end-supplement-only -->
