## 8. Through time

### 8.1 Growing peat (runs through time)

Peat is dead plant matter that builds up because it rots slowly in wet ground. This section explains how wold grows it, century by century, then compares the result with today's peat maps and with dated peat. In short: wold places today's bogs no better than a simple rainfall rule does, and it cannot say when a bog began.

#### How the ground changes

**The ground can change during a run.** The engine holds the area, soil depth, height, texture and distance to a channel of each piece of ground, and which of it is bog (`Engine.ground`). `reshape` changes these between steps. Each habitat keeps its water. Water that the new ground cannot hold runs off, and is counted as runoff.

**The ground is updated once a century,** using 20 years of water calculated in 20 steps a month. The amount of litter is averaged over those years, not the depth of the water. This matters because the amount of litter that survives falls so quickly with depth to water that wet years supply most of it. Compared with updating the ground every ten years, 99.4 % of squares agree on whether they are bog, and nine depths in ten are within 1.9 % (`experiments/peat_nation.yaml`).

#### How peat grows and rots

**Growth.** Bog plants grow $60.06\,T^{1.134}$ g/m² a year, with $T$ the mean temperature in °C. This is adapted from a fit at Moor House by Swinnen et al. (2019, eq. 7). We left out their term for how wet the ground is.

**Litter decay.** The more a batch of litter has rotted, the slower it rots: $dm/dt = -k\,m^2/m_0$, with $m$ what is left of the original $m_0$. For bog plants $k$ is 0.22 a year. That is our average from Frolking et al. (2010, table 1), with 0.55 of the litter from moss, at 0.09, and 0.45 from other plants, at 0.37. For the sedges of fens it is 0.57 (the same table). Part of the litter is roots, laid down through the depth they reach: 0.80 of the growth of sedges, and 0.28 of a bog's.

**From loose upper peat to old peat below.** Peat has a loose upper layer (acrotelm) and an older, denser layer beneath it (catotelm). How much litter survives to reach the lower layer depends on how long it lay above the water, with fresh litter at 50 kg/m³. Under the water litter continues to rot at 0.3 of the full rate, and the rate falls to about a third (1/e) for each further 0.3 m of depth.

**Old peat** rots at $10^{-4}$ a year in water (Clymo 1984) and at 2.15 % a year where it is dry (Swinnen et al. 2019). *These two rates do not belong together.* Swinnen and others fitted the 2.15 % together with a rate of 0.24 % a year in water, 24 times faster than Clymo's. Combining the two is our own choice, and it lets bogs grow deeper than either paper's own rates would.

All rates are for 10 °C, change with temperature as in Swinnen et al., and stop where the year's mean is under −4 °C. Peat weighs 128 kg/m³, the average of the 35 samples used (Swinnen et al. 2019), with a scatter of 63.

*A known error in the runs shown here.* When calculating how a mound of water drains on watertight ground and peat, they used half the distance from the stream to the divide. The code now uses the full distance, which slows this part of drainage fourfold at the same water level. The scores below come from the runs before that correction.

#### Where a bog can start

**Start.** A square begins as 0.5 m of mineral soil (Swinnen et al. assume this too) with no peat. Its texture is that of the rock or loose deposit. Some ground drains too slowly for its rain: what lies beneath can carry away less water than rain leaves over after evaporation (section 5.4 gives the rates). There the soil is given a watertight layer at its base, and water stands on it. A square counts as bog once it has 0.1 m of peat.

**Drainage and erosion.** Bogs drain down their slope as well as to the stream. Peat can also wash off them, at 3 t/km² a year in the runs shown here. That is a round number based on six catchments with intact vegetation, which lose 1.1 to 5.5, with a median of 3.35 (Li et al. 2018; Pawson et al. 2008). Worn or ploughed bogs in the same tables lose 10 to 110.

**Fens and the sea.** The sea's level and tides, given for each thousand years (Scourse et al. 2024), hold up the rivers that reach it. River beds are assumed to be as they are today. A freshwater river meets the sea halfway between mean sea level and high water of spring tides. A floodplain exchanges water with its river in both directions. Where the river stands higher than the ground, sedges and reeds lay down peat under up to two metres of water. Silt also fills the ground, at up to 5 mm a year near the river mouth and less upstream, falling to about a third (1/e) for each 25 km from the mouth. Peat that stands one metre above its river is fed by rain alone, as a bog.

#### The climate used

Each month's change since a past date comes from a climate model. It is applied to today's averages, using the measured change from 1901–1930 to 1981–2010, with straight lines between dates. Wet and dry months are drawn at random on top. The default is the output of the climate model HadCM3 at every thousand years (Beyer et al. 2020). Other reconstructions of past climate exist. The one most often used, TraCE-21ka, has known faults.

Seven of HadCM3's thirteen dates carry a correction borrowed from other dates, so we also run the climate without those seven. With all of them there is a hot, dry climate 7,000 years ago, a cool, wet one 11,000 years ago, and a wet summer in the south-east of England 9,000 years ago. At that last date, rain on Breckland from May to September falls 119 mm short of evaporation, and 255 mm short without the seven dates (`experiments/finer_air.yaml`). These hot, cool and wet periods come from the climate model and its corrections, so they should not be described as real events.

#### Where bogs are today

wold was run over all of Britain at 1 km, from bare ground. By today it grows bog on 29.6 % of squares, with a median depth of 1.56 m, and 0.98 m on hills.

We compared this with the mapped peat of 94,235 squares that took no part in making these rules, though the separate bog rule for present-day runs had been scored on them. We also compared it with a simple rule: pick the same number of squares, taking those where rain most exceeds evaporation ("the wettest squares"). landsim, the earlier landscape model, is included, and the last three rows compare equal areas. The two scores are:

- *Mapped peat found:* the share of mapped peat that the method calls bog (recall).
- *Correct:* the share of the squares called bog that are mapped as peat (precision).

The last column gives one method's lead over the other in percentage points correct, with the range that holds nine times in ten when blocks of 50 km are drawn again at random.

| Method, on the squares kept back | Mapped peat found | Correct | Lead (90 % range) |
|---|---|---|---|
| wold | 70.9 % | 45.5 % | |
| the same number of the wettest squares | 73.3 % | 47.1 % | wold −1.6 (−4.9 to +1.5), a tie |
| wold, reduced to landsim's number of squares | 69.5 % | 46.0 % | |
| landsim | 62.7 % | 41.5 % | wold +4.5 (+1.2 to +8.4) |
| the wettest squares, reduced to landsim's number | 72.1 % | 47.7 % | over landsim +6.2 (+2.9 to +10.0) |

"Take the wettest squares" locates today's bogs as well as 11,700 years of simulated peat does. What the simulation adds is depth, age and spread, and each of these needs its own evidence (`experiments/peat_look.py`).

![Bog through time, by the usual rules](../figures/bogs-through-time.png)

*Figure 8.1. Bog grown from bare ground by the standard rules, all Britain, on Beyer's climate (CC BY 4.0). It is no better than rainfall at saying where bogs are, and it spreads too early: a picture of what the model does, not of what happened. Numbers: `figures/bogs-through-time.csv`.*

#### How early bogs spread

The seven borrowed climate dates hardly affect which squares are bog today: without them 98 squares in 100 are the same, and the median depth moves by 0.1 m. They do affect how far bog had spread before 7,000 years ago, so for that period a range should be given (`experiments/peat_sample.py`). The table covers 7,971 squares, in runs where no peat washes off.

| Share of squares that are bog | HadCM3 | HadCM3 without the seven dates |
|---|---|---|
| 11,000 years ago | 17.4 % | 16.5 % |
| 9,000 | 27.5 % | 23.0 % |
| 7,000 | 28.8 % | 25.0 % |
| 5,000 | 29.2 % | 28.5 % |
| today | 30.5 % | 29.2 % |

![Share of squares that are bog, by three sets of rules](../figures/bog-spread.png)

*Figure 8.2. The share of Britain that is bog depends on the rules more than on the climate. Lines and points are of the same 7,971 squares. Numbers: `figures/bog-spread.csv`.*

#### When bogs began, compared with dated peat

**Dates from anywhere in the peat.** We used the oldest radiocarbon dates of 208 British peats in the development set. A date proves that peat existed by then, so it can show that the model starts a bog too late. It cannot show that the model starts one too early, because most samples are not from the base of the peat. Where wold has peat today, it already has it by the date at 93 % of these places under HadCM3, and at 92 % without the seven dates (dates from Payne et al. 2016, calibrated by Reimer et al. 2020) (`experiments/peat_dates.py`).

**Dates from the base of the peat** show that wold cannot tell when a bog began. We used 27 dated bases in 14 places, all in the development set and all looked at before. wold's start dates are wrong by 5,130 years on average, and at the median place they are 4,400 years too early. Giving every bog in Britain the same age is wrong by only 2,030 years (`experiments/bog_mark.py`, output in `bog_mark_time.txt`).

wold also cannot tell which of the dated places already had peat, compared with ground 10 to 50 km away. It does no better than chance, and no better than picking the rainiest squares (`bog_mark_place.txt`). We tried three changes: soils that clog with age, water that drains to the nearest channel, and squares divided into five parts. All of them fail the same test. They start bogs 1,200 to 2,300 years too late at the median place, because many places never get a bog.

**What can fairly be asked at this scale.** No model at 1 km could give the date of a single bog. In the development set, two cores from the same bog differ by a median of 2,300 years, and two bogs in different places by 2,650 (`experiments/bog_dates_apart.py`). What can be asked is the share of bogs that had begun by each date. By 6,000 years ago wold has 79 % begun, where 43 % of the dated places in the development set had.

#### Later experiments on when bogs begin

These options are all off by default, and were tried only on the development set (`experiments/bog_starts.yaml`). Each result below comes from three runs with different random seeds, unless it says otherwise.

*Starting point.* Soils clog exponentially with age. All 14 dated places get a bog in only two of the three runs, and the median start is 2,703 to 3,458 BP.

*Two changes together.* First, young soil drains quickly and then slows gradually toward the rate of old soil. Second, a bog can spread from the slowest-draining fifth of a square to the next. With both, all 14 places get a bog in all three runs, and the median start moves to 5,000 to 5,325 BP. The share of bogs begun by each millennium comes closer to the observed share, but we do not yet know whether the right bogs begin first.

*A stricter version of spreading.* In that experiment the model topped the spreading bog up to 10 cm of peat whenever it fell below that depth. A stricter version supplies the peat only once, when the bog first arrives. If the bog crosses to the next fifth partway through a century, only the rest of that century is passed on. The results still hold:

- All 14 places get a bog in all three runs.
- The share of bogs begun by each date is closer to the observed share. A rough measure of the mismatch, which adds up the gaps at each millennium and expresses them in years, is 857, 1,071 and 1,286 years in the three runs. With exponential clogging alone it is 2,429, 2,286 and 2,429.
- On 7,971 squares it passes all three marks set for the development part of the peat map: 16.9–17.1 % of squares are bog; its lead over the wettest squares is 7.7 to 7.8 percentage points; and its lead on deep peat in England and Wales is 7.4 to 7.9 points.

*Depth of peat.* An earlier comparison of depth used places from outside the development set by mistake. With both map and probes limited to that set, the model grows bog at 101 of 150 probed places. Its median depths there are 0.80, 0.64 and 0.80 m, against 0.57 m measured.

*Three further adjustments* were then tried on the stricter version, one at a time. The three together have not been run. Each one alone takes bog below 15.2 % of the country, the minimum set beforehand:

| Adjustment | What improved | What it cost |
|---|---|---|
| Faster litter decay on bare soil before a bog forms (`raw_k` = 0.37 a year, Frolking et al. 2010, table 1) | Median depth at the probes falls to 0.57–0.59 m. Fewer bogs start at least 9,000 years ago | Bog falls to 13.7–13.8 % of the country. Start dates get worse across the 14 places |
| Drainage down slopes doubled | Median depth falls to 0.53–0.62 m. Bog on cool slopes of at least 20° falls from 26.6 % to 14.6 %, against 13.7 % mapped (slopes were scored in one run only) | Bog falls to 14.1–14.3 % of the country. Start dates get worse across the 14 places |
| The rule for clay that does not clog limited to clayey till (`clayey_till`) | The national median start moves from 8,650–8,750 to 5,950–6,250 BP | Bog falls to 14.2–14.4 % of the country. Start dates get slightly worse across the 14 places |

#### How deep the peat is

The median depth of hill bogs is 0.98 m. The median of 81 probes in the development set, on hills with mapped peat, is 0.68 m, so the model's peat is too deep. In the Fens, peat is thin and late on today's ground, because the silt that lies there now keeps the sea out of the model.

#### A second set of bog rules, for runs with trees

The bogs described above cover too much ground, and no tree can stand on them. A second set of rules is therefore available as an option (`experiments/bog_set.py`). It differs in four ways:

- A square's dry ground is divided into five equal parts, each with its own slope and its own distance to the nearest channel, taken from the 50 m terrain.
- Soils clog with age, and watertight rock or deposits under a part keep its water in.
- Moss and other litter rot separately.
- In runs with trees, the parts that hold peat are treated as a separate kind of ground.

| 7,971 squares; ranges over blocks of 50 km | Standard rules | Second set | Mapped |
|---|---|---|---|
| Bog, share of all ground today | 28.0 % | 15.4 % (12.4 to 18.9) | 17.6 % |
| Bog, 6,000 years ago | 26.3 % | 8.3 % (6.6 to 10.2) | |
| Mean error for 27 dated bases | 5,130 years | 4,091 years | |
| Start at the median place | 4,400 years too early | 3,100 years too late | |
| Lead over the rainiest squares, percentage points correct | | −0.8 to +11.5 | |

The second set also fails the test of start dates, this time by being too late. It is nearer the mapped amount of bog, but is not shown to beat rainfall at locating bogs.

The choice matters for woodland. Three boxes of 10 km were run for 600 years at 6,000 years ago. Going from the first set of rules to the second, the amount of wood rises from 1 to 26 m²/ha in the Lake District, from 15 to 19 on Rannoch Moor and from 25 to 33 in the Fylde. Nearly all of the increase is on ground that is no longer bog (`experiments/peat_early.yaml`). Early in the Holocene the first set gives too little wood and the second too much, so any result that depends on this should be run with both.

#### Peat on finer cells

In a local area with finer cells, `Grown.cells` maps the peat grown in each fine cell directly. A fine cell is either all bog or not bog, depending on whether its own peat reaches the threshold.

The test was whether the kilometre grid still showed in the result. In two areas with 100 m cells, around Arran and Rannoch, about one in ten bog edges fell on kilometre lines, close to what chance would give. Both sets of bog rules passed that mark. The second set missed another mark, for the largest change in any one square's area of bog: about 0.05, against a limit of 0.04. The run used the rate for marsh clay that has since been corrected (2.5).

This test did not use the map of observed peat. It says nothing about whether bogs are in the right place or start at the right time (`experiments/bog_by_cell.yaml`).
