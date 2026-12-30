## 8. Through time

### 8.1 Peat that grows (runs through time)

**The ground can change during a run.** Area, soil depth, height, texture, distance to a channel and what is bog are the engine's state (`Engine.ground`). `reshape` changes them between steps. Each habitat keeps its water; what the new ground cannot hold runs off and is booked.

**Growth.** Bog plants make $60.06\,T^{1.134}$ g/m² a year, $T$ the mean temperature in °C, adapted from Swinnen et al. (2019, eq. 7), a fit at Moor House. Their term for how wet the ground is has been left out. Litter rots slower the more of it has rotted, $dm/dt = -k\,m^2/m_0$, $m$ being what is left of $m_0$. For bog plants $k$ is 0.22 a year, our mean of Frolking et al. (2010, table 1): 0.55 of moss at 0.09 and 0.45 of other plants at 0.37. For the sedges of fens it is 0.57 (the same table). Part of it is roots, laid down through the depth they reach: 0.80 of the growth of sedges, and 0.28 of a bog's. What passes from the loose upper peat (acrotelm) to the old peat below (catotelm) depends on how long it lay above the water, with fresh litter at 50 kg/m³. Under the water litter rots on at 0.3 of the best rate, falling by e every 0.3 m. Old peat rots at $10^{-4}$ a year in water (Clymo 1984) and at 2.15 % a year where it is dry (Swinnen et al. 2019). *These two do not belong together.* Swinnen and others fitted the 2.15 % along with 0.24 % a year in water, 24 times faster than Clymo's. The pair is ours, and it lets bogs grow deeper than either paper's own would. All rates are for 10 °C, move with temperature as in Swinnen et al., and stop where the year's mean is under −4 °C. Peat weighs 128 kg/m³, with a scatter of 63 among the 35 samples it is the mean of (Swinnen et al. 2019).

The historical runs here used half the stream-to-divide length for mound drainage on tight ground and peat. The correction in #77 slows this part of drainage fourfold at fixed head. The historical scores stand as run.

**Start.** A square begins as 0.5 m of mineral soil (assumed by Swinnen et al. too), its texture that of the rock or drift, and with no peat. Where the ground (its measured flows, section 5.4) can carry away less than rain leaves over from evaporation, the soil has a floor at its foot and water stands on it. A square is bog from 0.1 m of peat. Bogs drain down their slope as well as to the stream. Peat can also wash off them, 3 t/km² a year in the runs shown here. That is a round number for six catchments under whole vegetation, 1.1 to 5.5, whose middle is 3.35 (Li et al. 2018; Pawson et al. 2008). Worn or ploughed bogs in the same tables lose 10 to 110.

**Fens and the sea.** The sea's level and tides each thousand years (Scourse et al. 2024) hold up the rivers that reach it, over beds as they are today. A fresh river meets the sea halfway between its mean level and high water of spring tides. A floodplain trades water with its river both ways. Where the river stands over the ground, sedges and reeds lay peat under up to 2 m of water, and silt fills the ground at up to 5 mm a year, less by e for every 25 km from the mouth. Peat 1 m over its river lives on rain, as a bog.

**The slow clock.** The ground moves once a century, after 20 years of water worked in 20 steps a month. The litter of those years is averaged, not their water: it falls off so fast with depth that wet years bring most of it. Against moving the ground every ten years, 99.4 % of squares are alike in being bog or not, and nine depths in ten are within 1.9 % (`experiments/peat_nation.yaml`).

**Climate.** Each month's change since then comes from a climate model, laid on today's averages by way of the measured step from 1901–1930 to 1981–2010, with straight lines between dates. Wet and dry months are drawn on top. The default is HadCM3's snapshots every thousand years (Beyer et al. 2020). Other past climates exist, and the usual one has artefacts. Seven of its dates carry a correction borrowed from other dates, so the same snapshots are also run without those. With all of them there is a hot, dry 7,000 BP, a cool, wet 11,000 and, in the south-east of England, a wet summer at 9,000: on Breckland the rain of May to September then falls 119 mm short of evaporation, and 255 mm without the seven dates (`experiments/finer_air.yaml`). These spells must not be told as history.

**Where bogs are today.** Run over all Britain at 1 km, from bare ground, wold grows bog on 29.6 % of squares, 1.56 m deep at the middle one and 0.98 m on hills. It is held against the mapped peat of 94,235 squares that took no part in making it, though the bog rule for present-day runs had been scored on them, and against a plain rule: as many of the squares where rain most exceeds evaporation. *Finds* is recall, the share of mapped peat that is found; *right* is precision, the share of what is named that is mapped. landsim, the other model here, is set beside both at equal ground.

| Bogs on the squares held back | Finds, of mapped peat | Right | Margin, and nine draws in ten of 50 km blocks |
|---|---|---|---|
| wold | 70.9 % | 45.5 % | |
| as many of the wettest squares | 73.3 % | 47.1 % | wold −1.6 points, −4.9 to +1.5: a tie |
| wold, cut to landsim's number | 69.5 % | 46.0 % | |
| landsim | 62.7 % | 41.5 % | wold +4.5 points, +1.2 to +8.4: more |
| the wettest, cut to landsim's number | 72.1 % | 47.7 % | over landsim +6.2 points, +2.9 to +10.0: more |

"Take the wettest squares" places today's bogs as well as 11,700 years of peat on wold's water. What the history adds is depth, age and spread, and each needs its own evidence (`experiments/peat_look.py`).

**How early they spread.** Which squares are bog today hardly depends on those seven dates: without them 98 squares in 100 are the same. The middle depth moves by 0.1 m. The spread before 7,000 years ago does depend on them, and is to be given as a range (`experiments/peat_sample.py`, 7,971 squares; the runs of this table wash no peat off).

| Bog, share of squares | HadCM3 | HadCM3 without the seven dates |
|---|---|---|
| 11,000 years ago | 17.4 % | 16.5 % |
| 9,000 | 27.5 % | 23.0 % |
| 7,000 | 28.8 % | 25.0 % |
| 5,000 | 29.2 % | 28.5 % |
| today | 30.5 % | 29.2 % |

![Bog through time, by the usual rules](../figures/bogs-through-time.png)

*Figure 8.1. Bog grown from bare ground by the usual rules, all Britain, on Beyer's climate (CC BY 4.0). It is no better than rain at saying where bogs are, and spreads too early: a picture of what the model does, not of what happened. Numbers: `figures/bogs-through-time.csv`.*

![Share of squares that are bog, by three sets of rules](../figures/bog-spread.png)

*Figure 8.2. How much of Britain is bog hangs on the rules more than on the climate. Lines and points are of the same 7,971 squares. Numbers: `figures/bog-spread.csv`.*

The oldest radiocarbon dates of 208 British peats, also of the building part, can show a climate to be late, since a date means peat by then. They cannot show it to be early, as most are not from the base of the peat. Where wold has peat today, it has it by the date at 93 % of them under HadCM3 and 92 % without the seven dates (`experiments/peat_dates.py`; dates from Payne et al. 2016, calibrated by Reimer et al. 2020).

Dates from the base of the peat show that wold cannot tell when a bog began. Against 27 dated bases in 14 places, all of the building part and looked at before, its starts are 5,130 years out on average, and 4,400 years too early in the middle place. One age given to every bog in Britain is 2,030 years out (`experiments/bog_mark.py`, output in `bog_mark_time.txt`). Nor does it tell which dated peats had begun, against ground 10 to 50 km from them: it does so no better than chance, and no better than the rainiest squares do (`bog_mark_place.txt`). Soils that clog with age, water that drains to the nearest hollow and squares worked in five parts were tried, and all fail the same test. They start bogs 1,200 to 2,300 years too late in the middle place, because many places never get one.

A further building run lets young soil drain quickly at first, then approach the rate of old soil. A bog can spread from the slowest draining fifth of a square to the next. Together these changes gave all 14 places a start in each of three runs. Exponential clogging alone did so in two. The middle start moved from 2,703–3,458 years before present with exponential clogging alone to 5,000–5,325 years. The shares begun by each millennium came closer to those observed, but we do not yet know whether the right bogs began first. Both options remain off (`experiments/bog_starts.yaml`).

In that run the spreading bog restores 10 cm of peat whenever it falls below that depth and the front is active. Giving peat only once as the front arrives, and passing only the time remaining in a century to the next fifth after a crossing, still gives all 14 places a start in each of three runs (`W1` 857, 1,071 and 1,286 years from whole counts of places, against 2,429, 2,286 and 2,429 for exponential clogging alone) and clears all three building peat-map marks across 7,971 squares (16.9–17.1 % cover, +7.7 to +7.8 points over the wettest ground, +7.4 to +7.9 on deep peat in England and Wales). The first depth comparison used the second part of the peat map as well as the first to select building probes. With both map and probes confined to the building part, the model grows bog at 101 of 150 probes, with middle depths of 0.80, 0.64 and 0.80 m against 0.57 m observed there. Increasing litter decay on raw soil before a bog forms (`raw_k` = 0.37 a year, Frolking et al. 2010, table 1) brings probe depth to 0.57–0.59 m and reduces the share of starts at least 9,000 years old. Doubling slope drainage brings median depth to 0.53–0.62 m. In seed 0 it also cuts bog cover on cool slopes of at least 20° from 26.6 % to 14.6 %, against 13.7 % mapped. Only seed 0 was scored by slope. Restricting the unclogged clay rule to `clayey_till` brings the national median start from 8,650–8,750 to 5,950–6,250 BP. All three changes drop national bog cover to 13.7–14.4 %, under the 15.2 % floor. Both faster litter decay and doubled drainage worsen timing across the 14 places (`experiments/bog_starts.yaml`).

No model at 1 km could be told the date of a single bog. By dates of the building part, cores from one bog are 2,300 years apart in the middle, two bogs in different places 2,650 (`experiments/bog_dates_apart.py`). What can fairly be asked is the share of bogs begun by each date. There wold has 79 % begun by 6,000 years ago, where 43 % of the dated places of the building part had.

**Depth.** Hill bogs are 0.98 m deep in the middle, and the middle of 81 probes of the building part on hills with mapped peat is 0.68 m: too deep. In the Fens peat is thin and late on today's ground, since the silt that lies there now keeps the sea out.

**A second set, for runs with trees.** The bogs above cover too much ground, and no tree stands on them, so a second set can be had by name (`experiments/bog_set.py`). A square's dry ground is worked in five equal parts, each with its own way to the nearest hollow and its own slope, as cut from the 50 m ground. Soils clog with age, and tight rock or drift under a part keeps its water in. Moss and other litter rot apart. With trees, the parts that hold peat are a class of ground of their own.

| 7,971 squares; ranges over blocks of 50 km | Bogs above | Second set | Mapped |
|---|---|---|---|
| Bog, share of all ground today | 28.0 % | 15.4 % (12.4 to 18.9) | 17.6 % |
| Bog, 6,000 years ago | 26.3 % | 8.3 % (6.6 to 10.2) | |
| Mean miss of 27 dated bases | 5,130 years | 4,091 years | |
| Middle place begins | 4,400 years too early | 3,100 years too late | |
| Right, over the rainiest squares | | −0.8 to +11.5 points | |

The second set fails for time, too late; it is nearer the mapped amount of bog, and is not shown to beat rain on where bogs are. The choice matters to woods. In three boxes of 10 km the stand after 600 years goes from 1 to 26 m²/ha in the Lake District 6,000 years ago, from 15 to 19 on Rannoch Moor and from 25 to 33 in the Fylde, nearly all of it on ground set free of bog (`experiments/peat_early.yaml`). Early in the Holocene the first set gives too little wood and the second too much, so a result that hangs on it needs both.


**Peat grown on finer cells.** A fine window can use `Grown.cells` to map its cell-grown peat directly. Each fine cell is bog as a whole where its own peat meets the threshold. In two 100 m windows around Arran and Rannoch, cell-grown peat put about one in ten bog boundaries on kilometre lines, near the share expected from the grid alone. Both rules met the boundary mark. The working rule missed its mark for the largest change in any square's area, at about 0.05 against 0.04. This test kept the observed peat map closed. It ran with a rate for marsh clay that has since been mended (2.5). It measured the imprint of the grid, with accuracy of bog location and initiation still open. See `experiments/bog_by_cell.yaml`.
