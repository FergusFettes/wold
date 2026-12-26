## 11. What matters and what does not

### 11.1 Parts of the water, dropped one at a time

**Nothing is free.** Every eighth square each way of all Britain, 3,748 squares, was run for a century 6,000 years ago with one part left out at a time, and crowns held at 0.7 of the ground. Two deals of the same weather differ by *luck*, and a change is told against that. *Dry years* are the ten driest of a hundred. The drought index runs from 0 to 1, and ground counts as moved when its index shifts by 0.05 or its water by 0.25 m (`experiments/water_drops.yaml`). In the table *cost* is time taken, of the whole; *drought* the change of the drought index, and *dry years* its change in them; *depth* that of the depth to water; *moved* the share of ground moved; *luck* the change over that of luck, at the worst measure.

| Left out | Cost | Drought | Dry years | Wetness | Depth, m | Moved | Luck |
|---|---:|---:|---:|---:|---:|---:|---:|
| the water table | 0.37 | −0.022 | −0.060 | −0.079 | +1.00 | 39.7 % | 75 |
| grown peat; today's map instead | 0.75 | −0.010 | −0.043 | −0.142 | +0.69 | 25.8 % | 68 |
| year-to-year weather; the average year always | 1.01 | +0.038 | +0.181 | +0.010 | −0.03 | 47.4 % | 25 |
| water held in floodplain soil | 0.93 | 0.000 | +0.001 | −0.020 | +0.08 | 7.7 % | 19 |
| three of the four steps a month | 0.38 | +0.003 | −0.002 | −0.026 | +0.02 | 0.3 % | 12 |
| the sea behind the rivers | 0.99 | 0.000 | 0.000 | −0.001 | 0.00 | 0.3 % | 7 |
| rivers as a limit on what is lent | 0.98 | +0.001 | +0.004 | 0.000 | −0.02 | 1.4 % | 6 |
| the climate of the time; today's instead | 1.06 | −0.002 | −0.001 | 0.000 | +0.02 | 2.2 % | 4 |
| two of the four steps a month | 0.68 | +0.002 | 0.000 | −0.004 | +0.01 | 0.0 % | 2 |
| *more steps: ten a month* | 1.87 | −0.001 | 0.000 | +0.004 | −0.01 | 0.0 % | 2 |

![What moves when a part is left out, and the time saved](../figures/parts-dropped.png)

*Figure 11.1. Ground whose drought index shifts by 0.05 or whose water shifts by 0.25 m when one part is left out, and the time that saves. Numbers: `figures/parts-dropped.csv`.*

- **The water table and peat earn their cost.** Without the table four squares' ground in ten changes.
- **An average year hides drought.** It costs as much and makes the ten driest years nearly as mild as the rest.
- **Rivers, sea and floodplain soil matter on little ground, but there they are what matters.**
- **A century's climate hardly moves the water of a wood** 6,000 years ago. It moves where peat grows more (8.1), and warmth, which trees feel by themselves.
- *Limits.* One deal of weather for each part, one stretch of years, crowns held still at 0.7. One part is left out at a time, so what two do together is not seen. The order holds for 6,000 years ago, with peat grown and `shore` off, and may not hold today: on today's coasts and riverbanks the sea's floor and the river's level move summer water by 0.4 to 0.9 m (5.4.1).

**For quick looks** every fourth square each way can stand for the country: land and habitats keep their shares within 2 %, rain within 1 mm, at a sixteenth of the cost.

### 11.2 With trees

These runs grew forests with earlier versions of weald's tree rules, marked in the table, and of wold's water, so they tell which choices matter and not how much wood stands. The version of wold's water was not kept for each table: `experiments/storage.py`, `switches.py` and `bank_steps.py` hold how each was run.

In the 800-year comparisons, dry years changed species composition more than total basal area. In the sites tested, removing the water table or canopy feedback moved basal area most at low-lying Newark. Flood duration had a large effect on simulated banks at all three rivers, conditional on weald's assumed damage rule. The methods supplement gives the individual site results and spread across seeds.

<!-- supplement-only -->
**Do dry years change the forest?** Individual trees, 800 years, five seeds, real year-to-year weather against the average year. Change in basal area, with seed plentiful and scarce, and half the width of the 95 % range over seeds:

| Place | Plentiful | Scarce | Soil storage; weald |
|---|---:|---:|---|
| Knepp (clay) | +2 ± 4 % | -8 ± 9 % | measured; candidate-2 |
| Bradfield (dry east) | +2 ± 3 % | -8 ± 8 % | measured; candidate-2 |
| Martin Down (chalk) | -5 ± 1 % | -2 ± 12 % | measured; candidate-2 |
| Thursley | 0 ± 2 % | -4 ± 7 % | measured; candidate-2 |
| Newark | -11 ± 2 % | -6 ± 1 % | assumed; candidate-1 |
| Carrifran | -5 ± 2 % | -6 ± 9 % | assumed; candidate-1 |
| Glen Affric | -2 ± 6 % | -4 ± 6 % | assumed; candidate-1 |
| Ennerdale | 0 ± 3 % | +3 ± 3 % | assumed; candidate-1 |

The first four use two soil layers and a water table (`experiments/storage.py`). The others average over the other switches (`experiments/switches.py`).

**Dry years change which trees grow more than how much wood stands.** On dry ground drought stops the growth of oak and ash in a sixth to a quarter of years. The trees left standing make most of the wood up. On clay lime gains, and oak or elm loses, by 10 to 15 points of share. How much depends on the warmth each species needs, which weald is revising. Two limits:

- *Trees.* These figures depend on weald's rules for growth and thinning more than on wold's water.
- *Low ground.* Flood harm holds down the forest at Newark, and its size has no source.

**Water choices move basal area only on low ground** (`experiments/switches.py`):

| Choice | Newark | Six other places |
|---|---|---|
| Water table on or off | +27 % / +22 % | 6 % or less |
| Crown cover fed back | +17 % / +10 % | 6 % or less |
| Two layers or one | +3 % / +2 % | 2 % or less |
| Monthly or finer steps | 1 % or less | 2 % or less |

**Floods decide what grows by the river** (`experiments/bank_steps.py`; yearly weather, seed plentiful and scarce, m² a hectare). Harm to trees by the day is weald's rule, and has no source. Harm here grows from the first day; were it to begin at 20 days, 2 and 12 days would do none, as in the last row.

| Riverbank | Newark | Glen Affric | Carrifran |
|---|---:|---:|---:|
| 40 flood days, scour 0.003 a year | 3.6 / 4.8 | 1.5 / 2.9 | 2.3 / 3.5 |
| 12 flood days | 12.3 / 14.0 | 7.8 / 10.3 | 9.2 / 10.0 |
| 2 flood days | 29.7 / 31.6 | 22.4 / 26.1 | 26.6 / 28.8 |
| no flood harm | 37.0 / 38.1 | 36.4 / 44.2 | 37.3 / 42.7 |

Ten times less scour adds 1 to 2 m² a hectare while the bank floods 40 days a year.

<!-- end-supplement-only -->

### 11.3 The assumed numbers that matter most

Half of wold is assumed. These are the assumptions known to move a result, and by how much.

| Assumed | Value | What it moves |
|---|---|---|
| Water a soil holds | 150 mm a metre | How often drought stops growth, as much as the whole choice of soil model (`GAP 5`) |
| How deep soil is | 1.5 m, less with slope | Storage everywhere, roots, and where they meet water. Not tested (`GAP 8`) |
| What a stream lends, and how far | 25 to 60 m from the bank | Years too dry for alder, from none to 59 % at Wicken (`GAP 2`) |
| Harm to trees by a day of flood | weald's | The riverbank's wood, from 3 to 38 m² a hectare |
| Water a fen is fed | 10 mm a month, one site | Its winter level, by half a metre |
| Flood depth, which bounds the floodplain | $1.0\,A^{0.3}$ m | How much of the land is floodplain (`GAP 3`) |
| Nitrogen of a bog | 10 kg N/ha a year | Which trees can live on it (`GAP 24`) |
| Climate at seven dates of thirteen | borrowed correction | Bog 9,000 years ago, 23 or 27.5 % of squares |
