## 11. What matters and what does not

### 11.1 Leaving out one part of the water at a time

**Every part we left out changed something.** The test used 3,748 squares, every eighth square in each direction across Britain. They were run for a century 6,000 years ago with one part left out at a time, and with tree crowns held at 0.7 of the ground.

How to read the table (`experiments/water_drops.yaml`):

- *Cost* is the time the run took, as a share of the full run.
- *Drought* is the change in the drought index, which runs from 0 to 1. *Dry years* is its change in the ten driest years of a hundred.
- *Wetness* and *depth* are the changes in wetness and in the depth to water.
- *Moved* is the share of ground where the drought index shifts by 0.05 or the water by 0.25 m.
- *Times chance* compares the change with chance. Two runs of the full model with different random draws of the same weather also differ a little; this column says how many times larger the change is than that difference, for whichever measure changed most.

| Left out | Cost | Drought | Dry years | Wetness | Depth, m | Moved | Times chance |
|---|---:|---:|---:|---:|---:|---:|---:|
| the water table | 0.37 | −0.022 | −0.060 | −0.079 | +1.00 | 39.7 % | 75 |
| grown peat; today's map used instead | 0.75 | −0.010 | −0.043 | −0.142 | +0.69 | 25.8 % | 68 |
| year-to-year weather; the average year used every year | 1.01 | +0.038 | +0.181 | +0.010 | −0.03 | 47.4 % | 25 |
| water held in floodplain soil | 0.93 | 0.000 | +0.001 | −0.020 | +0.08 | 7.7 % | 19 |
| three of the four steps a month | 0.38 | +0.003 | −0.002 | −0.026 | +0.02 | 0.3 % | 12 |
| the sea holding up the rivers | 0.99 | 0.000 | 0.000 | −0.001 | 0.00 | 0.3 % | 7 |
| the limit on how much water rivers can supply | 0.98 | +0.001 | +0.004 | 0.000 | −0.02 | 1.4 % | 6 |
| the climate of the time; today's used instead | 1.06 | −0.002 | −0.001 | 0.000 | +0.02 | 2.2 % | 4 |
| two of the four steps a month | 0.68 | +0.002 | 0.000 | −0.004 | +0.01 | 0.0 % | 2 |
| *more steps: ten a month* | 1.87 | −0.001 | 0.000 | +0.004 | −0.01 | 0.0 % | 2 |

![What moves when a part is left out, and the time saved](../figures/parts-dropped.png)

*Figure 11.1. The share of ground whose drought index shifts by 0.05 or whose water shifts by 0.25 m when one part is left out, and the time that saves. Numbers: `figures/parts-dropped.csv`.*

- **The water table and peat are worth their cost.** Without the water table, four tenths of the ground changes.
- **Using an average year hides drought.** It takes just as long to run, and makes the ten driest years nearly as mild as the rest.
- **Rivers, sea and floodplain soil affect only a small area, but in that area they are what matters most.**
- **The climate of the time hardly changes the water of a wood** 6,000 years ago. It has more effect where peat grows (8.1), and through temperature, which affects trees directly.
- *Limits.* Each part was tested with one random draw of weather over one stretch of years, with crowns held at 0.7. Only one part is left out at a time, so combined effects are not seen. The order holds for 6,000 years ago, with peat grown and `shore` off, and may not hold today. On today's coasts and riverbanks, keeping the water table at or above sea level and letting banks follow the river's level change summer water by 0.4 to 0.9 m (5.4.1).

**For quick trials,** every fourth square in each direction can stand for the whole country. The shares of land and habitats stay within 2 % and rain within 1 mm, at a sixteenth of the cost.

### 11.2 With trees

These runs grew forests with earlier versions of weald's tree rules, marked in the table, and of wold's water. They show which choices matter, not how much wood stands. The version of wold's water was not recorded for each table; `experiments/storage.py`, `switches.py` and `bank_steps.py` show how each was run.

In the 800-year comparisons, dry years changed the mix of species more than the total basal area (the combined cross-section of the tree trunks, a measure of how much wood stands). In the sites tested, removing the water table or the effect of crowns on water changed basal area most at low-lying Newark. The length of floods had a large effect on simulated banks at all three rivers, but this depends on weald's assumed rule for flood damage. The methods supplement gives the results for each site and the spread between random seeds.

<!-- supplement-only -->
**Do dry years change the forest?** These runs follow individual trees for 800 years, with five random seeds, and compare real year-to-year weather with the average year. The table gives the change in basal area, with seed plentiful and scarce, and half the width of the 95 % range over the random seeds:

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

The first four use two soil layers and a water table (`experiments/storage.py`). The others are averaged over the other options (`experiments/switches.py`).

**Dry years change which trees grow more than how much wood stands.** On dry ground drought stops the growth of oak and ash in a sixth to a quarter of years. The trees left standing make up most of the lost wood. On clay lime gains, and oak or elm loses, by 10 to 15 percentage points of share. How much depends on the warmth each species needs, which weald is revising. There are two limits:

- *Trees.* These figures depend on weald's rules for growth and thinning more than on wold's water.
- *Low ground.* Flood damage holds down the forest at Newark, and its size has no source.

**Choices about water change basal area only on low ground** (`experiments/switches.py`):

| Choice | Newark | Six other places |
|---|---|---|
| Water table on or off | +27 % / +22 % | 6 % or less |
| Crown cover fed back | +17 % / +10 % | 6 % or less |
| Two layers or one | +3 % / +2 % | 2 % or less |
| Monthly or finer steps | 1 % or less | 2 % or less |

**Floods decide what grows by the river.** The table gives basal area in m² a hectare, with yearly weather, for seed plentiful and scarce (`experiments/bank_steps.py`). The damage done to trees by each day of flood is weald's rule, and has no source. Here damage begins on the first day. If it began only at 20 days, floods of 2 and 12 days would do none, as in the last row.

| Riverbank | Newark | Glen Affric | Carrifran |
|---|---:|---:|---:|
| 40 flood days, scour 0.003 a year | 3.6 / 4.8 | 1.5 / 2.9 | 2.3 / 3.5 |
| 12 flood days | 12.3 / 14.0 | 7.8 / 10.3 | 9.2 / 10.0 |
| 2 flood days | 29.7 / 31.6 | 22.4 / 26.1 | 26.6 / 28.8 |
| no flood damage | 37.0 / 38.1 | 36.4 / 44.2 | 37.3 / 42.7 |

Reducing scour tenfold adds 1 to 2 m² a hectare while the bank floods 40 days a year.

<!-- end-supplement-only -->

### 11.3 The assumed numbers that matter most

Half of wold is assumed. These are the assumptions known to change a result, and by how much.

| Assumed | Value | What it changes |
|---|---|---|
| How much water a soil holds | 150 mm a metre | How often drought stops growth, by as much as the whole choice of soil model (`GAP 5`) |
| How deep soil is | 1.5 m, less with slope | Storage everywhere, roots, and where they meet water. Not tested (`GAP 8`) |
| How much water a stream supplies, and how far | 25 to 60 m from the bank | Years too dry for alder, from none to 59 % at Wicken (`GAP 2`) |
| Damage to trees by a day of flood | weald's | The amount of wood on the riverbank, from 3 to 38 m² a hectare |
| Water supplied to a fen | 10 mm a month, one site | Its winter level, by half a metre |
| Flood depth, which sets the edge of the floodplain | $1.0\,A^{0.3}$ m | How much of the land is floodplain (`GAP 3`) |
| Nitrogen supply of a bog | 10 kg N/ha a year | Which trees can live on it (`GAP 24`) |
| Climate at seven dates of thirteen | borrowed correction | Bog 9,000 years ago, 23 or 27.5 % of squares |
