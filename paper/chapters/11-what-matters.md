## 11. What matters and what does not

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

**Floods decide what grows by the river** (`experiments/bank_steps.py`; yearly weather, seed plentiful and scarce, m² a hectare). Harm to trees by the day is weald's rule, and has no source.

| Riverbank | Newark | Glen Affric | Carrifran |
|---|---:|---:|---:|
| 40 flood days, scour 0.003 a year | 3.6 / 4.8 | 1.5 / 2.9 | 2.3 / 3.5 |
| 12 flood days | 12.3 / 14.0 | 7.8 / 10.3 | 9.2 / 10.0 |
| 2 flood days | 29.7 / 31.6 | 22.4 / 26.1 | 26.6 / 28.8 |
| no flood harm | 37.0 / 38.1 | 36.4 / 44.2 | 37.3 / 42.7 |

Ten times less scour adds 1 to 2 m² a hectare while the bank floods 40 days a year.
