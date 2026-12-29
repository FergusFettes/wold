## 12. Open, by name

**Past climate has faults that look like history.** wold uses one climate model's months, with a correction borrowed at seven of thirteen dates. It has a hot, dry 7,000 years ago, a cool, wet 11,000 and a wet summer in the south-east of England 9,000 years ago, and none of these may be told as events. On Breckland rain falls 119 mm short of evaporation from May to September at that date, and 255 mm short without the borrowed dates (8.1). No cold spell 8,200 years ago is in it. Any result for dry woods in the east before 6,000 years ago should be run on both.

**Which rules for bogs are right is not known.** The usual ones find where bogs are no better than rain does, begin them 5,130 years off and grow them too deep on hills. A second set can be had by name, never by default, and today's set must be shown beside it: it *fails for time, too late; nearer the mapped amount of bog; not shown to beat rain on where.* At 6,000 years ago the two differ by a factor of three in how much of the land is bog.

Warm summers may be part of what is missing. On the building squares the map has peat on 46 % of those whose warmest month is 14.5 °C or cooler and on 2.7 % of the warmer ones, though these hold a tenth of all the mapped peat and a third of England's. Where 600 mm of rain or more is left after evaporation it is 52 and 9 %, and wold's standard rules grow bog on 83 and 63 %. The 14.5 °C is a published limit of blanket bog. With it, a trial set of rules grows about the mapped amount and is right by 8 points more than the wettest ground (`experiments/thin_floor.yaml`).

*Growing the peat does not help the place.* Rain less evaporation and what the slope drains, kept to ground under the same limit and with no peat grown, is right by 1.4 to 1.6 points more than that trial set. Restoring a single measured hillside drainage speed (`HILL_K = 6.0` m a day everywhere, with native shut tight ground and no 200 m speed cliff) removes the trial set's flood of bog on steep cool slopes (over 20° falls from 62 % to 26 %, or 15 % with `double_slope`, for 14 % mapped) and still meets all three Britain marks in every seed (16.2 to 16.3 % bog, +8.0 to +8.3 over the wettest ground), yet still trails the simple rival as grown by 1.4 to 1.8 points because ~133 squares' worth of early-Holocene peat survive on squares that are warmer than 14.5 °C today (`experiments/hill_drain.yaml`). On today's cool squares alone it leads that rival by 1.0 to 1.5 points, while the 0.2 mm a day leaking floor beats it as grown (+0.6 to +0.9, or +2.1 to +3.1 with `double_slope`) at the cost of falling under the mapped amount (11 to 14 %).

The set that can be had by name, `cool`, is not the trial set. It is the standard rules with the limit, without the trial's slow layer under hill soil, its washing away of peat or its five parts to a square. It beats the wettest ground by 3.5 to 4.0 points, but grows bog on 25 % of the ground where 17 % is mapped, and is 5 to 6 points behind the simple rule under the same limit. It is no default.

The limit was drawn from a world map with Britain in it, and warm flat ground is also farmed ground, so Britain cannot prove it. Bogs of southern Norway are grown by both trial sets (0.81 m a day on hills and 6.0 m a day everywhere) and frozen, to be judged once by a map not yet opened (`experiments/norway_bogs.yaml`, `experiments/hill_drain.yaml`).

**When a bog began cannot be told at 1 km.** Cores from one bog are 2,300 years apart, by dates of the building part. Only the share of bogs begun by a date can be asked, and wold's default has too many begun early while pure exponential clogging starts too late. Opt-in asymptotic clogging and 5-part lateral spread align the 14 building places' cumulative start curve with the dated bases across 3 seeds without degrading the building peat map (`experiments/bog_starts.yaml`), but place-by-place Mark 1 scoring and blind test-base confirmation remain open.

**The rivers of the drowned land failed.** Where the sea now lies wold keeps today's sea floor as ground and draws rivers by its shape. A quarter of their length lies near a mapped old channel, for a fifth by luck and three fifths asked. *No river, lake or crossing in the drowned land should be believed.*

**Wet soils on clay are not there,** and the water table loses to a plain guess at wells (10.5).

**Floodplains go into winter too dry** (`GAP 25`). Ground water does not flow from square to square, and gravel or chalk under a floodplain lets nothing up.

**In map runs through time nothing holds water up to the sea's level or the river's.** Two rules that single places have do not act there. On today's ground they are the default since 26 December 2026 (`shore`), if the run is given the river lines; without them, by the model's own rules, tidal valley floors lie 0.9 m too deep in summer and riverbanks 0.4. No measured water level has judged this. In runs through time they would lift tidal valley floors by 0.2 m in summer, and change banks by 0.1 m or less but for tidal banks in old winters, 0.6 m drier (5.4.1).

**Ground stands still in runs of today.** Rivers do not move, soil does not form and terrain is today's at every date. Only peat, silt and the sea change, and only in runs through time.

**One height and one soil depth stand for each habitat in a square.** What either does to the woods is not known.

**Twelve squares, chosen by hand, carry most of the single-place results.** They cannot speak for Britain.

**No animals and no people**, by design. A Britain without people has no towns' waste water in its rivers, no drains, no banks and no embanked fens, while every measurement here comes from one that has.

### 12.1 Every numbered gap

{{gaps}}
