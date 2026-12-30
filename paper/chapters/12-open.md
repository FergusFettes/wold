## 12. Known problems, one by one

**The past climate has faults that look like history.** wold uses one climate model's monthly output, with a correction borrowed at seven of thirteen dates. It has a hot, dry climate 7,000 years ago, a cool, wet one 11,000 years ago, and a wet summer in the south-east of England 9,000 years ago. None of these should be described as real events. At that last date, rain on Breckland from May to September falls 119 mm short of evaporation, and 255 mm short without the borrowed dates (8.1). The cold spell known from 8,200 years ago is missing. Any result for dry woods in the east before 6,000 years ago should be run on both versions of the climate.

**We do not know which rules for bogs are right.** The standard rules find where bogs are no better than rainfall does, get their start dates wrong by 5,130 years on average, and grow them too deep on hills. A second set of rules is available, but only as an option, and results with today's standard rules must be shown beside it. It starts bogs too late, comes nearer to the mapped amount of bog, and is not shown to beat rainfall on where bogs are. For 6,000 years ago the two sets differ by a factor of three in how much of the land is bog.

#### Can a limit on summer warmth improve the bog map?

*Why we tried it.* Warm summers may be part of what is missing. On the development squares, the map has peat on 46 % of those whose warmest month is 14.5 °C or cooler, and on 2.7 % of the warmer ones. Those warmer squares still hold a tenth of all the mapped peat and a third of England's. Where 600 mm of rain or more is left after evaporation, the map has peat on 52 % of the cooler squares and 9 % of the warmer ones, while wold's standard rules grow bog on 83 % and 63 %. The 14.5 °C is a published limit for blanket bog.

*A trial set of rules with the limit.* It grows about the mapped amount of bog, and its precision (the share of the squares it calls bog that are mapped as peat) is 8 percentage points higher than for the wettest squares (`experiments/thin_floor.yaml`).

*Growing the peat does not help to locate bogs.* A simple rule does better without growing any peat. It takes rain less evaporation, and how well the slope drains, on ground below the same temperature limit. Its precision is 1.4 to 1.6 points higher than the trial set's.

*A second trial, with one drainage speed for all hillsides.* This used a single measured speed of 6.0 m a day everywhere (`HILL_K`), kept watertight ground watertight, and removed a sudden change of speed at 200 m altitude (`experiments/hill_drain.yaml`).

- It removes most of the excess bog on steep, cool slopes. On slopes over 20° bog falls from 62 % to 26 %, or to 15 % if drainage down slopes is also doubled (`double_slope`), against 14 % mapped.
- It still meets all three marks for Britain in every run: 16.2 to 16.3 % bog, and 8.0 to 8.3 points ahead of the wettest squares.
- It is still 1.4 to 1.8 points behind the simple rule, and keeps about 133 squares' worth of peat on squares that are warmer than 14.5 °C today.
- Counting only squares that are cool today, a later comparison puts it 1.0 to 1.5 points ahead of the simple rule. That is too uncertain to call (−5.2 to +7.8).
- If the watertight layer is allowed to leak 0.2 mm a day, the estimates on all squares favour the model, by 0.6 to 0.9 points, or 2.1 to 3.1 with `double_slope`. But the amount of bog then falls below the mapped amount, to 11 to 14 %.

*The option `cool` is not one of these trial sets.* It is the standard rules plus the temperature limit. It lacks the trial's slow-draining layer under hill soil, its erosion of peat and its five parts to a square. It beats the wettest squares by 3.5 to 4.0 points. But it grows bog on 25 % of the ground where 17 % is mapped, and is 5 to 6 points behind the simple rule with the same limit. It is not a default.

#### A test in Norway

Britain cannot prove the temperature limit. The limit was taken from a world map that includes Britain, and in Britain warm, flat ground is also farmed ground. So we fixed our predictions for southern Norway before opening NIBIO's AR50 map of mires there (`experiments/norway_bogs.yaml`).

- *Wet ground.* On the 1,493 squares with at least 1,000 mm of rain a year, the trial with slow hillside drainage picked ground that is 8.0 to 8.1 % mapped mire. That beats an equal area of the wettest ground by 5.2 percentage points in all three runs (5th to 95th percentiles over 50 km blocks, +2.6 to +9.1 across the runs). Without the summer limit the share fell to 6.4 to 6.6 %.
- *Too much bog.* The trial grew bog on 14.5 % of this wet ground, where AR50 maps 6.8 % as mire.
- *Drier ground.* On the 427 drier squares it grew none by the scoring rule, where 5.3 % is mapped.

The map counts all kinds of mire, not only bog. This map has now been used and cannot serve as a fresh test of location again. The other trial, with 6.0 m a day everywhere, was not part of the one scoring that was agreed.

#### Other known problems

**The start of a bog cannot be dated at 1 km.** Two cores from the same bog differ by 2,300 years, by dates in the development set. Only the share of bogs that had begun by a given date can be asked, and wold has too many beginning early.

**The rivers of the drowned land failed their test.** Where there is now sea, wold uses today's seabed as the ground and draws rivers from its shape. A quarter of their length lies near a mapped old channel, where chance gives a fifth and three fifths was required. *No river, lake or crossing in the drowned land should be believed.*

**Wet soils on clay are missing,** and for wells the water table does worse than a plain guess (10.5).

**Floodplains go into winter too dry** (`GAP 25`). Groundwater does not flow from square to square, and no water rises from gravel or chalk under a floodplain.

**In map runs through time, nothing keeps water at the level of the sea or of the river.** Single places have two rules for this that map runs through time do not use. For maps of today's ground they have been the default since 26 December 2026 (`shore`), if the run is given the river lines. Without them, by the model's own rules, tidal valley floors are 0.9 m too deep in summer and riverbanks 0.4. No measured water level has tested this. In runs through time they would raise the water in tidal valley floors by 0.2 m in summer. They would change banks by 0.1 m or less, except tidal banks in winters of the distant past, which would be 0.6 m drier (5.4.1).

**The ground does not change in runs of today.** Rivers do not move, soil does not form and terrain is today's at every date. Only peat, silt and the sea change, and only in runs through time.

**Each habitat in a square has only one height and one soil depth.** The effect of this on the woods is not known.

**Most of the single-place results come from twelve squares, chosen by hand.** They cannot speak for Britain.

**There are no animals and no people**, by design. A Britain without people has no waste water from towns in its rivers, no drains, no flood banks and no embanked fens, while every measurement here comes from a Britain that has them.

### 12.1 The full list of gaps

{{gaps}}
