<!-- supplement-only -->

### 10.4 Why the checks of ground, rivers and crossings fail

Scores are for the test sets, on the version scored in this report, where a check has such a set. Causes marked *likely* have not been tested.

**Slope on low ground (1.2).** The 50 m map makes low ground 1.17 times too steep. On chalk valleys, other river valleys, hills and all other ground it is right within 2 %. The cause is small errors in the survey, which appear as slope where the land has almost none. On 25 development squares of low ground the map differs from lidar by 0.48 m once each square's mean is taken off, and the land there slopes by only 0.49 degrees. The cause is not that the map gives heights to 0.1 m, which adds just 0.4 %. We tried fourteen corrections. None fixed low ground while leaving the other kinds within 1 % of what they were (`experiments/flat_slope.yaml`). *What it affects:* slope wetness and the five parts of a square, on flat land. A square of low ground is also smoother on the map than underfoot: at 50 m only 0.65 of the slope seen at 10 m is left.

**Level of the river (1.6).** The check scored each river pixel's own ground, and the water came out with a median error of 0.78 m. The stores use river beds smoothed along the river, which gave 0.66 m in the same run; the check was changed to match after that run. Either way it fails, and the level is too high, by 0.39 m with smoothed beds. Most of the error comes from the pixel size: lidar averaged to the same 50 m is 0.54 m out by the same rule. With smoothed beds chalk rivers are best, at 0.42 m, and hill rivers worst, at 2.12 m. Hill rivers did better here without smoothing, at 1.32 m, though on the development set smoothing had helped them. This is not a reason to change the rule until it can be judged on squares not yet read. *What it affects:* how far roots and floods are from the water. Within 250 m of a river, the median error in the height of the land above it is 0.69 m.

**Width (3.3).** 64 % of surveyed sites are within a factor of 1.5, against the 70 % required. The rule is not biased, with a median of 1.05 times the survey; single rivers scatter around it. The flow on the day of the survey is not known, and the check uses the month's mean. Using drained area alone gives 51 %.

**Summer depth (3.4).** 46 % are within a factor of 1.5, against the 50 % required. The survey measures one cross-section. The model estimates a typical depth for a run or a riffle. At 27 development sites surveyed twice, the two depths agreed within a factor of 1.5 at 63 % of sites. This sets no upper limit on the score. Two depths can differ by a factor of 2.25 and both be within a factor of 1.5 of the same prediction. Using drained area alone gives 40 %.

**Flood days (3.7).** A rule based on rock and season did better than one number on the development set and worse on the test set, where it was wrong by a factor of 1.51 against 1.48. It gives chalk rivers 8.8 days a year over their banks, where gauges have 2.9. It was dropped, and wold gives every floodplain 2.2 days. That number is within a factor of 2 at 76 % of the test gauges.

**Narrow places (6.11, 6.12).** Of the 20 costliest gates found on pixels of 50 m, 13 are found again at 100 m and 11 at 250 m, where 15 were required and chance gives fewer than one. When the box around them is doubled, 9 are found again, or 14 if 10 km of land around the box is included. A likely cause is that a river that can be waded and one that cannot may fall into the same pixel. **Gates should be read as places worth looking at, not as findings,** and calculated on 50 m pixels with at least 10 km of land around the box.

<!-- end-supplement-only -->
