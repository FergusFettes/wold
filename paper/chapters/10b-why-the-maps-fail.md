<!-- supplement-only -->

### 10.4 Why the checks of ground, rivers and crossings fail

Scores are of the test parts at the freeze, where a check has parts. Causes marked *likely* have not been tested.

**Slope on low ground (1.2).** The 50 m map makes low ground 1.17 times too steep. On chalk valleys, other river valleys, hills and all other ground it is right within 2 %. The cause is errors of the survey, which show as slope where the land has almost none: on 25 building squares of low ground the map misses lidar by 0.48 m once each square's mean is taken off, and the land there slopes by 0.49 degrees. It is not that the map gives heights to 0.1 m, which adds 0.4 %. Fourteen mends were tried. None mended low ground and left the other kinds within 1 % of what they were (`experiments/flat_slope.yaml`). *What it touches:* slope wetness and the fifths of a square, on flat land. A square of low ground is also smoother than a foot would find it: at 50 m only 0.65 of the slope seen at 10 m is left.

**Level of the river (1.6).** The check scored each river pixel's own ground, and the water came out 0.78 m off in the middle. The cuts use beds evened along the river, which gave 0.66 m in the same run; the check was put right after it. Either way it fails, and it leans high, by 0.39 m with evened beds. Most of the miss comes with the pixel: lidar averaged to the same 50 m is 0.54 m out by the same rule. With evened beds chalk rivers are best, 0.42 m, and hill rivers worst, 2.12 m. Hill rivers did better here on their own ground, 1.32 m, though on the building part evening had helped them. That is a finding and no ground for changing the rule, until squares not yet read can judge it. *What it touches:* how far roots and floods stand from the water. Within 250 m of a river the height of the land over it is 0.69 m out in the middle.

**Width (3.3).** 64 % of surveyed sites are within a factor of 1.5, against 70 % asked. The rule does not lean, at 1.05 times the survey in the middle: single rivers scatter about it. The flow on the day of the survey is not known, and the check takes the month's mean. Drained area alone gives 51 %.

**Summer depth (3.4).** 46 % are within a factor of 1.5, against 50 % asked. The survey measures one cross-section, and the model gives the mean of a stretch. Two surveys of the same site agree this well on only 63 % of depths, so a rule can hardly be asked for more than that. Drained area alone gives 40 %.

**Flood days (3.7).** A rule by rock and season did better than one number on the building part and worse on the test part, 1.51 times out for 1.48. It gives chalk rivers 8.8 days a year over their banks where gauges have 2.9. It was dropped, and wold gives every floodplain 2.2 days. That number is within a factor of 2 at 76 % of the test gauges.

**Narrow places (6.11, 6.12).** Of the 20 costliest gates found on pixels of 50 m, 13 are found again at 100 m and 11 at 250 m, where 15 were asked and luck gives fewer than one. When the box about them doubles, 9 are found again, and 14 if 10 km of land round the box is counted in. A likely cause is that a river that can be waded and one that cannot fall into one pixel. **Gates should be read as places to look at and not as findings,** and worked on 50 m pixels with at least 10 km of land about the box.

<!-- end-supplement-only -->
