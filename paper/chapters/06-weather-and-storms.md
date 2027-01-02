## 6. Weather and storms

### 6.1 Recorded years

**How a year of weather is made.** Each simulated year takes a real recorded year and applies its departures from normal to the average climate. Let $x_{ym}$ be the record in year $y$, month $m$, and $\hat x_{ym}$ its straight-line trend. Then

$$T = \bar T_m + (x_{ym} - \hat x_{ym}), \qquad P = \bar P_m \, \frac{x_{ym}/\hat x_{ym}}{\langle x_m/\hat x_m \rangle},$$

Temperature uses the first formula and rain the second; evaporation is treated in the same way as rain. $\bar T_m$ and $\bar P_m$ are the average climate described above. The departures average to zero, so the variation does not shift the mean. The twelve months of a year stay together. Years are drawn in runs of five that follow each other in the record, so that cold years come in groups as they do in the long English series. Every run of years is used once before any is used again.

**Two spans of record are used.** Single places draw from the 76 years 1950 to 2025. Runs over maps (`Dealt`, for `MapGround`) draw from 40, 1971 to 2010, the years for which the Met Office's grid has every field that evaporation needs. So trees on a map, today's or through time, never experience the summers of 1959, 2018 or 2022. The effect of the shorter span on trees has not been measured (`GAP 16`).

**Rain varies from year to year as much as gauges show.** At seven British stations kept back for testing, the spread between years in the grid's half-year rain is 0.97 to 0.99 of the gauge's. For TerraClimate, another data set, it is 0.80 to 0.87 (`experiments/rain_grid.py`). These gauges are probably among those that the grid is made from.

**Days within a month are an option.** `wold.drawn_days` draws the temperature and rain of each day and keeps each month's mean and total. A hidden run of wetness is cut at a level set by the month's rain. So wetter months have more wet days, as gauges show on hills and low ground alike, and the heaviest rain falls within wet spells. Scored on 42 stations of mostly low ground that set none of its numbers, it misses the longest dry spell in two months by 1.3 to 1.6 days, where the earlier rule missed by 2.4 to 2.6, and the wettest day by 3.0 to 3.6 mm, where that missed by 4.1 to 5.1. Real days borrowed from another station are a little nearer in most measures. Stations held back have not been read (`experiments/drawn_days.yaml`).

*What this leaves out:* there are never years worse than those on record, and dry years do not come in groups more than chance would give (`GAP 16`). The departures of evaporation are of the Penman-Monteith kind, so a run that asks for Thornthwaite's mean, and peat grown through time, mix two kinds (`GAP 12`).

### 6.2 The year's strongest gust

**One storm a year strikes the whole map.** The model uses the strongest 3-second gust of the year, at 10 m above open ground. The gust that a place can expect once in 50 years is

$$G_{50} = 1.52 \times 1.04\; v(x, y)\,\frac{1 + g + 0.566}{1 + 0.566}$$

- $v$ is the 50-year, 10-minute mean wind at sea level from the UK wind map: 21.5 m/s around Oxford and 30 in Shetland. We read it by eye at the corners of the 100 km grid (SCI P394, figure 5.1).
- 1.52 turns that mean into a gust over open country (EN 1991-1-4).
- 1.04 adjusts the map to agree with ERA5, a global weather reconstruction, after ERA5 was itself corrected using German stations.
- $g$ is how much faster the mean wind blows because of the shape of the ground, for each habitat in a cell. By default it is zero on flat land and in valleys, and at most 1.2.
- 0.566 is the part of a gust that comes from turbulence, which a hill does not increase.

Each year one number $p$ is drawn, evenly from 0 to 1, for all places at once:

$$G = G_{50}\left[1 + 0.075\,\big(y(p) - y(0.98)\big)\right], \qquad y(p) = -\ln(-\ln p)$$

The 0.075 is fitted to the curves of three stations in Forestry Commission Bulletin 114, figure 2.12, read by eye. They give 0.071 to 0.080.

**Height above the sea has no effect by itself.** What counts is standing above the surrounding land. The building code's rule adds 0.1 % more wind for each metre of altitude. Compared with pairs of German hill and lowland stations, it gives 28 % too much wind above 700 m. Using only the shape of the hill, with nothing fitted, is right on average and typically 11 % out on 14 hills kept back for testing (`experiments/hill_pairs.yaml`). The building code's rule is kept as an option.

**The wind over low ground is the weak part.** The curves for Larkhill, Eskdalemuir and Tiree, read by eye from an older figure, are 10 to 13 % windier than the model (`checks/c5_4_low_gusts.py`). The building code's rule comes closer at the two inland ones.

Fourteen Dutch and Irish stations by the sea agree with ERA5: they give 0.98 to 1.00 of its value (`experiments/sea_wind.yaml`). On the outer Atlantic coast two of four stations are 8 to 10 % windier than ERA5, so runs there should also be made with the wind 10 % higher.

**Gusts differ less across Britain than the wind map says.** At 66 lowland stations used for development, the 50-year gust rises from the calm south-east to the windy north-west only 0.67 times as fast as the wind map, measured on logarithms. Pooled across all 66 stations the 50-year hourly mean wind rises 1.04 times as fast. Coastal exposure is a plausible partial explanation for that split, because northern stations sit mostly on smoother coasts where mean winds are faster relative to gusts. Controlling for distance to the sea lowers the 50-year hourly-mean slope to 0.75 and narrows the extreme gust-over-mean difference from −0.37 to −0.18 (whose 90 % interval crosses zero). Among the 31 coastal stations within five kilometres of the sea both gusts and hourly means rise 0.53 times as fast as the map, though a gap of −0.36 remains among the 13 coastal stations on the 1981 to 2010 panel. Thus the map appears to overstate the regional contrast of gusts, and likely of mean winds too once coastal exposure is separated, without settling the cause. An option flattens that contrast by holding the added turbulence fixed at the level of a place with a map wind of 24 m/s. With the overall wind level estimated from stations in other parts of Britain, the option lowers the typical error at 50 years from 9.7 % to 8.8 %. It is off by default and has not been tested on the stations held back (`experiments/midas_gusts.yaml`).

*What this leaves out:*
- Shelter behind hills and the direction of each storm (`GAP 21`). By default a deep glen gets the wind of flat land. One option lets surrounding hills slow the wind. Another replaces the 4 % increase everywhere with up to 10 % near the sea and none from 100 km inland.
- Any link between a year's storm and its rain.
- The size of a storm (`GAP 22`). A single draw suits a map some tens of kilometres across, not all of Britain.
