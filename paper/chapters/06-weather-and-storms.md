## 6. Weather and storms

### 6.1 Recorded years

**How drawn weather is made.** Let $x_{ym}$ be the record in year $y$, month $m$, and $\hat x_{ym}$ its straight-line trend. Then

$$T = \bar T_m + (x_{ym} - \hat x_{ym}), \qquad P = \bar P_m \, \frac{x_{ym}/\hat x_{ym}}{\langle x_m/\hat x_m \rangle},$$

with evaporation treated as rain is. $\bar T_m$ and $\bar P_m$ are the average climate above. Departures average to nothing, so variability does not shift the mean. A year keeps its twelve months. Years are dealt in runs of five that follow each other in the record, so that cold years clump as they do in the long English series. All are dealt out before any comes again.

**There are two spans of record.** Single places deal from the 76 years 1950 to 2025. Runs over maps (`Dealt`, for `MapGround`) deal from 40, 1971 to 2010, the years for which the Met Office's grid has every field that evaporation needs. So trees on a map, today's or through time, never meet the summers of 1959, 2018 or 2022. What the shorter span does to trees has not been measured (`GAP 16`).

**Rain swings as gauges do.** At seven British stations held back, the grid's half-year rain has 0.97 to 0.99 of the gauge's spread between years; TerraClimate's has 0.80 to 0.87 (`experiments/rain_grid.py`). These gauges are probably among those the grid is made from.

*What this leaves out:* years worse than the record never come, and dry years do not cluster more than by chance (`GAP 16`). TerraClimate's evaporation is Penman-Monteith, and its ratios are put on a Thornthwaite mean (`GAP 12`).

### 6.2 The year's strongest gust

**One storm a year strikes the whole map.** The gust is the strongest 3-second one of the year, at 10 m over open ground. A place's 50-year gust is

$$G_{50} = 1.52 \times 1.04\; v(x, y)\,\frac{1 + g + 0.566}{1 + 0.566}$$

$v$ is the UK wind map's 50-year 10-minute mean at sea level, 21.5 m/s around Oxford and 30 in Shetland, read by eye at the corners of the 100 km grid (SCI P394, figure 5.1). 1.52 turns that mean into a gust over open country (EN 1991-1-4). 1.04 is what ERA5, set right by German stations, asks for over the map. $g$ is how much faster the mean wind blows for the shape of the ground, taken for each habitat in a cell: zero on flat land and in valleys, and at most 1.2. 0.566 is the part of a gust that comes from turbulence, which a hill does not raise.

Each year draws one number $p$, evenly from 0 to 1, for all places at once:

$$G = G_{50}\left[1 + 0.075\,\big(y(p) - y(0.98)\big)\right], \qquad y(p) = -\ln(-\ln p)$$

0.075 is fitted to the curves of three stations in Forestry Commission Bulletin 114, figure 2.12, read by eye. They give 0.071 to 0.080.

**Height above the sea adds nothing by itself.** What counts is standing above the land around. Against pairs of German hill and lowland stations the building code's rule, 0.1 % more wind for each metre of altitude, gives 28 % too much above 700 m. The hill's shape alone, with nothing fitted, is right on average and typically 11 % out on 14 hills kept back (`experiments/hill_pairs.yaml`). The code's rule stays as an option.

**The wind over low ground is the weak part.** The curves of Larkhill, Eskdalemuir and Tiree, read by eye from an older figure, are 10 to 13 % windier than the model (`checks/c5_4_low_gusts.py`). The code's rule comes closer at the two inland ones. Fourteen Dutch and Irish stations by the sea side with ERA5: they are 0.98 to 1.00 of it (`experiments/sea_wind.yaml`). On the outer Atlantic coast two of four stations are 8 to 10 % windier than ERA5, so runs there should also be made with the wind 10 % higher. Between 4 and 17 % over the map, the years between damaging gusts on a hill change three- to fivefold (`experiments/hill_storms.py`).

*What it leaves out:*
- Shelter behind hills, open coasts and wind direction (`GAP 21`). A deep glen gets the wind of flat land.
- Any link between a year's storm and its rain.
- The size of a storm (`GAP 22`). One draw suits a map some tens of kilometres across, not all of Britain.
