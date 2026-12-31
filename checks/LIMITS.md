# What wold never lets happen

Hard cut-offs in the code: what is exactly zero, or capped, or the same every year. Worst first over a thousand years, by judgement. The last column is the card that will close it.

| Cut-off | What it shuts out | Card |
|---|---|---|
| Weather is dealt from 76 recorded years (1950 on), each used once before any comes again | Any year worse than those on record; dry or cold spells that would need more than five years to follow on | 5.2 |
| Rain changes from year to year by the Met Office's 5 km grid, at 0.97 to 0.99 of a gauge's swing; warmth and evaporation still by TerraClimate | High ground, where few gauges stand behind the grid; droughts drawn by evaporation. Outside Britain: `--rain terraclimate`, whose rain swings by 0.8 | 5.1 |
| Low ground by the sea drains to its river as any other does, but its water falls no lower than mean sea level | Coastal marsh and its woods: no salt, no tide that comes and goes, no flood by the sea, and no creeks in low ground a square or more behind the shore | 2.3 |
| No rain passes the soil until the soil is full | Early rise of water tables and streams in autumn, everywhere. At Wicken the wells rose 0.3 m in September 2010, wold's 0.08. Cracks and roots let rain past dry soil; no measured share by soil found (`experiments/dry_bypass.yaml`). An option, `passes`, lets through a share of the rain that evaporation leaves, as river models do: foretold and met on 96 rivers, better on wells with the table by rock, but not at Wicken (`experiments/rain_passes.yaml`) | 2.3, 2.4 |
| Grass drinks all that the air can take until its rooted soil holds under half of its water | Summer thrift, in droughts everywhere: German wet meadows fell to 0.81 to 0.85 of reference in dry 2018, wold's floodplain grass stays at 0.96 to 1.00 on three of four. Some 75 to 95 mm too much in such a summer (experiments/grass_water.yaml) | 2.3 |
| The average climate is today's in every century, but for the growing bogs. Theirs is a climate model's snapshot every thousand years with straight lines between | Cold and warm centuries, the cold spell 8,200 years ago, sharp shifts, runs of dry decades: the fat tails of history | history |
| The climate model's snapshots at 1, 2, 4, 5, 7, 9 and 11 thousand years carry a correction borrowed from other dates | Not to be told as history: hot Julys at 1,000 and 7,000 BP, drought at 7,000, a cool, wet 11,000, and in the south-east a wet summer at 9,000. Where one of them decides something, run `hadcm3_fine` beside it (`experiments/raw_months.yaml`, `raw_air.yaml`) | history |
| Growing bogs begin on any wet ground within a century, as moss litter gathers at a bog's full rate on raw soil, and over a whole square at once. Creep from wet spots, tried apart from the engine, mends a quarter of it | Bogs 5,400 years older than their dates, and twice as deep on hills; none on low ground, where rivers and sea do not back water up (`experiments/bog_history.yaml`) | 8.4, 8.5 |
| Under a bog that grew, the rivers get the water that the slopes would give without it: a bog's own runoff does not reach the river net | Rivers below large bogs, by month | 8.4 |
| When a bog began cannot be told. Against 27 dated bases in 14 places the miss is 5,130 years, where one age for all misses by 2,032; five other sets of rules fail as well. Which dated peats had begun is told no better than chance, or than rain | Any use of the age of a bog, or of bog in a past century, at one place. By 6,000 years ago 79 % of places have a bog, for 43 % dated (`experiments/bog_mark.py`) | 8.5 |
| How much bog, not where. On test ground at Rannoch and Breadalbane 42 % is mapped peat, for 42 % in the working set and 89 % in the usual. Both name the mapped cells no better than the wettest or the flattest ground in equal number | Any use of the place of a bog, and any amount from the usual set. The working amount is fair over a wide area, and 13 points short to 3 over in one box of 30 or 40 km (`experiments/mapped_peat.yaml`) | 8.4 |
| No bog holds trees, and today's rules put bog on 28 % of the ground where 17.6 % is mapped. The set to be had by name has 15.4 %, begun too late | Woods of wet hills, by more than anything else in the ground: 1 or 26 m²/ha in one Lake District box 6,000 years ago (`experiments/peat_early.yaml`) | 8.4 |
| Before its peat and river silt, ground is bare rock in the runs through history, since the map does not say what lies under them | Ground there that is really till: too open, or too sour | none |
| The engine loses more water a year than river basins do: 29 mm more under 800 mm of rain, 176 more over 1,500, at the middle of 195 build gauges | Wet hills: too dry by about a third of what evaporates there. Yearly river flow is not touched, as it has its own rule (`experiments/dry_east.yaml`) | 3.1, 4.4 |
| Potential evaporation comes from warmth alone | Hills over 200 m: 17 to 20 % too high, 80 to 140 mm a year, at 13 stations; right to 5 % below. Everywhere too low in spring and 40 % too high in October to December (`experiments/height_evaporation.yaml`) | 4.4 |
| A square of 1 km has one warmth, from foot to top | Hill squares: 0.6 °C for each 100 m, so 0.8 too warm at Lowther Hill's top. Tree lines and late snow inside a square (`experiments/hill_climate.yaml`) | 5.3 |
| Snow falls and melts by a month's mean: a month over 3 degC has none | Cold spells in mild months: a quarter of the days that snow lies on low ground, and half too many over 400 m (`experiments/snow_days.yaml`) | 5.7 |
| Bank and floodplain flood about 2 days a year. The floodplain's days follow each winter's flow only in runs with weald; above the flood line it never floods | The hundred-year flood | 3.7 |
| One water table under a square | The head in the rock and the water in a river's silt may differ. Not shown where tested: at Boxford they agree within 0.1 m (experiments/river_soil_water.yaml). Soil water beside two rivers lay 1.6 to 1.9 m nearer the ground than wold's table in summer; at a third the tubes were dry (experiments/dry_tubes.yaml) | 2.4 |
| No water perches on tight subsoil, unless asked for (`engine.site.parted`, off: its leak is not known within a factor of 1,000). A square has one water table, in the rock | Four in ten soils of England and Wales: 38 % of 2,531 pits have such a layer, 31 cm down, and wold's winter water there is 14 m down. Wet winters and shallow roots on till and mudstone (`experiments/pits_gley.yaml`) | 4.1, 2.4 |
| No water rises into a floodplain from the rock below | Chalk valleys fed by springs: Boxford's soil water stays 0.7 to 0.9 m nearer the ground than wold's | 2.4 |
| Water left standing in hollows after a flood or rain has no days of its own | Wet hollows that stay under water for weeks; nothing measured to set it by | 2.9 |
| Rivers, lakes and coast stay where they are | New bars, cut-offs, filled lakes: fresh bare ground | 3.12 |
| Land beside a great river is judged by the flood of the small stream it drains to | Floodplain too narrow along the Thames: it holds 62 % of the mapped river silt, 71 % by the older river lines. Letting the great flood back up the streams finds 77 %, but names far too much land | 1.3 |
| Reservoirs are left out of the natural water, and with them the lakes that stood there before the dam | Loch Ericht and Thirlmere are dry ground. Old outlines or levels would mend it, as from the Bathymetrical Survey of the Scottish lochs | later |
| Landslips and avalanches never happen; scour is zero away from rivers | Fresh ground on slopes | none yet |
| Bog and fen are where today's map has peat, yes or no | Peat starting, spreading, bursting or drying | 8.6 |
| Wet ground is fed only by its own rain, its stream and, on fen peat, a set 10 mm a month. No springs, and no seepage at the foot of slopes | Most small fens off peat: by 50 m pixel wold wets 27 % of them on 6.5 % of the land, 4 % by default. Seepage placed by rock was tried and made the placing worse (experiments/seepage.yaml) | 2.2 |
| A fen's supply is the same every month of every year | A failed spring | 2.3 |
| Steep ground starts at 30 degrees, and habitats at 2, 10 and 40 m over the stream; soil depth is fixed | Erosion and build-up; ground that is in between | 4.1 |
| No place is calmer than flat land | Sheltered valleys: storms there are too many, not too few | 5.8 |
| Every stream's dry months are the country's: no stream runs dry before another, and what one square takes the next still has | Winterbournes and small streams that stop in summer; long droughts down one river | 3.2 |
| How long a river's water waits goes by four classes of rock, and was fitted to British gauges. In Britain's dry east it is weak: under 800 mm of rain each month is out by 0.30 of the mean flow on the build gauges and 0.21 on the test gauges, for 0.12 and 0.11 over all | Summer flow of lowland rivers in the east, which wold gives as too low | 3.2, 3.16 |
| The same wait does not hold in Germany and Denmark. On 401 basins each month is out by 0.22, worse than giving every river the same year (0.13): wold's soil lets out almost no water in summer, and the rivers there still run at about half their mean (experiments/rivers_abroad.yaml) | Rivers outside Britain, in summer most of all | none yet |

Closed data that was touched:

- Irish peat dates, 2026-12-23: 11 Irish points stood in the first deal of the dated bases, since the national store has climate for Ireland. One run read the ages at the 4 in the build part into its middle and quarter figures. Those figures are thrown away, and the points are out of the list. The other 7 were not read.

Cut-offs that stay:

- A hill adds at most 1.2 times the mean wind: a published upper bound (Taylor and Lee 1984).
- Stores never go below empty or above full, and open water holds no trees: physics.
- Yearly gusts have no cap. The gust passed once in 1,000 years is 1.23 times the 50-year one, though that end of the curve rests on under 100 years of records, and one storm strikes the whole map (5.6).
- Floors such as 1e-9 only keep sums from dividing by zero.
