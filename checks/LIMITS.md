# What wold never lets happen

Hard cut-offs in the code: what is exactly zero, or capped, or the same every year. Worst first over a thousand years, by judgement. The last column is the card that will close it.

| Cut-off | What it shuts out | Card |
|---|---|---|
| Weather is dealt from 76 recorded years (1950 on), each used once before any comes again | Any year worse than those on record; dry or cold spells that would need more than five years to follow on | 5.2 |
| Rain swings from year to year by 0.8 of what gauges show in summer, 0.87 in winter | The depth of real droughts. `--rain-swing` (off) mends it for a single wood; neighbouring squares then move together too much, so districts swing 0.15 too far | 5.2 |
| Low ground by the sea drains to its river as any other does, and takes no water from the sea. A floor at mean sea level is built and off (`sea_floor`) | Coastal marsh and its woods. With the floor there is still no salt, no tide that comes and goes, no flood by the sea, and no creeks in low ground a square or more behind the shore | 2.3 |
| No rain passes the soil until the soil is full | Early rise of water tables and streams in autumn, everywhere. At Wicken the wells rose 0.3 m in September 2010, wold's 0.08. Cracks and roots let rain past dry soil; no measured share by soil found (`experiments/dry_bypass.yaml`) | 2.3, 2.4 |
| The average climate is today's in every century | Cold and warm centuries | history |
| Bank and floodplain flood 2 and 10 days, every year alike; above the flood line never | The hundred-year flood, and years without one. Gauges say 2.2 days on the floodplain, more after wet winters (`--gauged-floods`). Off: weald's woods there turn to beech, as the 10 days stand in for wet roots | 3.7 |
| One water table under a square | The head in the rock and the water in a river's silt may differ. Not shown where tested: at Boxford they agree within 0.1 m (experiments/river_soil_water.yaml). Soil water beside three rivers lies 0.8 to 1.9 m nearer the ground than wold's | 2.4 |
| No water rises into a floodplain from the rock below | Chalk valleys fed by springs: Boxford's soil water stays 0.7 to 0.9 m nearer the ground than wold's, even with `--held-floodplain` | 2.4 |
| Water left standing in hollows after a flood or rain has no days of its own | Wet hollows that stay under water for weeks; nothing measured to set it by | 2.9 |
| Rivers, lakes and coast stay where they are | New bars, cut-offs, filled lakes: fresh bare ground | 3.12 |
| Landslips and avalanches never happen; scour is zero away from rivers | Fresh ground on slopes | none yet |
| Bog and fen are where today's map has peat, yes or no | Peat starting, spreading, bursting or drying | 8.6 |
| A fen's supply is the same every month of every year | A failed spring | 2.3 |
| Steep ground starts at 30 degrees, and habitats at 2, 10 and 40 m over the stream; soil depth is fixed | Erosion and build-up; ground that is in between | 4.1 |
| No place is calmer than flat land | Sheltered valleys: storms there are too many, not too few | 5.8 |
| Every stream's dry months are the country's: no stream runs dry before another, and what one square takes the next still has | Winterbournes and small streams that stop in summer; long droughts down one river | 3.2 |

Cut-offs that stay:

- A hill adds at most 1.2 times the mean wind: a published upper bound (Taylor and Lee 1984).
- Stores never go below empty or above full, and open water holds no trees: physics.
- Yearly gusts have no cap. The gust passed once in 1,000 years is 1.23 times the 50-year one, though that end of the curve rests on under 100 years of records, and one storm strikes the whole map (5.6).
- Floors such as 1e-9 only keep sums from dividing by zero.
