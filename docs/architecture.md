# How wold is built

wold turns open maps into ground that a living world can stand on: a store of tiles for any box, water that runs through it month by month, and the peat and sea that have changed it since the
ice. It works out the ground and nothing that lives on it.

```mermaid
flowchart LR
  raw[raw maps] -- "cut reads, once" --> store[(tile store)]
  raw -- "rivers.py routes" --> lines[(river lines)]
  store -- "places and average climate" --> engine[water engine]
  rec[recorded weather] -- "deals years" --> engine
  lines -- "say what flows on, and where" --> engine
  store -- "bare ground, past the guard" --> peat[peat through time]
  past[past climate and sea] --> peat
  engine -- "depth to water" --> peat
  peat -- "peat and sea, each century" --> ground[MapGround]
  engine -- "wetness and drought, each year" --> ground
  ground -- "ground of the year" --> trees([a tree model])
  trees -- "crown cover" --> ground
```

## Six parts, and who owns what

wold is six parts, because six questions need different scales. Each quantity has one owner. The others read it from the owner and do not work out their own.

| Part | Scale | The one question | It owns |
|---|---|---|---|
| **Weather** | 1 km, a month | What falls, and what does the air ask for? | Rain, warmth, evaporation asked for, and how they swing from year to year |
| **Ground** | 50 m to 1 km, fixed | What is it made of, and how far is a stream? | Soil, rock, slope, kinds of land, how fast ground lets water through |
| **Water** | 1 km in kinds of land, a month | How wet is it here? | Depth to water, what plants drink, water given to the stream |
| **Rivers** | 50 m lines, a month | How much passes this bank, and when? | Flow, width and depth of rivers, and the water that enters a box |
| **Peat** | 1 km in five parts, a century | How deep has it grown? | Depth of peat and silt in each century |
| **Laboratory** | metres, minutes to days | What may the others leave out? | The size of their error, never their water |

A tree model stands outside. It takes water and air, and gives back crowns.

## From one side's number to the other's

Months are counted alike in rivers, a twelfth of a year each. Water in the ground is in mm over land, peat and depths are in m, flow is in m³/s.

| From | To | The step |
|---|---|---|
| Weather | Water, Peat | mm a month over each square. A recorded year is laid on the average: degrees are added, rain and evaporation are multiplied |
| Weather | Rivers | The same rain and evaporation, by the sun. The year's flow is a formula of the two, and the months are scaled to it |
| Weather today | Weather of the past | Only the change goes over: degrees added, rain and evaporation multiplied |
| Ground | Peat | Mean distance to a stream, m, from 25 points in each square. Peat starts on 0.5 m of bare soil and may not see today's peat or soil |
| Rivers | Water, at the edge of a box | 1 m³/s is 2,630 mm a month over 1 km². Divide by the share of the square that is dry land |
| Water | Water, down a river | mm over a square's land, times that land in km², over the land of the next square |
| Water | Peat | Mean depth to water, m, over 20 worked years for each century |
| Peat | Water | Peat of 0.1 m or more is bog. It gets a water table of its own, as open grass ground whatever stands on it |
| Laboratory | Water | Days for a slope to drain, by its length and steepness |
| Trees | Water | The share of ground under crowns, 0 to 1, for the years that follow |

**Do not set the waits beside each other.** Water waits 45 days in the engine's table. In the river map part of it waits "122 days", but each month's water goes in on the first, so that is 107 in the mean.

**Where two parts still give two answers.** These are known and left so for now:

- *The year's water in dry country.* Under 800 mm of rain the river map sends rivers 219 mm a year and the engine 106. Check 3.17 guards the gap (`experiments/dry_year.yaml`).
- *The season of a river.* Months from the map and from the engine lie apart, most in dry country. Banks hardly feel it (`experiments/two_boxes.yaml`).
- *Bog mapped today.* Trees meet it dry unless a run asks for `bog_water`.
- *Coast.* On 9,389 coast squares, 0.9 % of the land, the river map has no weather and lets 300 mm a year run off. The store has weather there, carried from the nearest land. `rivers.cut(coast="carried")` gives the river map the same, off for now (`experiments/coast_air.yaml`).
- *Tight ground.* Three rules, each now called by what it asks: drains too slowly for its rain (bogs), held up by its subsoil (`held_up`), a tight layer guessed from slope (`perch_shares`) (`experiments/three_tights.yaml`).
- *Peat's air.* Peat may be grown on evaporation by warmth. A run by the sun must say so (`peat_evaporation="own"`).
- *Widths.* Stream widths, and so banks and floodplains, still follow evaporation by warmth.

`tests/test_joints.py` guards the joints that nothing else did. `experiments/joints.yaml` tells what happened when each joint was broken on purpose.

## Before a new split

1. Name the question and the scale, in metres and days, that the present part cannot serve.
2. Name one owner for each quantity both sides hold.
3. Write the step from one side's number to the other's, in true days and mm.
4. Add a check where they meet, that fails when they part by more than a stated amount.
5. Run it with the other side's fault mended and not mended. If it helps in one case only, it is a patch.
6. Give a reason of scale, or say what will end it.

## The parts

| Part | Modules | What it does |
|---|---|---|
| Raw maps | `sources`, `sources.terrain`, `sources.ground`, `sources.climate`, `sources.records`, `sources.rasters`, `sources.fetching`, `licence` | One reader for each map, all giving the same fields. Every file is checked by its hash; every source has a licence class, and a store can only be cut from sources whose licences go together |
| Tiles | `cut`, `habitat`, `split`, `grid`, `store`, `card`, `release` | Reads terrain at 10 to 50 m, sorts each pixel into one of eight habitats by its height over the stream, slope and distance from the channel, and keeps their shares and conditions in each cell. A whole country is worked river basin by river basin |
| Rivers | `rivers`, `rivernet` | Rivers as linked lines with flow, width, depth and speed; and which cell drains to which |
| Hillslope laboratory | `physics`, `physics.hillslope` | Drain a synthetic strip into a stream at any grid spacing, independently of the monthly engine. [Try it](hillslope.md) |
| Water engine | `engine`, `engine.core`, `engine.water`, `engine.days`, `engine.params`, `engine.site`, `engine.squares`, `engine.held`, `engine.gley`, `engine.weather`, `engine.stream`, `engine.flood`, `engine.storage`, `engine.storm`, `engine.chemistry` | Snow, soil water, the water table, open bog, fen and floodplain, by the month, for each habitat of each place. Also flood days, the year's strongest gust, and soil acidity |
| Through time | `history`, `history.guard`, `history.climate`, `history.start`, `history.peat`, `history.sea`, `history.coast`, `history.grown`, `history.drowned`, `history.nation` | Climate of the last 12,000 years, bare ground to start from, peat that grows on the engine's own water, and the sea that backs up rivers and takes land |
| For a living model | `contract`, `exchange`, `finer`, `settings`, `rooting` | What the two sides hand over; a window of a national store that meets the trees every so many years; settings on file |
| For looking | `datasets` | Fields as xarray datasets and GeoTIFF |
| Published data | `hub` | Finds a release on Hugging Face, reads its store from there, and keeps its river lines on this machine |
| Ways over land | `gates` | Where the cheapest ways across a piece of ground squeeze together |
| Accounts | `provenance`, `provenance.walk`, `cards`, `cli` | A source for every number, scores against measurements, the command line |

## A month of water

`Engine` holds stores in mm for every (run, place, habitat), and `_months` in `engine/core.py` steps them. In each of a month's short steps, for each habitat: rain is caught by leaves or falls as
snow; soil fills, drains and is drawn on by roots, which also reach the water table; a floor under bog, fen or floodplain holds water up and sheds it sideways. What drains reaches the place's one
water table, which empties into its stream. With a river net the places are worked from the hills to the sea, and each stream lends no more than it carries. All that moves is booked, and
`residual()` must stay at rounding.

Every process has levels, by name, down to `off`; a run may set them apart from each other, and old rules stay as named settings.

## Peat and the sea

`history.peat` moves in steps of a century: it lets the engine work some years of water, then lays and rots peat by how deep the water stood, and hands the new ground back to the engine
(`reshape`). `history.guard` refuses it any map of what it should arrive at: today's peat, soil, silt, floodplain. In a run with trees the peat grown so is read back by `MapGround`, century by
century; the trees do not change it.

## Rules that hold throughout

- **Same in, same out.** Chance is drawn from a seed and the place's own number, so a box cut or run in pieces gives what it gives whole. `scripts/same.py` holds eight small pieces to the bit.
- **No sister package is imported.** What a living model may ask is `contract.LivingGround`; weald's own contract is met by shape, and tested against weald where it is installed.
- **Nothing is filled in quietly.** A field with no source is missing in the manifest; a value from a rule is marked `prior`.
- **A map that may not be passed on** does not reach an open store: the licence of the output follows from what was read.

The equations, their tests and their limits are in [paper/methods.md](../paper/methods.md).
