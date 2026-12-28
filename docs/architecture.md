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

## The parts

| Part | Modules | What it does |
|---|---|---|
| Raw maps | `sources`, `sources.terrain`, `sources.ground`, `sources.climate`, `sources.records`, `sources.rasters`, `sources.fetching`, `licence` | One reader for each map, all giving the same fields. Every file is checked by its hash; every source has a licence class, and a store can only be cut from sources whose licences go together |
| Tiles | `cut`, `habitat`, `split`, `grid`, `store`, `card`, `release` | Reads terrain at 10 to 50 m, sorts each pixel into one of eight habitats by its height over the stream, slope and distance from the channel, and keeps their shares and conditions in each cell. A whole country is worked river basin by river basin |
| Rivers | `rivers`, `rivernet` | Rivers as linked lines with flow, width, depth and speed; and which cell drains to which |
| Hillslope laboratory | `physics`, `physics.hillslope` | Drain a synthetic strip into a stream at any grid spacing, independently of the monthly engine. [Try it](hillslope.md) |
| Water engine | `engine`, `engine.core`, `engine.water`, `engine.params`, `engine.site`, `engine.squares`, `engine.held`, `engine.gley`, `engine.weather`, `engine.stream`, `engine.flood`, `engine.storage`, `engine.storm`, `engine.chemistry` | Snow, soil water, the water table, open bog, fen and floodplain, by the month, for each habitat of each place. Also flood days, the year's strongest gust, and soil acidity |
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
