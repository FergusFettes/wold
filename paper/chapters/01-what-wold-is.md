## 1. What wold is, and what it must not be used for

**A model forest is only as good as the ground it stands on.** Many forest models give each site a climate and a store of soil water. The ground between two sites can still differ more than their climates do. In one square kilometre of Britain, a river bank, a wet flat and a thin-soiled slope can lie side by side, and each suits different trees.

**wold describes that ground, and how water moves through it from month to month.** It turns maps of terrain, rock, rivers and climate into square cells, each split into up to eight habitats. It then follows the water: rain, snow, leaves, soil, roots, the water table, and what the river takes or lends. A separate forest model, weald, grows the trees. The two can run apart or together.

**The question behind it is how much of this detail trees need.** Detail costs little computer time here: water is about a tenth of a run with trees. What it costs is assumptions, since each new part needs numbers that somebody has to find or guess. So the soil, the water table and the crowns' effect on water can each be switched off or run at one or more levels of detail, and the effect on the forest measured. A part that changes nothing, anywhere, can be left out. A part that matters only on wet ground can be kept for wet ground.

**We want it for two jobs.** The first is to help people think about restoring woodland on real land. The second is to run Britain's landscape forward from the end of the last ice age and compare it with what pollen and peat record. The second is the harder test, because the answers are already in the ground.

**It is not ready for either.** About half its rules and numbers are assumptions, it fails many of its tests (section 10), and its effects on the forest depend on a tree-growth rule with a known fault (section 11).

**wold says what the ground offers trees.** It has two parts. The *cutter* turns open maps into a grid of cells, each with shares of eight habitats and their conditions. The *engine* steps soil water, and separately soil acidity, on such cells through time.

It is for asking how ground, water and weather change which trees grow in Britain over centuries.

**Do not use it for:**
- flood risk or river levels: the river in the engine never moves;
- the state of a real field, farm or nature reserve: soil depth, texture and base status come from rules, not a survey;
- drained, embanked or pumped land: none of these is represented ([`GAP 4`](gaps.md));
- soil pH on lowland sand: the model fails there (section 10);
- a forecast for a given year: weather is drawn at random from the record.

**Patterns it is judged by:**

| Pattern | Source | Status |
|---|---|---|
| Height of river banks by channel width | River Habitat Survey | fitted on half the sites, tested on the rest |
| Width of the mapped river | OS VectorMap | checked at 5 places, not fitted |
| Timing of soil moisture, by month and between summers | COSMOS-UK, 43 sites | checked, not fitted |
| Soil pH under 14 tree species after 30 years | Reich et al. 2005 | checked, moderate |
| Topsoil pH of British heath and pinewood | published surveys | fails on lowland sand |
| Rivers: yearly flow, winter against summer, each month | National River Flow Archive, near-natural gauges | passes on gauges held back |
| Summer water under open ground | Environment Agency boreholes, 330 wells | fails |
| Which ground is bog or fen | England Peat Map | fails: finds a third of it |
| Water level in bogs | six British bogs | passes, all used in building |
| Water level in a fen | Wicken Fen | summer passes, winter 0.33 m too dry |
| Topsoil texture; gleyed soil | European soil profiles; National Soil Inventory | fails |
