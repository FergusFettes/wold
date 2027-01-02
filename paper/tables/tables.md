| table | what | status | source | read | value |
|---|---|---|---|---|---|
| engine.water.SNOW_OFF | daily temperature deviation bins (degC) around monthly mean at 19 MIDAS build stations | measured | experiments/snow_days.yaml | own | in the code |
| engine.water.SNOW_SHARE | ratio of daily rain to monthly mean day by temperature bin at 19 MIDAS build stations | measured | experiments/snow_days.yaml | own | in the code |
| engine.water.SNOW_WET_CHANCE | wet-day (>= 0.2 mm) probability at coldest and mildest temperature bins, MIDAS build stations | measured | experiments/snow_days.yaml | own | in the code |
| engine.water.SNOW_PERSIST | AR(1) day-to-day persistence leaving 0.70 within-month lag-1 correlation at 19 MIDAS build stations | measured | experiments/snow_days.yaml | own | 0.77 |
| engine.days.WET_MEMORY | likeness of the next day's wetness, in passing weather and in settled spells | fitted | experiments/drawn_days.yaml | own | in the code |
| engine.days.WET_SETTLED | share of the hidden wetness's variance that is settled spells | fitted | experiments/drawn_days.yaml | own | 0.19 |
| engine.days.WET_DAYS | a and b of the share of days with rain, by the month's mm a day | fitted | experiments/drawn_days.yaml | own | in the code |
| engine.days.WET_POWER | power by which rain grows with wetness over the level | fitted | experiments/drawn_days.yaml | own | 1.9 |
| engine.days.WET_WARM | likeness of wetness and warmth within a month: mean, swing, and months before mid January of its peak | fitted | experiments/drawn_days.yaml | own | in the code |
| engine.days.BACK_DAYS | days of the past that count in the hidden wetness; older days weigh under 1e-5 | prior | experiments/drawn_days.yaml | own | 88 |
| engine.water.BURST_PERSIST | chance of repeating the wetness rank for drifts_bursts | prior | experiments/daily_weather.yaml | own | 0.25 |
| engine.water.SPELL_SHAPE | gamma shape for drifts_spells and drifts_joined selected on MIDAS build stations | fitted | experiments/rain_spells.yaml | own | 1.0 |
| engine.water.BURST_SHAPE | gamma shape for drifts_bursts wet-day amounts before monthly normalisation | prior | experiments/daily_weather.yaml | own | 0.5 |
| engine.water.SNOW_WET_PERSIST | chance of repeating yesterday wetness rank within a month for drifts_wet and drifts_spells, also across months for drifts_joined | prior | experiments/snow_drifts.yaml | own | 0.5 |
| engine.water.SNOW_LEAST_MM | minimum exposed snow water equivalent (mm) counted as a snow-lying day (~1 cm at 120 kg/m3) | prior | experiments/snow_days.yaml | own | 1.0 |
| engine.water.SNOW_SHELTER | fraction of ground in sheltered hollows collecting wind-blown snow | prior | experiments/snow_drifts.yaml | own | 0.25 |
| engine.water.SNOW_TRANSFER | fraction of fresh snowfall moved from open exposed ground to hollows at full exposure | prior | experiments/snow_drifts.yaml | own | 0.6 |
| engine.water.SNOW_RELIEF_MM | maximum drift water-equivalent excess over exposed ground (mm, ~2 m at 120 kg/m3) | prior | experiments/snow_drifts.yaml | own | 240.0 |
| engine.water.SNOW_EXPOSURE_M | elevation ramp (m) from zero to full wind exposure matching check 5.7 height bands | prior | experiments/snow_drifts.yaml | own | in the code |
| engine.params.SQUARE_M | m, side of the square of land that shares one stream | prior |  | none | 1000 |
| sources.climate.LENDERS | squares of land that lend a drowned one its air. Chosen, not tuned (experiments/drowned_air.yaml) | prior | own | none | 30 |
| sources.climate.LENDER_M | m; only land lower than this lends its air | prior | own | none | 200.0 |
| sources.climate.AROUND_KM | km past the nearest land over which the air's change with height is fitted | prior | own | none | 100.0 |
| sources.climate.BLOCK_KM | km; places of one block share that fit | prior | own | none | 10 |
| sources.climate.FITTED | squares or so that a fit takes, for speed | prior | own | none | 3000 |
| history.climate.KYR | thousands of years before 1950 of the snapshots | published | Beyer et al. 2020 | source | in the code |
| history.climate.FINE_KYR | thousands of years before 1950 of the finer model's runs | published | Beyer et al. 2020, Methods | source | in the code |
| history.climate.MODELS | names of the climates through time | prior | own | none | in the code |
| history.climate.LAST_BP | years before 1950 of the oldest date | published | start of the Holocene, rounded up | standard | 12000 |
| history.climate.TRACE | folder of the second model; changes no result | published | Karger et al. 2023 | data | chelsa_trace21k |
| history.climate.SHORE_M | m from today's land within which a pixel of the second model counts as land | prior |  | none | 10000 |
| history.climate.SMOOTH_M | m, how far the model's change is smoothed | prior |  | none | 60000 |
| history.climate.REACH_M | m, how far a point looks for the model | prior |  | none | 200000 |
| history.climate.COARSE_M | m between the points where the change is worked out | prior |  | none | 20000 |
| history.climate.MODEL | variables read from the snapshots | published | Beyer et al. 2020 | data | in the code |
| history.climate.SNAPSHOTS | where the part of the snapshots around Britain is kept; changes no result | prior |  | none | in the code |
| history.climate.MONTH_DAY | day of the year | published | middle day of each month | standard | in the code |
| history.guard.MAY | layers a run through history may read | prior | own | none | in the code |
| history.guard.LAID | drift laid since the ice, taken off the map | prior | own | none | in the code |
| history.peat.START | years before 1950, about: 11,700 before AD 2000 (Walker et al. 2009) is 11,650 | published | start of the Holocene | none | 11700 |
| history.peat.DENSITY | kg/m3 of peat, give or take 63 | published | 35 samples of the Dee, Swinnen et al. 2019 | source | 128.0 |
| history.peat.FRESH | kg/m3 of fresh litter, the least of theirs | published | Frolking et al. 2010 | source | 50.0 |
| history.peat.OXIC | rot a year in air at 10 degC. The paper fits it together with 0.24 % a year in water, for which wold has ROT, 24 times slower: the pair is wold's own | published | Swinnen et al. 2019 | source | 0.0215 |
| history.peat.DROWNED | rot of litter at the water, over its best rate | published | Frolking et al. 2010, table 2 | source | 0.3 |
| history.peat.FADE_M | m under the water in which that rot falls by e | published | Frolking et al. 2010, table 2 | source | 0.3 |
| history.peat.SEDGE_ROOTS | share of sedge growth under ground | published | Frolking et al. 2010, table 1 | source | 0.8 |
| history.peat.BOG_ROOTS | share of bog growth that is the roots of sedges, and of shrubs and forbs; its six plants weighted by growth | published | Frolking et al. 2010, table 1 | source | in the code |
| history.peat.ROOTS_E | m in which sedge roots thin by e; 80 % in the top 0.3 m | published | Frolking et al. 2010, section 2.1 | source | 0.18640048036788354 |
| history.peat.ROOTS_M | least depth other roots are spread over, m | published | Frolking et al. 2010, section 2.1 | source | 0.2 |
| history.peat.ROT | rot a year in water, about; that it is at 10 degC is assumed | published | Clymo 1984, p. 606 | source | 0.0001 |
| history.peat.LITTER_K | first rot of bog plants' litter, a year | adapted | mean of Frolking et al. 2010, table 1, by growth: 0.55 of moss at 0.09, 0.45 of other plants at 0.37 | source | 0.22 |
| history.peat.SEDGE_K | first rot of the litter of fen sedges, a year | published | Frolking et al. 2010, table 1 | source | 0.57 |
| history.peat.PLANTS | moss, and a bog's other plants: share of growth, first rot of their litter a year, times as fast for 10 degC; 2.1 is the middle of 1.84 to 2.35 | adapted | means of Frolking et al. 2010, table 1; Mao et al. 2018, p. 3 | source | in the code |
| history.peat.MER_BLEUE | degC by month at Mer Bleue, where those rots were set: a sine with its yearly mean and its swing, so January and July are each some 1 degC over the published | adapted | Moore et al. 2007, p. 3 | source | in the code |
| history.peat.SOIL_M | m of soil at the start, assumed by the paper's authors | published | Swinnen et al. 2019 | source | 0.5 |
| history.peat.LITTER_M | m, the depth litter gathers in | published | Swinnen et al. 2019 | source | 0.3 |
| history.peat.BOG_M | m of peat that makes a bog | published | Swinnen et al. 2019 | source | 0.1 |
| history.peat.DEEP_M | m of water in which reeds and sedges still lay peat | prior | landsim priors/water.yaml, 1 to 2.5 | none | 2.0 |
| settings.NAMED | quick, standard and full: how finely a national run is worked (checks/SCORECARDS.md, 0.7) | measured |  | own | in the code |
| settings.PROFILES | release and integration: named bundles of ground rules a run is made with (docs/protocol.md, 2). Release is the default everywhere; integration, evaporation by the sun with no layer in hill soil, is for building on | prior |  | none | in the code |
| finer.LAPSE | K a metre higher, by month, within blocks of 10 km of the 1 km climate (experiments/cell_height.yaml) | measured |  | own | in the code |
| finer.FORESHORE | m a metre, the least fall of the sea floor off a shore: the 1 km sea floor map is too coarse near land | prior | own | none | 0.01 |
| finer.MATURE | years after which soil on ground from the sea counts as old | prior | own | none | 1000.0 |
| history.coast.RES | m, a cell of the national map | prior | own | none | 1000 |
| history.coast.ABROAD_KM2 | km2, the least dry land outside the store that counts as another country and not a bank | prior | own | none | 100 |
| history.grown.ON_SILT | name of the fens' peat in a file grown on the ground before peat and silt | prior | own | none | fen_on_silt |
| history.grown.GONE_M | m of peat under which a part of a square that was bog is one no more | prior | own | none | 0.01 |
| history.grown.CENTURY | years between moves of peat and sea under the trees | prior | own | none | 100 |
| exchange.PEAT_BASE | base status under mapped or grown bog: that of peat in SUPERFICIAL_BASE, with none of the rock below | prior | landsim | none | 0.1 |
| exchange.NITROGEN_LEVELS | names of the three figures in engine.params.NITROGEN | prior | own | none | in the code |
| exchange.AMPLE | stands for nitrogen not told, kg N/ha a year | prior | own | none | 1000000.0 |
| exchange.CELL_M | m, a cell of the national map | prior | own | none | 1000 |
| exchange.LEVEL_YEARS | years over which trees meet the mean water level | prior | own | none | 10 |
| exchange.RECORD | first and last recorded year dealt from | prior | Met Office HadUK-Grid | none | in the code |
| exchange.OUTLIER_M | m, how far the outermost islands may take their good and bad years from | prior | own | none | 150000.0 |
| history.drowned.LOW_M | m, the lowland that lends its slopes | prior | own | none | 100.0 |
| history.drowned.NEAREST | squares nearest in slope that a drowned one draws its lender from | prior | own | none | 30 |
| history.drowned.SAID | words by which a map sheet's description of a unit is read | prior | own | none | in the code |
| history.drowned.SAID_ONE | words read if there is none of the first kind | prior | own | none | in the code |
| history.drowned.MATERIALS | class of each material of the offshore factor map | prior | own | none | in the code |
| history.drowned.SINCE | ground laid since the ice | prior | own | none | in the code |
| engine.core.PIECES | pieces of work a thread; changes no result | prior | own | none | 8 |
| engine.core.ALONE | places that one thread works by itself; changes no result | prior | own | none | 64 |
| engine.core.EMPTY_MM | mm over a floor that count as none | prior | own | none | 1e-06 |
| rivernet.FLOOD_KM2 | km2, the least basin whose flood days are told; the least gauge behind the rule drains 10.5 | prior | checks/data/flood_basins.csv | none | 10.0 |
| rivernet.KNOWN | least share of a basin whose ground must be on the map | prior | own | none | 0.9 |
| rivernet.PASSES | a square whose largest stream drains so many times the land the net gives it is one the net misses | prior | own | none | 2.0 |
| exchange.ROOTED_M | m of soil that holds water for trees | prior | weald | none | 1.5 |
| history.sea.KYR | thousands of years before 1950 of the sea levels | published | Scourse et al. 2024 | data | in the code |
| history.sea.SPRING | half a spring tide over the height of the moon's tide | prior | landsim, source not known | none | 1.34 |
| history.sea.SILT_M | silt laid a year at a river's mouth, m | prior | landsim priors/water.yaml, 2 to 10 mm | none | 0.005 |
| history.sea.SILT_E_M | how far up the river silt falls by e, m | prior | landsim priors/water.yaml, the reach of its tide, 10 to 60 km | none | 25000.0 |
| history.sea.LAID_M | by drift, metres laid since the ice on ground under so many metres; middle squares of the Fens, a guess elsewhere | measured | Payne et al. 2025, figure 4 | source | in the code |
| history.sea.POND | where a fresh river stands at the coast, from mean sea level (0) to high water of springs (1) | prior | landsim priors/water.yaml, 0 to 1 | none | 0.5 |
| history.peat.WASHED | solid peat lost under whole vegetation, t/km2 a year: a round number for six catchments whose middle is 3.35; worn or ploughed bogs in the same tables lose 10 to 110 | measured | Li et al. 2018, table 1; Pawson et al. 2008, table 2 | source | 3.0 |
| history.peat.REACH_M | m of peat over which a fen lives on rain | prior |  | none | 1.0 |
| history.peat.SHUT | mm a day, next to nothing: what a layer lets down once peat has shut it, for `closes` | prior |  | none | 1e-12 |
| history.peat.BLANKET_WARMEST | degC, the warmest month over which no blanket bog lies; from a world map with Britain in it, so no map of Britain can confirm it | published | Gallego-Sala and Prentice 2013, p. 152 | secondhand | 14.5 |
| history.peat.HILL_K | m a day, sideways conductivity of an old hillside mineral soil over a tight or perched floor | adapted | Seibert et al. 2003, Svartberget (8.6 m a day at 0.1 m, tenfold slower each 0.45 m, integrated over 0.35 m; experiments/hill_speed.yaml) | source | 6.0 |
| history.peat.CLOG_YR | years in which young mineral soil sideways conductivity falls by e toward HILL_K | adapted | Maier and van Meerveld 2021 (10.5880/fidgeo.2021.011; 3,900 yr on granite and 6,700 on limestone moraines; experiments/peat_early.yaml) | data | 5000.0 |
| history.peat.CLOG_RATIO | ratio of fresh-moraine to mature subsurface conductivity for asymptotic clogging | measured | Maier and van Meerveld 2021 (10.5880/fidgeo.2021.011, tables 5-6; pooled 5-40 cm subsurface fit with per-stratum intercepts, n=144; experiments/bog_starts.yaml) | data | 11.66 |
| history.peat.CLOG_ASYMP_YR | relaxation timescale (years) of asymptotic mineral-soil clogging toward HILL_K | measured | Maier and van Meerveld 2021 (10.5880/fidgeo.2021.011, tables 5-6; same pooled 5-40 cm fit, dAIC=-12.3 over pure exponential; experiments/bog_starts.yaml) | data | 2848.0 |
| history.peat.CORE_SCALE | ratio of hillslope sideways conductivity to small cores, kept on clayey drift that does not clog | published | Di Prima et al. 2017 (EGU2017-4710; middle of 5.8 and 6.4; experiments/peat_early.yaml) | source | 6.1 |
| history.peat.CREEP | regression coefficients for ln(cm a year) of lateral bog spread: intercept, slope (deg), fines (%), latitude (deg N) | published | Juselius-Rajamaki et al. 2023, table 3 (CC BY) | source | in the code |
| history.peat.CREEP_FLOOR_M | m, minimum lateral step between adjacent terrain fifths (one 50 m pixel) | prior | OS Terrain 50 | none | 50.0 |
| history.peat.SPREAD | swing of a month's rain, of its log | prior |  | none | 0.3 |
| history.peat.EVERY | years between moves of the ground (experiments/peat_nation.yaml) | measured |  | own | 100 |
| history.peat.YEARS | years of water worked for each move (experiments/peat_nation.yaml) | measured |  | own | 20 |
| rivers.RES | m, pixel of the river routing | prior | OS Terrain 50 | none | 50.0 |
| rivers.WAITS | share of runoff that waits in the rock, with wait_days (experiments/autumn_rise.py) | measured |  | own | in the code |
| rivers.RECORDED | the same shares under thirty recorded years (experiments/river_recorded.yaml) | measured |  | own | in the code |
| rivers.RECORDED_DAYS | days of that wait (experiments/river_recorded.yaml) | measured |  | own | 122.0 |
| sources.records.GRID_REACH_M | m, how far a point may take its rain from the 5 km grid | prior |  | none | 15000 |
| sources.records.ISLAND_REACH_M | m, how far an island may take the good and bad years of the coast | prior |  | none | 75000 |
| sources.records.REACH | nodes to look outward for land when the nearest is sea | prior |  | none | 3 |
| habitat.CLASSES | wetness, flood days, soil depth and scour by class | prior | bank scour: Janes et al. 2017; bank flood days: Nixon 1959, p. 162 | none | in the code |
| engine.core.ROOTS_FIRST | names of where roots draw before two-layer soil spills | prior |  | own | in the code |
| engine.core.DRY_GROUND | names of the wet-ground rules, all off, to go back to the ground of before 2026-12-23 | adapted |  | own | in the code |
| engine.core.FEN_GROUND | habitats that count as fen where the map has fen peat | prior |  | none | in the code |
| engine.core.DOWNHILL | habitats from the foot of a slope up, for water that runs on from one to the next | prior |  | none | in the code |
| engine.core.FOOT | place in DOWNHILL of the highest ground over which the water table comes out: the lower slope | prior |  | none | 2 |
| engine.core.FLOODED | habitats a river in flood reaches | prior |  | none | in the code |
| engine.params.DAYS | days a month in the engine | published | Huber 2019 ch. 2 | source | 30.5 |
| engine.params.THIN | m of soil on level ground by class: the middles of what can be dug at 0.5 and 1 m. Option `thin`, off (experiments/thin_soils.yaml) | prior | BGS Soil Parent Material Model, its five classes of soil depth, the words of OR/14/025 by a search page | secondhand | in the code |
| engine.params.THIN_ROCKS | the rocks on which the building borings bear thin soil out (experiments/thin_borings.py) | measured | own | data | in the code |
| engine.params.DEEP_ENDS | clay and sand at a low and a high end, under crowns and under grass. Guesses: the high end of clay under wood, 360 mm; what sand gives in full; grass on clay at the low end, by Surrey share (experiments/deep_store.yaml) | adapted | Breda 1993, 1995 (100 mm in full, 180 in all, oaks under a roof in Lorraine); Roberts and Rosier 2005 III (302 mm gone under oak and 235 under grass, Surrey 1995); Ladekarl 1998 (180, sand, Jutland); Finch 2000 and Blyth 2002 (266 under wood, 124 under grass, sand, Berkshire) | secondhand | in the code |
| engine.params.DEEP_CLAY | which rock and drift are lent the numbers of clay; old hard shales are left out, for which nothing is known | prior |  | none | in the code |
| engine.params.DEEP_SAND | which are lent the numbers of sand | prior |  | none | in the code |
| engine.params.DEEP | mm that soil and rock hold for roots and the part given in full. The 370 mm held is worked out from the summer of 1976 at one farm in Hampshire (experiments/deep_store.py). Upper Chalk, lent to all chalk | adapted | Wellings 1984 (187 mm, the middle of 175 to 200, given in full); Wellings and Bell 1980 (305 mm gone in 1976) | secondhand | in the code |
| engine.params.TEXTURES | bubbling pressure, pore index, conductivity, specific yield | adapted | Rawls et al. 1992, secondhand; Rawls et al. 1983 table 2, whose conductivity is half the full one and is doubled here; Johnson 1967 table 29 | secondhand | in the code |
| habitat.GAUGED_FLOOD_DAYS | floodplain flood days a year, the middle of 139 English gauges (experiments/floods.yaml) | measured |  | own | 2.2 |
| engine.params.PEAT_DEPTH | depth of peat by kind of ground, m (experiments/peat_depth.yaml) | measured |  | own | in the code |
| engine.params.PEAT_LOW | height, m, under which peat is taken for deep lowland peat | measured |  | own | 10.0 |
| engine.params.HILL_PEAT_MM | rain over evaporation, mm a year, where hill peat begins and covers all | measured |  | own | in the code |
| engine.params.HILL_PEAT_SLOPE | mean slope, degrees, where hill peat starts to fail and ends | measured |  | own | in the code |
| engine.params.COARSE_RAIN_MM | yearly rain above which topsoil takes the coarsest texture named, mm | measured |  | own | 800.0 |
| engine.weather.RAIN_SWING | stretch of rain departures by half-year, an option (experiments/rain_stretch.py) | measured |  | own | in the code |
| engine.weather.RUN_OF_YEARS | recorded years dealt together; 1 was the default before 2026-12-23. Passes check 5.2 | measured |  | own | 5 |
| engine.weather.TAIL_SHAPES | low, working and high shape of the tail, for rain and for warmth | prior |  | none | in the code |
| engine.weather.TAIL_SHARE | share of years that may come back stronger | prior |  | none | 0.05 |
| engine.params.COVER_TEXTURE | texture of each cover | prior |  | none | in the code |
| engine.params.ROCK_TEXTURE | texture of each rock | prior |  | none | in the code |
| engine.params.RIVER_LAID | texture of banks and floodplains | prior |  | none | silt_loam |
| engine.params.FIXED_INDEX | drought index where soil water is off | prior |  | none | in the code |
| engine.params.NITROGEN | nitrogen plants can take up by ground, kg N/ha a year. Sand: four Dutch acid forest soils (26 to 71, abstract at second hand) and beech and spruce in the Ardennes (about 100 and 50); hard rock: the Ardennes, Morvan and Vosges (57 to 209, abstract), Aber (68 to 90, excerpt). Fen: one undrained alder wood in south Germany (84). Chalk, limestone, clay, till, river and bog: guesses, no year measured in the field was found | prior |  | none | in the code |
| engine.params.ROCK_WATER | memory and yield of each rock's ground water, fitted to 334 build wells; chalk's yield is two to three times that of Allen et al. 1997 | measured | Environment Agency Hydrology API | data | in the code |
| engine.params.ROCK_WATER_SLOPED | memory (as ROCK_WATER) and yield of each rock's ground water for table_shape='sloped'; yields fitted to the swing of build wells whose summer level lies under the ground (experiments/sloped_table.py fit), clay rocks held at Johnson 1967's 0.020; chalk and limestone lie inside Allen et al. 1997, sandstone at 0.052 falls below their 0.10 to 0.15 | measured | Environment Agency Hydrology API | data | in the code |
| engine.params.NITROGEN_ROCK | which ground a rock counts as for nitrogen | prior |  | none | in the code |
| engine.params.NITROGEN_COVER | which ground a surface layer counts as for nitrogen | prior |  | none | in the code |
| engine.params.CANOPY | cover and demand of fixed canopies | prior |  | none | in the code |
| engine.params.ORGANIC | organic acid groups and strength | published | UBA 03/2021 section 3.2.3; Mapping Manual p. V-28, eq. 5.47 | source | in the code |
| engine.params.EXCHANGE | Gapon and aluminium constants by soil group | published | Posch et al. 2003 tables 4, 16, 17 | source | in the code |
| engine.params.EXCHANGE_SD | their scatter | published | Posch et al. 2003 tables 16, 17 | source | in the code |
| engine.params.SOIL_GROUP | soil group of each texture | prior |  | none | in the code |
| engine.params.TEXTURE_CLASS | texture class and clay | published | Posch et al. 2003 table 5 | source | in the code |
| engine.params.WEATHERING | weathering class by parent material | adapted | Mapping Manual tables 5.13, 5.14; which British rock falls in which class is our reading | source | in the code |
| engine.core.STEPS | steps a month of each soil level: a choice between nearness and time. On 153 squares 4 steps put the water 0.02 m from that of 20 at the middle place, one step 0.12 m (experiments/month_steps.yaml) | prior |  | none | in the code |
| engine.storage.TOPSOIL_M | topsoil depth | prior |  | none | 0.3 |
| engine.storage.TABLE | available water by texture and structure | published | JP069 table 14; for the two sands of poor structure, left blank there, the figure for moderate structure is repeated | source | in the code |
| engine.storage.COARSE | soils whose subsoil counts a fifth less | published | JP069 p. 52 | source | in the code |
| engine.storage.HARD_STONE | water in hard stone | published | JP069 table 15 | source | 1.0 |
| engine.storage.CHALK | water in chalk stone | published | JP069 table 15 | source | 10.0 |
| engine.weather.LEVELS | what each weather level lets vary | prior |  | none | in the code |
| engine.storm.WIND_MAP | 50-year 10-minute mean wind at sea level, m/s | published | SCI P394 figure 5.1, p. 19, read by eye to about 0.4 m/s | none | in the code |
| engine.storm.STORM_WINDS | where storm winds come from, degrees: south through west to north-west | prior |  | none | in the code |
| engine.storm.HILL_REACH_M | land needed round a place to work out how far it stands into the wind, m | prior |  | none | 25000 |
| engine.storm.GRID_M | spacing of the wind map, m | published | standard | standard | 100000 |
| engine.storm.COAST_KM | distances to the sea for country-terrain coastal exposure at 10 m, km | published | BS 6399-2:1997 table 4 | secondhand | in the code |
| engine.storm.COAST_EXPOSURE | 10 m country-terrain gust factor S_b over its >=100 km inland value (1.78, 1.73, 1.62 over 1.62) | adapted | BS 6399-2:1997 table 4 | secondhand | in the code |
| engine.chemistry.STAGNANT | drainage below which nothing leaves a layer, m a year | prior |  | none | 0.01 |
| sources.ground.SPMM_NAMES | the texture class each name on the map stands for | prior |  | none | in the code |
| sources.ground.DUG | names suggesting dug channels (River Leam excepted) | prior |  | none | in the code |
| sources.ground.DUG_POOL | names of dug pools | prior |  | none | in the code |
| sources.ground.NATURAL_POOL | names of natural pools | prior |  | none | in the code |
| sources.ground.STRAIGHT | length over distance below which an unnamed channel is dug | prior |  | none | 1.02 |
| sources.ground.LINK_SHARE | share of a water area's length on a natural river | prior |  | none | 0.2 |
| sources.ground.RISE_M_KM | rise of a mapped river from the sea, m a km, for the order of routing only | prior |  | none | 0.002 |
| sources.ground.LIFT_M | m that other land is raised over mapped rivers, for routing only | prior |  | none | 30.0 |
| sources.ground.AGAINST_M | m that running against an arrow of the map costs, a thousand kilometres of river | prior |  | none | 2.0 |
| sources.ground.CANAL_WEIGHT | times its length that a canal counts | prior |  | none | 10.0 |
| sources.ground.GAP_M | gap, m, that a river ending inland crosses to one that reaches the sea | prior |  | none | 500.0 |
| sources.ground.SEA_WIDE_M | width, m, over which low ground is sea and not tidal river | prior |  | none | 500.0 |
| sources.ground.SEA_KM2 | size, km2, over which such ground is sea | prior |  | none | 25.0 |
| sources.ground.SEA_REACH_M | m from the sea within which a river that ends has reached it | prior |  | none | 3000.0 |
| sources.ground.FIRTH_REACH_M | the same for a tidal river whose way over low water 50 m pixels do not show | prior |  | none | 15000.0 |
| sources.ground.CUT_SHARE | share of its channels upstream a river may lose at the edge of a cut before a warning; changes no field | prior |  | none | 0.1 |
| sources.ground.NAME_REACH_M | how near a name must be, m | prior |  | none | 100.0 |
| sources.ground.DITCH_REACH_M | reach of a mapped ditch, m | prior |  | none | 20.0 |
| sources.ground.LINK_REACH_M | reach of a dug river link, m | prior |  | none | 75.0 |
| sources.ground.POOL_WIDTH_M | width that tells a pool from a channel, m | prior |  | none | 15.0 |
| sources.ground.CHANNEL_ASPECT | length over width of a channel | prior |  | none | 20.0 |
| sources.ground.TARN_RELIEF_M | relief around a tarn, m | prior |  | none | 100.0 |
| sources.ground.BEDROCK_RULES | keywords of bedrock | prior | landsim | none | in the code |
| sources.ground.SUPERFICIAL_RULES | keywords of cover | prior | landsim | none | in the code |
| sources.ground.BEDROCK_BASE | base status of each rock | prior | landsim | none | in the code |
| sources.ground.SUPERFICIAL_BASE | base status of each cover | prior | landsim | none | in the code |
| engine.squares.PEATS | peats that are kept apart in a square | prior |  | none | in the code |
| engine.squares.FLOOR | depths that are 0 where there is none | prior |  | none | in the code |
| engine.squares.HANGS | what has a meaning only over such a depth | prior |  | none | in the code |
| engine.gley.CUT | sum of two ranks from which 0.383 of the mineral ground of England and Wales is wet, the published share of gleys | adapted | Gregory et al. 2011, Defra SP1106 sub-project 3, table 2 | source | 1.162 |
| engine.gley.GENTLEST | degrees, the least slope that sheds | prior |  | none | 0.1 |
| engine.gley.KNOTS | steps in which a rank is kept | prior |  | none | 2000 |
| engine.held.WINTER | December to March, the months of the soil surveyors' wetness | prior |  | none | in the code |
| engine.held.QUARTER | a quarter of a normal spread from its middle | prior |  | none | 0.6744897501960817 |
| engine.held.LETS_DOWN | m a day down, quarter, half and three quarters. Quarters of clayey till and Mercia Mudstone guessed from the range; other mudstone, siltstone and coal rock as Mercia Mudstone, a guess; brickearth, head and alluvium guesses | adapted | MacDonald et al. 2012 (till, 13 tests); Klinck et al., W28 (clayey till, Essex, 16 tests); South East Strategic Reservoir appendix 5.2, 2025 (Kimmeridge Clay, 45 boreholes); Hobbs 2002, RR/01/02 (Mercia Mudstone) | source | in the code |
| engine.held.SUBSOIL | m a day, middle of tests 0.3 to 1 m down. Mudstone, coal rock and clays as the Devon clay, a guess | adapted | Lilly 1994, table 4 (fine subsoil on till, lowland Scotland, 94 tests); Armstrong and Garwood 1991, appendix (clay over shale, Devon) | source | in the code |
| engine.held.SPREAD | deviation of the logarithm, from the lowest and highest of 94 tests; the same for every subsoil, a guess | adapted | Lilly 1994, table 4 | source | 1.2017335407903693 |
| engine.held.SHUT | lake clay, marsh clay and peat let down less than any winter's rain | prior |  | none | in the code |
| engine.held.PERCH_DEPTH_M | m, depth of the pan or tight layer: middles 0.35 for pans and 0.30 for tight layers, quarters 0.30 to 0.40 and 0.24 to 0.38 | measured | pits and borings over 200 m (experiments/hill_held.yaml) | source | 0.35 |
| engine.held.PERCH_LEAKS | mm a day let down by each part of the ground: the two ends, 0.2 over till and 1 in podzol, with 5 for ground past holding | adapted | Cuthbert 2010 (tight till, 0.08 to 0.28 mm a day); Dusek & Vogel 2019 (podzol on granite, 0.44 to 0.95), by experiments/hill_speed.yaml | source | in the code |
| engine.held.PERCH_MIDDLE | mm a day, low, middle and high: the leak at which half of flat hill soil is held wet, 0.75 on building squares and 0.82 on squares held back, as spare rain; 1.36 times that in the engine as printed, reading low towards 1.5, so the leak is nearer 1.2 mm a day, and too wet by 0.09 to 0.18 in England and Wales, so a band | measured | the soil map of Scotland at 1:250,000, by experiments/hill_ground.yaml | source | in the code |
| engine.held.PERCH_SPREAD | deviation of the log leak from soil to soil: half of one kind of ground within 2.2 times its middle either way, two in three within a third to three times | measured | the soil map of Scotland at 1:250,000, by experiments/hill_ground.yaml | source | 1.1 |
| engine.held.PERCH_SLOPE | a slope lets go exp(this x tangent) as much, down or sideways, the map cannot tell which: twice at 10 degrees, the fitted range 3 to 5 | measured | the soil map of Scotland at 1:250,000, by experiments/hill_ground.yaml | source | 4.0 |
| sources.ground.LAID_ROCK | classes that a unit named by age may come from | prior |  | none | in the code |
| sources.ground.UNIT_RULES | units of rock by the name and period BGS gives. Lower Devonian slate of the South West falls in with the Old Red Sandstone of Wales | prior |  | none | in the code |
| sources.ground.ROCK_FLOW | m2 a day by unit. Assumed as before for chalk, limestone, other sandstone, mudstone, siltstone, coal, conglomerate and unknown. Clays by the tests of ROCK_RANGE, for the pumped 17.5 of Mercia Mudstone comes from its sandstone bands | adapted | Allen et al. 1997 (Permo-Triassic, 763 sites); Jones et al. 2000 (Millstone Grit, Old Red of Wales, older hard rock, igneous); Graham et al. 2009 (Old Red of Scotland); BGS OR/15/028 (Lewisian 3 tests, Moine 1, Dalradian 1, Torridonian 3) | source | in the code |
| sources.ground.DRIFT_FLOW | m a day, low, middle, high: till 13 sites, glacial gravel 8, raised beach 8. Clayey till: fresh, Shropshire, 17 tests (W29); not told apart, Essex, 16 (W28); weathered, East Anglia, 6 (W28). Lake clay sideways, 6 (W29). River terrace as glacial gravel, clay-with-flints as till; sea clay, alluvium, peat, landslip and brickearth assumed | adapted | MacDonald et al. 2012, table 1, quartiles; blown sand its three sites | source | in the code |
| sources.ground.DRIFT_DOWN | m a day down through banded lake clay, cores, Shropshire: the range given, and its geometric middle. Marsh clay before drainage: Cook and Moorby 1993 p. 67 (from Zuidema 1975) and North Kent, secondhand, and their geometric middle | adapted | Wealthall et al., Environment Agency W29, section 2.3.1 | none | in the code |
| sources.ground.WET_DRIFT_M | m of drift that carry water, where THIN_DRIFT_M has none | prior | experiments/tight_ground.yaml | none | 10.0 |
| sources.ground.THIN_DRIFT_M | m of thin drift that carry water; peat is a guess | prior | BGS London memoir, B06069 (head under 2 m, brickearth under 3 m) | none | in the code |
| sources.ground.ROCK_RANGE | m2 a day, low and high, of clays: conductivity over 8 m of weathered clay, 12 m of Mercia Mudstone | adapted | Dixon et al. 2018 and Chandler et al. 1990 (London Clay); South East Strategic Reservoir report 2025, appendix 5.2 (Kimmeridge Clay 45 boreholes, Gault 10); Hobbs et al. 2002, RR/01/02 (Mercia Mudstone) | source | in the code |
| sources.ground.TIGHT_COVER | covers that drain slowly | prior |  | none | in the code |
| engine.core.SHED_MM | longest single move of water out of loose peat, mm; a numerical step | prior | experiments/peat_speed.yaml | none | 5.0 |
| engine.stream.DEEP_M | m of ground that water spreads through from a stream | prior |  | none | 5.0 |
| engine.stream.SEASON_D | days it spreads for | prior |  | none | 183.0 |
| engine.stream.FAR_M | m, streams further off are not looked for | prior |  | none | 5000 |
| engine.stream.BARE_CHALK_BANKFULL | bankfull over mean flow at <5% bare chalk (7.69, n=111) and >=40% bare chalk (1.95, n=3), build gauges | measured | experiments/bare_chalk_floor.yaml | own | in the code |
| sources.ground.DAMMED | names of how a lake was given back | prior |  | none | in the code |
| sources.ground.SAME_LAKE | share of today's reservoir over which a lake keeps today's outline | prior |  | none | 0.9 |
| sources.ground.LAKE_BOX_M | m round a lake in which its reservoir is looked for whole; changes no result | prior |  | none | 22000.0 |
| sources.ground.LAKE_NEAR_M | m from its point within which a lake is looked for | prior |  | none | 2500.0 |
| cut.MARGIN_M | m of fine ground read about a box | prior | own | none | 1000 |
| cut.STREAMS_MARGIN_M | m of fine ground about a box that names streams: experiments/cell_streams.yaml, does it hang on where the box lies | measured | own | own | 5000 |
| cut.LIFT_M | m, side of the squares on which the lift of wind over hills is worked out | prior |  | none | 200.0 |
| cut.BAND_REACH_M | m more on either side when a box is cut in bands; checked against the rivers, so changes no result | prior |  | none | 100000.0 |
| cut.REGIONS | which sources a box in Britain, or elsewhere, is cut from if not told | prior | own | none | in the code |
| split.MARGIN_PX | pixels of margin round a square of terrain; changes no result | prior |  | none | 40 |
| split.GROUP_PX | pixels, basins that drain out within one such square go together; changes no result | prior |  | none | 4096 |
| grid.YEAR_S | s in a year, for flow | published | the Gregorian year, 365.2425 days | standard | 31556952.0 |
| grid.YEAR_DAYS | days in a year, for rates by the day; 0.002 % from the other, and each stays where results rest on it | published | the Julian year | standard | 365.25 |
| history.nation.BLOCK | squares a process takes at once; changes no result | prior |  | none | 500 |
