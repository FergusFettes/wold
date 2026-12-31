# wold scorecards: the full set

Draft 3, with the comments of wold, weald, wights and palimpsest, 23 December 2026. This is the long-term list. Most of it is not being worked on yet.

## How it is laid out

Cards are by subject, because rivers and soil serve everyone and should be scored once. Each check is tagged with who needs it, so the same command can print your four tiers:

- **G** basic geology · **P** plants · **A** animals · **C** people and trade

**When:** *now*, *next*, *later*. **State:** PASS, PART, FAIL, UNTESTED (exists, never compared), NONE (not built). "landsim" means the result is the old simulator's.
Pass marks in *italics* are proposals. (?) means access and licence are not yet checked.

**Two modes, one engine**

| Mode | Starts from | Used for |
|---|---|---|
| **Maps** | today's terrain, soils, peat, rivers and lakes | present-day work; nearly everything so far |
| **History** | bare ground after the ice, 11,700 years ago | growing peat, soil, lakes and coast |

**The maps mode is the final exam for the history mode:** run forward to today, history should arrive at the peat, soils and coast on the maps. It may never read those maps on the way.

## Levels of detail

**Speed is not a score.** Each level reports time, memory and its error on every card, side by side. Nobody has to make a level faster, and no rule is dropped to save time.

| Level | For | Judged by |
|---|---|---|
| **Quick** | the viewer, first looks, many tries | how far it drifts from Full, card by card |
| **Standard** | everyday results | the cards |
| **Full** | questions that need it, however slow | the cards; the other two are checked against it |

- A question names the cheapest level that has been shown to answer it. If none has, it runs at Full.
- If Quick and Full disagree on a check, that check is marked "needs Full". That is a finding, not a fault.
- A rule belongs to a level because of what it adds, with the evidence written down.
- The levels are per subject: rivers can run at Full while soil runs at Quick.

## Card 0. The machine

| # | Check | Pass mark | State | When |
|---|---|---|---|---|
| 0.1 | No water, soil bases or sediment goes missing | to rounding | PASS for water and bases | now |
| 0.2 | Same run gives the same answer, alone, in a batch or cut in pieces; a river cut from a box carries the same flow as in the national run | exact | PASS, rivers not yet tested | now |
| 0.3 | Smaller cells or shorter steps do not change the answer | *under 5 % on each card's main number* | PART: time steps, and the water of two boxes at 100 m, 250 m and 1 km | next |
| 0.4 | Every number has a source or is marked as assumed; share measured, published and assumed is reported | all | PASS, though more than half are assumed | now |
| 0.5 | Licence follows from the data used | all | PASS | now |
| 0.6 | One command prints every card, with what got better or worse | exists | NONE | now |
| 0.7 | What each level of detail costs and what it gets wrong | *none: reported, never passed or failed* | PART: the table below. Cell size on two boxes only; no level tried card by card | now |

### 0.7 What each setting costs, and what it gets wrong

Costs are for all Britain at 1 km, 239,521 squares, one thread of a laptop under load. "Off by" is against the finest setting tried.

| Setting | Tried | Cost | Off by | Can it go coarse? | From |
|---|---|---|---|---|---|
| Steps in a month, for the water of present-day ground (`--water-steps`) | 1, 2, 4, 10, 20 | 1.6, 2.2, 3.3, –, 11.6 s a year | Summer water at nine places in ten: 0.78, 0.21, 0.11 m for 1, 2 and 4 steps; drought index 0.055, 0.03, 0.013 | Yes, to 4 with the month's mean level, the default under trees. One step is wrong on ground that holds water: weald's fen at Wicken then holds 11 % alder for 37 | `experiments/month_steps.yaml` |
| Steps in a month, for growing peat, the level read as the month's mean | 3, 5, 10, 20, 80 | 2.8, 3.8, 5.7, 8.9, 29 s for 100 squares and 11,700 years | Depth at the middle bog against 80: 24, 12, 4, 0.6 % too thin; at nine bogs in ten 70, 48, 16, 5 %. Where bogs lie: 96.5, 97.0, 99.5 % alike, all at 20 | To 10 for a quick look; 20 otherwise | `experiments/peat_speed.yaml` |
| The same, the level read as the step begins (the first national run) | 20 | as above | 12 % too thin in the middle, 28 % at nine in ten | No: use the mean | same |
| One step a month on ground where nothing holds water up, for growing peat | 1, 20 | a quarter less time | None: bogs and depths the same on 300 squares | Yes | same |
| How often the ground is moved, for peat | 10 years, 100 years | a quarter of the time at 100 | With 20 years of water a century: 99.4 % of squares alike, nine depths in ten within 6 % | Yes | same |
| Years of water worked a century, for peat | 5, 10, 20, 30, 100 | in proportion | Bogs 4 to 5 points too many at 5, 1 to 2 at 10, under 0.5 at 20 | Yes, to 20 | same |
| Size of a cell, for water | 100 m, 250 m, 1 km | 100, 16 and 1 times the cells | Evaporation and flow within 5 mm a year; floodplain water within 0.08 m | Yes, for the year's water. Not tried for peat, bogs or trees | `experiments/cell_size.yaml` |
| A whole peat run, bogs and fens, all Britain, 11,700 years at 1 km | 20 sampled years a century, 20 steps with the mean level, one evaporation | 34 minutes on 14 threads of the shared box | Its settings' errors are those above | This is the standard run | `experiments/peat_nation.yaml` |
| Climate through time | 1 snapshot in 1,000 years, joined by straight lines | 2 s, then 0.04 s an age | No finer one to hold it against | untested | `src/wold/history/climate.py` |
| Years between meetings of trees and water (`wold.exchange`) | 1, 10 | the country's water 1 s a year on every thread of a laptop, with its weather 1.2 s | Fields alike once crowns are alike. With trees: weald's test, to come | untested | `tests/test_exchange.py` |
| Size of a pixel, for choke points | 50, 100, 250 m | | see check 6.11 | see check 6.11 | `checks/c6_11_pixel_size.py` |


Three sets have names, in `wold.settings`; any one axis may be set apart.

| Set | Cell | Water steps a month | Peat steps a month | Slow ground moved | Years worked for each move | Trees and water meet |
|---|---|---|---|---|---|---|
| quick | 1 km | 1 | 10 | each 100 years | 10 | each 10 years, untested |
| standard | 1 km | 4 | 20 | each 100 years | 20 | each year |
| full | 250 m | 20 | 80 | each 10 years | 10 | each year |

## Card 1. Ground

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 1.1 | Heights, without weirs, banks, quarries and trees | G P A C | England's open lidar at 2 m, 250 squares of 1 km | *9 low pixels in 10 within 1 m* | PASS: 0.94 on the test half, 0.91 on build | now |
| 1.2 | Slope and roughness at 50 m, and how much is lost at 250 m and 1 km | P A C | the same lidar | *mean slope at 50 m within a tenth on every kind of ground; report the loss* | FAIL: low ground 1.17 times too steep on test, 1.21 on build | now |
| 1.3 | Habitat areas: bank, floodplain, slopes | P A | river sediments on the geology map; flood zones only as a comparison, being modelled | *area within a quarter* | UNTESTED; the floodplain rule gives the Trent a 15 m flood | next |
| 1.4 | Rock and loose cover under the soil | G P C | borehole logs (?) | *right class 4 in 5* | UNTESTED | later |
| 1.5 | Landslips, scree and gullies | G A C | mapped landslides (?) | *better than slope alone* | NONE | later |
| 1.6 | Level of the river beside the ground | P A C | the same lidar | *middle river pixel within 0.5 m, what lidar at 50 m gives* | FAIL: 0.78 m on test, 0.76 on build; without our bank rule 1.23. Evening the terrain along the river helps on build, and the next habitat store does it | now |

## Card 2. Still water and wet ground

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 2.1 | Open bog water level | G P | six British bogs, all now used | mean within 0.10 m, yearly low within 0.15 m | PASS, no test left: a new rule needs new bogs | now |
| 2.2 | Which ground is bog or fen | G P A | England Peat Map, outside landsim's holdout, for scoring only | *finds 80 %, 70 % right* | FAIL: finds 32 %, 83 % right. With the hill-peat rule (off) 60 and 68 %. Best those layers gave on build: 66 and 66. landsim's run: 59 and 46. Yardstick: the same amount of the wettest land, 65 and 50. **FAIL, no better than the rain; beats landsim at equal ground: peat grown over 11,700 years, one look at the test squares (`experiments/peat_nation.yaml`): finds 71 %, right 46; as many of the wettest squares 73 and 47, a tie; landsim 63 and 42, at equal ground 4.5 points less often right than wold and 6.2 less than the wettest. Taking the wettest squares places today's bogs as well as 11,700 years of peat on wold's water. What the history adds is depth, age and spread, and each needs its own evidence. The test squares are spent for history.** The maps differ: Wales draws deep peat only, England any peaty soil. Fen off peat, against England's Priority Habitats: earlier figures by 1 km square (10, 26 and 40 % kept wet) are void, as the same wet land spread evenly over all squares does better. By 50 m pixel, build squares, as times better than wet land dealt at random, and the lowest ground of the same area: default 4.9 and 3.9 on 0.8 % of land; hill peat 6.6 and 3.9; held floodplain 3.0 and 3.2, so no better than low ground; all rules together 4.2 and 3.1, holding 27 % of the fens on 6.5 % of land. Seepage lowers it to 3.3 and is dropped (experiments/seepage.yaml) | next |
| 2.3 | Fen water level, and where its water comes from | P | Wicken, Chippenham | *summer and winter level within 0.15 m* | FAIL in winter. Wicken, foretold, then read once: April 2010 to March 2011 summer 0.53 m against 0.48, winter 0.44 against 0.11. The soil must fill before any rain passes to the water, so the autumn rise is late; rain running past by cracks and roots is the candidate, and needs a measured share (experiments/fen_autumn.yaml). Without the rule grass drinks it down to 1.9 m. Wicken is spent (experiments/wicken.yaml). Hunworth's floodplain, read once with options that are off: summers 0.55 m against 0.33, winters 0.18 against 0.06; marks met, but not proof of the flood rule (experiments/hunworth.yaml) | next |
| 2.4 | Water table elsewhere: how deep in summer, and how far it swings in a year | P C | Environment Agency boreholes, 330 test wells, likely pumped ones left out | summer table under 1 m, 1 to 3 m or deeper: right more often than always saying the commonest; middle yearly swing of each rock within a factor of 1.5 | FAIL: 73 % right against 75 % for always saying deep, and swings a quarter to three quarters of those measured. A table by rock, an option, puts the swing within the mark on four rocks of five but the class falls to 68 %. Wet ground is mostly missed, 7 of 23 wells, and wells are dug where water is deep, so it needs other data. Old mark, swing within 1.5 at 2 wells in 3: 13 %, 30 % by rock, where neighbouring wells agree at 37 %. Test looked at four times, the last only to mend the check, which had measured from another network's streams | now |
| 2.5 | Peat depth, from maps | G P C | England's field survey of depth, 26 test squares of 10 km | *proposed: middle error under a factor of 2, and under that of one depth for all.* The old mark, 0.5 m, asks nothing, as most probed peat is thin | PASS, by a little: a factor of 1.65 (one depth 1.79; two probes near each other 1.73). Low ground, where peat is deep, 2.5 | done |
| 2.6 | Lakes: outline, depth, level by season | G A C | lake surveys (?) | *volume within a factor of 1.5* | copied from maps, UNTESTED | later |
| 2.7 | Springs and summer drinking water | A C | mapped springs, perennial streams | *9 in 10 mapped streams run* | NONE | later |
| 2.8 | Soft ground: where a hoof, foot or cart sinks | A C | to find | to set | NONE | next |
| 2.9 | Water left standing after rain on clay | P A C | to find | to set | NONE | later |

Until 2.4 passes, treat any result that rests on wet ground, or on summer drought eased by ground water, away from bogs as shaky.

## Card 3. Rivers

On wold's own 50 m routing, with landsim's rules for depth, speed, fords and boats. Scored once, used by every other card. Output: rivers as linked lines with flow, width, depth and speed by month.

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 3.1 | Yearly flow | G P A C | 458 gauges | 95 % within a factor of 2 | PASS on both: 95.4 % of build and 96.4 % of test gauges within a factor of 2 (kept results since 25 December). Before, build was a hair short, 94.9 % | now |
| 3.2 | Winter against summer | P A C | same gauges | *ratio within 1.3* | PASS: 1.22 on build, 1.19 on test in the middle, 79 and 82 % within 1.5. Each month is 0.12 of the mean flow out on build and 0.11 on test (the last by `experiments/river_recorded.yaml`). The same on the 169 build rivers not below towns: 1.18, 87 % within 1.5, months 0.11; 26 left out. Under 800 mm of rain months are 0.30 out on 30 build rivers, 0.17 on the 12 of them not below towns. The mark stays on all rivers (`experiments/without_towns.yaml`). The test gauges had been read before. Flashy rivers come out too even and ground-fed ones too uneven: four kinds of rock do not tell them apart | now |
| 3.3 | Width | P A C | River Habitat Survey, half kept back. The survey says its dimensions are context for habitat surveys and should not be used for other purposes | *70 % within a factor of 1.5* | FAIL: 65 % on build, 63 on test within a factor of 1.5 | now |
| 3.4 | Summer depth. One cross-section a site, scored by where it was measured. Winter depth has no data | A C | same survey, same split as 3.3. The survey says its dimensions are context for habitat surveys and should not be used for other purposes | *50 % within a factor of 1.5, and better than one line in drained area (40 %)* (was 70 %; set after the first score of 32 %). Two surveys of one site agree at 63 %, from 27 sites | FAIL: 43 % on build, 45 on test | now |
| 3.5 | Speed | A C | gaugings of flow and area (?) | *70 % within a factor of 1.5* | landsim looks too fast on the lower Trent and Ouse | next |
| 3.6 | Bank height | P A | same survey | 70 % within a factor of 2 | PASS, 70 to 89 % | now |
| 3.7 | Flood days and season | P A C | 230 English gauges, daily flows; the bank at the flood passed in two years of three | days a year beat one number's middle error by a fifth; winter share within 0.1 | FAIL: a rule from chalk and the river's seasons does no better than one number, 1.51 times out against 1.48. Its chalk term came from nine rivers in one corner, and failed on twenty elsewhere. Rivers stand over their banks 2.4 days a year, nine tenths of it in October to March; the 2.2 days wold gives every floodplain is right within 2 at 76 % of rivers, the 10 it gave before at 9 %. It cannot see how often banks are topped, set by definition, nor how far or how deep the water spreads | now |
| 3.8 | River bed: gravel, sand, mud, rock | A C | River Habitat Survey spot checks (another file, to fetch) | *right class 2 in 3* | NONE | next |
| 3.9 | Rivers as they were before weirs, cuts and drains | G A C | old maps, medieval river heads | see 6.6 | PART: weirs flattened, drains not | next |
| 3.10 | Tidal reach | P C | recorded limits (?) | *within 5 km* | UNTESTED | later |
| 3.11 | Ice, and rivers that dry up | A C | station and gauge records (?) | *days within a quarter* | NONE | later |
| 3.12 | Wandering channels, cut-offs, islands | G P | old maps against new (?) | *movement a year within a factor of 2* | NONE | later |
| 3.13 | Rivers in the right place, joined in the right order | G A C | mapped natural rivers | *95 % of length within 100 m, both ways, above 10 km² drained* | PASS: 96.4 %; 98.1 % of rivers join the right next one. It tests snapping only, as mapped rivers steer the routing | now |
| 3.15 | Rivers run the way the map says | G A C | the arrows of OS Open Rivers | *under 0.5 % of length against its arrow, of all and of rivers over 10 m3/s, leaving out arrows that lead nowhere* (left out after the first score of this network, 0.58 % with them) | PASS: 0.23 %, and 0.05 % of large rivers; 0.58 % with every arrow counted. Ten dead ends drawn at random all point uphill, by 3 to 37 m, to a spot no arrow leaves. Before the arrows steered the routing 1.2 and 2.9 % of all and of large | now |
| 3.14 | Low flow against high within a season: movers wait for a low day | A C | gauge flow records | *ratio within 1.5* | NONE | next |

## Card 4. Soil

Shared with weald: wold owns the ground, weald sends litter and says how deep each tree would root.

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 4.1 | Depth to rock, and to a hard or gleyed layer, as two numbers. The third limit, summer water, is 2.4 | G P C | national soil profiles (?), BGS soil depth layer | *2 in 3 within a factor of 1.5* | FAIL. Against 2,531 pits of the National Soil Inventory (build), wold's winter water tells gleyed soil from other no better than luck, 0.51 (`experiments/pits_gley.yaml`). On a class check, 1,446 sites: deep 0.86 right and peat 0.88 on test, gleyed 0: wold has no gleyed layer, the second commonest class. Clay and clay loam off bare lime, the best of four rules, finds 0.54 of the gleyed and leaves 0.77 of the others alone on build: short of the mark there, so no layer is built and no rule has met the test (experiments/gleyed.yaml) | now |
| 4.2 | Stones and texture | P C | profiles (?) | *right class 2 in 3* | FAIL: coarse 0.84, medium 0.42, fine 0.35 right on test, 0.74 in all, with the texture the soil map names. The lookup from rock had 0.35, 0.17, 0.31 and 0.33. Always saying coarse gives 0.79, as four in five measured topsoils are sandy. Every texture holds the same water, so trees do not feel this yet (4.3). No stones and no gleyed layer yet | next |
| 4.3 | Water it holds | P | profiles under old woods (?) | *within a quarter* | PART: every soil holds 150 mm a metre. On 20 measured profiles (Britain, Netherlands, Germany, France, Sweden; build half) that is 40 mm out in the middle, five rules by texture, American, British and European, 44 to 60, so texture is not used. The measured middle is 160. Test half unread; no forest soils | next |
| 4.4 | Moisture through the year | P | 43 COSMOS-UK stations | *0.9 for the yearly cycle, 0.7 between summers* | PASS: 0.94 and 0.75 | now |
| 4.5a | Rooting depth: the least of what the species does, the soil and the summer water | P | measured roots on shallow and wet soils (?) | *half within a factor of 1.5, and 10 points above the species median alone* (was 2 in 3, changed after the first result: 0.39 on test against 0.37) | FAIL: 0.39 on test, 0.37 for species alone; same-place ceiling 0.65 | now |
| 4.5b | Uprooting: force per weight of stem, by species and soil | P | mapped storm damage, 1987 or later (?) | *better than gust alone* | UNTESTED; only 4 broadleaves measured | next |
| 4.6 | Acidity | P C | 14-species trial, lowland heath | *within 0.5 pH* | PART: lowland sand 1 to 2 too high | next |
| 4.7 | Nitrogen and phosphorus | P A C | few field measurements | none possible yet | mostly guesses | later |
| 4.8 | Carbon and humus | G P C | national soil survey (?) | *within a third* | NONE | later |
| 4.9 | Water lost by a forested catchment, and by an open one, each on its own, with weald's real leaves | P C | Balquhidder, Plynlimon, others | *each within 100 mm* | FAIL: Balquhidder's forest 271 mm too much, its moor 71 too little (passes) | next |

## Card 5. Weather and storms

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 5.1 | Month by month, and year to year | P A | station records | *spread between years within a tenth* | PART: built from records. Year to year PASS with the Met Office's own grid for rain, the default from 2026-12-23: 0.97 and 0.99 of a gauge's spread at 7 test stations; 0.80 and 0.87 without | next |
| 5.2 | Runs of dry or cold years | P A | Central England Temperature and England and Wales rain, 1766 on | *five-year clumping and three-year runs within the middle nine tenths of wold's* (was 'as common as measured') | PASS: years are dealt in runs of five. Dry summers and winters are no more clumped than chance; cold years are. The driest 18, 24 and 36 months match. Droughts of one region are hidden in this record, and years worse than the record still never come | now |
| 5.3 | Hills: warmth, rain, frost | P A | MIDAS stations | *within 0.5 °C* | PART, on build: warmth within 0.5 °C at 24 of 26 stations over 200 m, rain within 10 % at all 45. Not an independent test, as the stations helped to draw the grid wold uses. The two misses stand 134 m over and 87 m under their square, which has one warmth. Frost: none in wold (`experiments/hill_climate.yaml`) | next |
| 5.4 | Strongest gust, lowland | P C | station yearly gusts | *1-in-10 and 1-in-50 within 10 %* | PART, on a branch | now |
| 5.5 | Strongest gust, hills | P C | German hills; MIDAS | *typical error under 12 %, mean within 5 %* | PART: a new rule using each hill's shape passes on 14 German hills held back (average error 0, typical 11 %). On the 4 British build hills with whole winters it FAILS: error 0.166, 11 % too calm, 14 % at Lowther Hill (`experiments/british_hills.yaml`). Too few to choose a rule by; the test hills are unopened | next |
| 5.6 | Size and track of storms | P | storm catalogue | *area hit within a third* | NONE | later |
| 5.7 | Snow: depth and days lying | P A C | station records (?) | *days within a quarter* | FAIL on build, 22 squares of 100 km, days only: 0.25 of the grid's days under 200 m, 0.50 to 400 m, 1.46 above. The rule sees a month's mean and not its cold spells. With drawn days, and less rain on the cold ones as MIDAS measures (`Engine(snow="drawn_days")`, off: the coldest rivers get worse), 0.90, 1.19 and 1.91: good to 400 m, too many above | next |
| 5.8 | Shelter in valleys, and frost hollows | P A | German valley stations; frost (?) | *as 5.5* | valleys 1 to 15 % too windy; frost NONE | next |

## Card 6. Moving through it

Shared with wights, and later with a people package.

| Who | Owns | Is scored on |
|---|---|---|
| **wold** | the ground: slope, river depth and speed, soft ground, snow; and the tool that finds choke points | 6.1, 6.8, 6.11, 6.12: right about the place, whoever is moving |
| **wights** | the animal: what each kind of ground costs it, when it swims, why it sets out, how herds use paths | 6.4, and 6.2 for deer |
| **people package** (later; wights stands in with a simple walker) | walkers, carts, boats, trade | 6.3, 6.5, 6.6, 6.7, 6.9, 6.10, and 6.2 for people |

A failure must be traceable: run the check with measured river depths in place of wold's. If it then passes, the ground was wrong; if not, the mover was.

The question is where movement piles up, not only where it is possible. Someone can climb over a Scottish mountain; nearly everyone goes round.

**The machinery**
1. **wold describes the ground** at 50 m: slope in each direction, river depth and speed by season, soft ground, snow. weald adds how thick the plants are.
2. **The mover brings its own costs.** wights has a table for deer; a people package has one for walkers, carts and boats. wold knows none of them.
3. **One tool sends many movers between many places**, under three rules: everyone takes the cheapest way; they spread out by chance; and something between, with one dial. Cheapest-way alone overstates choke points and pure chance hides them.
4. **It returns three things**, with mover, season, rule and start points named: a traffic map; a ranked list of gates (passes, fords, gaps, narrows) by how much longer journeys get when one is shut; and one number for how unequal traffic is, the share carried by the busiest 1 % of ground.

**The trap:** averaging hides passes. A gap 200 m wide vanishes at 1 km, so every result is run at 50, 100 and 250 m and must hold.

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 6.1 | Finds known passes | A C | names such as *bealach*, *hause*, *pass*, *gap* in OS Open Names | *3 times better than random saddles* | NONE | now |
| 6.2 | How unequal traffic is | A C | deer tracks (?), path counts (?) | *busiest 1 % carries the measured share, within a third* | NONE | next |
| 6.3 | Old ways through hills | C | drove roads, Roman and military roads (?) | *half within 1 km, against random routes* | NONE | next |
| 6.4 | Deer crossings and corridors | A | 294 tracked red deer, Norway; Scottish road collisions | *better than distance alone* | NONE: deer jump in straight lines today | next |
| 6.5 | Fords, one best crossing per reach | A C | 1,114 *ford* and *rhyd* names | *finds more than random crossings do* | landsim FAIL: weak signal | now |
| 6.6 | How far up each boat gets | C | 57 medieval river heads | *70 % within 10 km*; may need 3.9 first | landsim FAIL: 47 %; 70 to 195 km short on the Thames, Severn and Trent | next |
| 6.7 | Where cargo changes boats | C | London, Glasgow, York, Bawtry, *and 20 more ports* | *3 in 4 within 5 km* | landsim: 2 of 4 | next |
| 6.8 | Portages between rivers | C | *tarbert* names (?) | *better than random necks* | NONE | later |
| 6.9 | Bridging points | C | medieval bridges (?) | *better than random* | NONE | later |
| 6.10 | Harbours and landing beaches | C | recorded ports (?) | *2 in 3 found* | NONE | later |
| 6.11 | Holds at 50, 100 and 250 m | A C | itself | *15 of the top 20 gates on the same stretch: half the shorter one within 250 m of the other* | FAIL: 13 of 20 at 100 m, 11 at 250 m; luck gives 0.5 | now |
| 6.12 | Holds when the box doubles | A C | itself | *15 of the top 20 on the same stretch; report the margin needed* | FAIL: 9 of 20. With 10 km of land counted round the box, 14, one short; luck gives 0.7. Gate maps count 10 km round them | now |

## Card 7. Living off it

wold says what the ground offers. A people package decides what to do with it.

| # | Check | For | Against | Pass mark | State | When |
|---|---|---|---|---|---|---|
| 7.1 | Farm land | C | Agricultural Land Classification | *right grade or one off, 4 in 5* | NONE | later |
| 7.2 | Water power | C | Domesday mills (?) | *better than random streams* | NONE | later |
| 7.3 | Safe, dry ground to build on, near water | C | old village sites (?) | *better than random* | NONE | later |
| 7.4 | Wells: depth to water | C | boreholes (?) | see 2.4 | NONE | later |
| 7.5 | Stone, clay, flint, salt, coal, ores | C | mines and quarries (?) | *3 in 4 on the right rock* | NONE | later |
| 7.6 | What people do back: drains, ploughing, erosion, silt | G P C | dated floodplain silts (?) | to set | NONE | later |

## Card 8. Deep history

Nothing here is being worked on. It is listed so today's choices do not shut it out.

| # | Check | For | Against | Pass mark | State |
|---|---|---|---|---|---|
| 8.1 | Starting land surface | G | itself: today's deposits taken off | no pits or steps left | landsim built it |
| 8.2 | Sea level and rebound | G C | dated sea-level points, **never tuned on** | *70 % of marine, 90 % of land points* | landsim PART: 48 % and 94 % |
| 8.3 | When Britain became an island | G A C | dated evidence | *in the published range* | landsim has it, reported only |
| 8.4 | Where peat forms | G P | national peat maps | 80 % found, 70 % right | landsim PASS: 82 % and 72 %; wold on 400 build squares, bogs only, climate in thousand-year snapshots: finds 87 %, 40 % right, where as many of the rainiest squares find 80 and 37. FAIL |
| 8.5 | When peat began | G P | dated peat bases | median within 500 years | landsim FAIL: about 3,800 years early; wold on 43 build dates, climate in thousand-year snapshots: 5,400 years early, 4,400 against each place's oldest. FAIL |
| 8.6 | How fast peat grew, and how deep it got | G P | dated peat cores (?), 2.5 | *middle error under 0.5 m* | UNTESTED |
| 8.7 | Lakes that lasted, and lakes that filled in | G A | big lakes; seven dated ancient lakes | *5 of 6; 4 of 7* | landsim FAIL: 0 of 6, 0 of 7. A fix giving 5 of 6 waits |
| 8.8 | The Fens: sea, silt and peat in turn | G P C | mapped silt and peat | to set | landsim FAIL: the silt Fens stay under the sea |
| 8.9 | Soil forming and leaching | G P | dated buried soils (?) | to set | NONE |
| 8.10 | Rivers cutting, filling and moving | G A C | river sediments, dated terraces (?) | to set | NONE |
| 8.11 | Storminess over time | P | Outer Hebrides bog sand | right order of stormy periods | designed |
| 8.12 | **Arrives at today** | G P A C | cards 1 to 5 in maps mode | *error at most 1.5 times that of maps mode* | NONE |

**What maps mode must not shut out:** soil and peat depth must be able to change during a run; rivers must be able to be worked out again when the ground moves; climate and sea level come in by year; nothing may assume the present coast.

## Rules

- A known failure stays on its card.
- **Data is split 45 / 45 / 10**, by whole places (catchments, regions, animals), fixed before any value is read:
  - *build* 45 %: look, fit, plot, as often as you like;
  - *test* 45 %: scored on every run, never fitted to, never browsed value by value. The number of looks is counted and printed;
  - *sealed* 10 %: opened only for a release or a claim we publish. The result is kept whatever it says.
- Under about 30 places, 10 % is too few to mean anything: split half build, half test, seal nothing, and say so. Sets already split another way stay as they are.
- Never tune to a test. Never tune at all to the sea-level points, landsim's peat-map holdout or Ireland.
- "Better than random" is worked out with a random set of the same kind: random saddles, not random ground.
- Landsim's tests move to wold with the code they belong to.

## Tests left in wold's own cards

What could still judge a new rule fairly. "Shut" data is not opened before a rule and a forecast are committed.

| # | Still unread | Used up |
|---|---|---|
| 2.1 | none | six British bogs |
| 2.2 | Priority Habitats of Natural England: test half not fetched, sealed never | peat map, test squares |
| 2.3 | floodplain meadows only: Yarnton Mead | Wicken, Chippenham, Hunworth |
| 2.4 | sealed wells, for a release | test wells |
| 2.5 | sealed squares, for a release | test squares, once |
| 4.1 | gleyed soil: 41 test sites, no rule tried on them | rock and peat classes |
| 4.2 | sealed profiles, for a release | test profiles, once for each of two rules |
| 4.3 | 19 test profiles of water held | build half, five rules |
| 5.2 | 22 of 37 old weather stations | 15 stations, five districts, long records |
| 5.5 | Cairn Gorm's summit, kept for the final British check | German hills and coasts |
