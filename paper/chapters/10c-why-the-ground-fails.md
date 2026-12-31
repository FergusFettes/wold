<!-- supplement-only -->

### 10.5 Why the checks of water, soil and gusts fail

**Water in the ground (2.4, 4.1).** wold has one water table for each square kilometre, drained by its stream. In chalk and sandstone the real water table lies deep under hills and varies with the rock. In clay country, rain stands on watertight subsoil far above any water table. wold has neither. So it says less about wells than the plain guess of "deep", and finds none of 41 gleyed soils. Two repairs were tried and are off: a water table that depends on the rock, and water held on top of the subsoil (chapter 13). *Do not use wold for how wet a clay soil is, or for how deep the water stands in a well.*

**Where peat is today (2.2).** The rule takes peat from the geology map, which shows only thick peat. What it calls peat is correct five times in six, but it misses two squares in three. Hill peat is missed most. On the development set about three fifths of the ground it misses has peat thinner than 0.4 to 0.5 m or none at all, mostly mineral soil under a peaty top. That estimate depends on Scotland's soil map and, for England, on probes in only 13 squares (`experiments/peat_missed.yaml`). A rule based on rain and slope finds 60 % and is wrong a third of the time, so it stays off. *Do not assume that hill ground without mapped peat is dry.*

**Soil (4.2, 4.5a).** Texture is a single name for a whole square kilometre. Most British topsoils in the check are sandy, so always saying "sandy" wins. The rooting rule uses whichever is smallest of three depths: those allowed by the kind of tree, by the soil and by the summer water table. It did well on the trees it was made on. On others it did no better than the kind of tree alone. The likely reason is that soil depth is itself a guess.

**Gusts on low ground (5.4).** An old figure puts three stations 10 to 13 % above the model. At 22 development stations the model was on average 1.7 % low for the 50-year gust using measured winds, or 7.4 % low including estimated winds (`experiments/low_gusts.yaml`). Hills do better (5.5). A tenth more wind changes the years between damaging storms three- to fivefold.

**The same answer every time (0.2)** passes for the part that was tested: places run alone, in a batch and in pieces. Rivers calculated for one box have not been compared with the national run.

**Where several failures meet.** wold is least to be trusted on ground without mapped peat, on clay, in the hills, or beside a stream that rises and falls quickly.

<!-- end-supplement-only -->
