## 4. The maps

### 4.1 Input data

**Sources for Britain:**

| Input | Source |
|---|---|
| terrain | OS Terrain 50, 50 m |
| water, rivers, names of water | OS VectorMap District, Open Rivers, Open Names; HydroLAKES |
| rock and its cover | BGS Geology 625k |
| average climate, 1981 to 2010 | HadUK-Grid 1 km; CHELSA 2.1 where it has none, and for sunshine |
| year-to-year departures of rain, 1950 to 2025 (76 years) | HadUK-Grid monthly, 5 km |
| year-to-year departures of warmth and evaporation, the same years | TerraClimate, about 4 km |

Every raw file is checked against a recorded sha256. `wold sources` lists versions and licences.

**Windows.** Each place was cut in a 21 km window with one more kilometre around it. A river that rises outside its window comes out too small. At two of the twelve places the window alone would do this: Newark, where it holds 344 of the Trent's 7,914 km², and Glen Affric. Their cuts take in the rivers' upstream land as well (`experiments/cut_rivers.sh`, `experiments/cut_off.py`). In Britain, `wold cut` warns when a mapped river loses more than a tenth of its upstream channels.

### 4.2 Rivers and runoff

**Yearly runoff** sizes channels and slope wetness. The engine has its own water balance and does not use it.

$$Q = P - \frac{P}{\left(1 + (P/PET)^{2}\right)^{1/2}}$$

$P$ and $PET$ are yearly rain and potential evaporation, mm (Turc 1954; Pike 1964).

**Potential evaporation** follows Thornthwaite (1948), because ForClim's drought tolerances assume it:

$$PET_m = 16 \left(\frac{10\,T_m}{I}\right)^{a} \frac{L_m}{12}\frac{d_m}{30}, \qquad I = \sum_m \left(\frac{T_m}{5}\right)^{1.514}$$

$T_m$ is the month's mean temperature (°C, not below 0), $L_m$ day length in hours, $d_m$ days in the month, and $a$ a cubic in $I$. It knows nothing of wind, humidity or sunshine.

**A river's months.** The engine gives each square's runoff month by month in an average year, scaled to the yearly sum above. A share of it waits in the ground, 1.00 on chalk, 0.86 on limestone, 0.90 on sand and sandstone and 0.77 elsewhere, in a store that empties over 97 days. Shares and days are fitted to winter over summer flow at 195 gauges (`experiments/autumn_rise.py`). On gauges held back the middle river is 1.21 times out in winter over summer, each month 0.24 of the mean flow out, and the year runs 0.68 months late. Yearly flow is within a factor of 2 at 96 % and within a tenth at 36 % of them. The engine's own yearly runoff differs from the formula's; every cut prints by how much.

**Flow directions** come from the terrain with mapped rivers lowered by 30 m (prior), for routing only. This keeps rivers on flat land in their beds, but does not say which way they run there. So in Great Britain rivers run by the arrows of OS Open Rivers. A mapped river's level rises from the open sea along them. To cross an arrow costs as much as 1,000 km of river, so water does so only where it has no other way out. A canal counts ten times its length. Where the map breaks a river off, it goes on to the nearest within 500 m that reaches the sea. Each river pixel then leads to the next of its own river, and one that two rivers share belongs to the larger, so a ditch beside a river or an aqueduct over it takes nothing from it (`experiments/river_arrows.yaml`).

**The level of a river** is the median ground of its pixels up to 250 m up and as far down it (prior), for one pixel of a narrow river may hold a bank, a bridge or a slope. On 125 squares of lidar the middle river pixel then misses by 0.63 m, against 0.76 m from its own ground.

**Channels** begin where 1 km² drains to a point, or 16 km² on bare chalk. The first is a prior. The second is the median for natural river heads on chalk in OS Open Rivers.

**Channel width** (m), after Hey and Thorne (1986):

$$W = 3.33\,\sqrt{5\,\bar q}$$

$\bar q$ is mean flow, m³/s. The factor 5, bankfull over mean flow, is a prior. The width constant sits midway between grassy (4.33) and wooded (2.34) banks.

### 4.3 Habitats

**Rules, in the order they win:** steep ground is 30° or more. Floodplain is ground a flood reaches. The rest goes by height over its stream: valley floor under 2 m, lower slope under 10 m, middle slope under 40 m, upper slope above. All limits are priors; the bands follow an idea of Swenson et al. (2019).

**Floodplain.** Ground is flooded if it stands no higher over its river than

$$h = A^{0.3}$$

with $A$ the drained area in km², for rivers draining 10 km² or more. Nardi et al. (2019, eq. 1) say only that $h$ is *in proportion to* $A^{0.3}$. They give no coefficient. We use 1, a prior. **It gives a 15 m flood for the Trent at Newark** (`GAP 3`).

**Riverbank.** A strip as wide as the channel on each side, at least 5 m and at most 30 m (priors). A strip narrower than a pixel keeps its true area. Mapped water over 200 m wide counts as a lake or estuary and has no bank.

**Water before people.** All experiments use the option `natural`. It removes canals, drains, reservoirs and pits by name, form or straightness, with eight assumed limits. It cannot restore what was there before.

**Conditions fixed by habitat.** Flood days and scour are single values:

| Habitat | Flood days a year | Scour, chance a year | Basis |
|---|---|---|---|
| riverbank | 2 | 0.003 | see below |
| floodplain | 2.2 | 0.002 | days measured, see below; scour prior |
| steep | 0 | 0.005 | prior |
| other land | 0 | 0 | prior |

- *Bank scour.* Janes et al. (2017) mapped erosion over up to 150 years. As a yearly chance of losing a bank stand it comes to 0.0012 to 0.0046.
- *Bank flood days.* British rivers top their banks on about 2 days a year, with 0.4 to 11 across 29 rivers (Nixon 1959; `GAP 7`).
- *Floodplain flood days.* The land beside a river floods when the river tops its bank. Gauges cannot show where a natural bank stood: most stand where the river keeps to its bed. The bank is taken as the flood passed in two years of three, close to the average for natural rivers, though rivers fed by ground water top theirs less often (Petit and Pauquet 1997). At the middle of 139 English gauges flow stood over it on 2.2 days a year, and on another 89, 2.4 (`checks/c3_7_flood_days.py`). So the floodplain is given 2.2 days. Runs with weald also let each year's days follow the cube of the flow in October to March, with the same mean; that power is fitted to the first 139 gauges and not tested on others (`experiments/floods_years.py`). The flow is that of the stream beside the place. Trees feel these days; the soil gets no water from them (`GAP 25`). Days with water left standing in hollows are not counted (`GAP 23`).
