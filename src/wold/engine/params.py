"""Every number the engine uses, with where it comes from. `prior` marks an assumption."""

DAYS = 30.5  # days a month, as ForClim counts melt (Huber 2019 ch. 2)

P = {
    # one monthly store, ForClim (Huber 2019 ch. 2 eqs. 1-9; Bugmann 1996 p. 2061), as in weald
    "supply_max_mm": (120.0, "ForClim kCw: evaporation from a full store, mm a month"),
    "interception": (0.3, "ForClim kIcpt: share of rain and snow caught by a closed canopy"),
    "grow_t": (5.5, "ForClim kDTT: months at least this warm count in the soil-water index, degC"),
    "snow_t": (-1.0, "ForClim: all snow at or below, degC"),
    "rain_t": (3.0, "ForClim: all rain at or above, degC"),
    "melt_mm_dd": (0.5, "ForClim, the old melt rule: mm a degree-day over snow_t on monthly means; fitted to western American snow on 1 April"),
    "melt_open": (3.51, "Kuusisto 1980: snowmelt in the open, mm a degree-day over 0 degC, mean of 12 Finnish stations"),
    "melt_shade": (1.6, "Kuusisto 1980: melt lost under a closed canopy, mm a degree-day; 0.16 for each tenth of cover"),
    "rain_warmth": (0.13, "measured: a winter day's rain over the month's mean day, more for each degC over the month's mean; 19 MIDAS stations, 301 to 520 m (experiments/day_rain.py), per degC"),
    "day_spread": (2.7, "measured: standard deviation of daily means within a month, November to February, central England 1961 on (HadCET), degC"),
    "awc_mm_m": (150.0, "prior: water a metre of soil holds for plants, the value weald uses"),
    # two layers
    "top_m": (0.3, "prior: thickness of the top layer, the value weald uses"),
    "root_beta": (0.966, "Jackson et al. 1996 table 1, temperate deciduous forest: share of roots above d cm is 1 - beta^d"),
    "root_beta_grass": (0.943, "Jackson et al. 1996 table 1, temperate grassland"),
    "easy_share": (0.5, "prior: share of a layer's water drawn without stress (FAO-56 table 22 spans about 0.3 to 0.7)"),
    # water table
    "recession_days": (45.0, "Brutsaert 2008: storage time scale of low flows, 45 +- 15 days"),
    # loose surface peat and open bog
    "loose_yield": (0.40, "van der Schaaf 1999 section 6.2.4: storage coefficient at the top of little humified peat, without pools"),
    "loose_m": (0.15, "van der Schaaf 1999 p. 158, read off figure 6.3, which ends there: depth by which it falls to that of the peat below"),
    "loose_flow": (2.91, "van der Schaaf 1999 table D.1 and D.2: log10 of side-flow with water at the surface, m2 a day, median of 35 sites on two Irish raised bogs, pp. 368 and 369; from 1.2 to 5.2 between sites, with water no deeper than some 0.2 m"),
    "loose_fade": (14.1, "the same: fall of that logarithm per m of depth to water, median"),
    "moss_dry_m": (0.15, "Schouwenaars 1990, in van der Schaaf 1999 p. 15: depth to water beyond which one moss, Sphagnum papillosum, evaporated less in a Dutch lysimeter"),
    "moss_dry": (0.70, "the same: 20 to 40 % less; the middle"),
    "bog_held": (0.33, "JP069 2025 table 14: water a humified peat holds for plants, share of its volume"),
    "bog_yield": (0.17, "van der Schaaf 1999 section 6.2.4: 0.15 to 0.20 below the loose peat"),
    "bog_k": (4.4e-10 * 86_400_000, "Morris et al. 2022 model 1 with its term for hyperoceanic climates, blanket peat at 0.5 m, on 3 samples of such peat; without the term 1.25e-8 m/s, 28 times more; 0.15 g/cm3 and von Post 7 are priors; mm a day"),
    "bog_bfi": (0.226, "Boorman, Hollis and Lilly 1995 table 3.8 (IH Report 126, p. 35), HOST class 29 raw peat: final bounded base-flow share of runoff from 575 British catchments (unbounded table 3.4 is 0.232, s.e. 0.034; classes 26 and 27 are 0.244 and 0.259 in table 3.8, 0.247 and 0.229 in table 3.4)"),
    # fen
    "fen_yield": (0.12, "Gilman et al. 1990 in Holman et al. 2026 p. 23: 0.10 to 0.14, peat of the Somerset Levels; secondhand"),
    "fen_supply_mm": (10.0, "Gilvear et al. 1997 table 5: groundwater into Catfield Fen, 9 to 13 mm a month December to May; one site; run 0 to 40"),
    # canopies
    "open_demand": (0.4, "prior: water demand of open ground over that of a closed canopy, weald's value"),
    # storms
    "gust_factor": (1.52, "EN 1991-1-4 eqs. 4.7-4.8 at 10 m over open country (roughness 0.05 m): 3-second gust over 10-minute mean"),
    "gust_rise": (1.04, "measured: ERA5 set right by 7 of 14 coastal stations asks for 1.04 times the UK map, 1.10 on the outer west coast (experiments/sea_wind.yaml)"),
    "gust_height": (0.001, "UK National Annex to BS EN 1991-1-4, as SCI P394 p. 20: share the wind gains with each metre above the sea"),
    "gust_shake": (0.566, "UK form of EN 1991-1-4, SCI P394: 3 / ln(10 / 0.05): what the 3-second gust adds to the mean wind, as a share of it, at 10 m on open flat ground"),
    "hill_shear": (2.0, "Taylor and Lee 1984, as revised by Walmsley et al. 1989 (Climatological Bulletin 23, table p. 7): 2 h / L gained at a ridge's crest, and 1.6 on a round hill"),
    "hill_most": (1.2, "Taylor and Lee 1984 (Climatological Bulletin 18(2), p. 8): probable upper bound of the share gained"),
    "gravel_yield": (0.2, "prior: specific yield of sand and gravel under a floodplain"),
    "gravel_transmits": (300.0, "prior: m2 a day, some 3 m of gravel at 100 m a day; 100 to 1,000 shown (experiments/gravel_floor.yaml)"),
    "mound_transmits": (60.0, "fitted: m2 a day, for the mound in `mounded`. Picked from 30 to 1,500 on spent wells and tubes (experiments/plain_days.yaml)"),
    "flood_winter": (0.89, "measured: share of the days over a natural bank that fall in October to March, 139 English gauges (experiments/floods.yaml)"),
    "flood_power": (3.0, "measured: days over a natural bank go as the winter's flow over its mean to this power, 139 English gauges (experiments/floods_years.py)"),
    "gust_spread": (0.075, "measured: fitted to Forestry Commission Bulletin 114 fig. 2.12, read by eye (Larkhill 0.074, Eskdalemuir 0.080, Tiree 0.071): Gumbel scale over the 50-year gust"),
}
VALUE = {k: v[0] for k, v in P.items()}

# Water roots draw from soil and rock together, by what lies under the soil with no drift between: mm given in full, and mm held in all. A rock not named here has
# the soil's own water alone. Chalk: Wellings 1984 (full use to 175 to 200 mm, grass and barley in Hampshire), and the store that gives the 305 mm gone and August's use
# measured in 1976 by Wellings and Bell 1980 (experiments/deep_store.yaml); measured on soft Upper Chalk, and lent here to all chalk
DEEP = {"chalk": (187.0, 370.0)}
# The same under closed crowns and then under grass, at two ends, for the measured woods part (experiments/deep_store.yaml). Clay, in full to 100 mm: Breda 1993 and 1995,
# whose roofed oaks could draw 180; the high end is a guess over the 302 mm gone in Surrey, Roberts and Rosier 2005. Sand: Ladekarl 1998 and Finch 2000, with clay's 100 lent
DEEP_ENDS = {
    "low": {"clay": (100.0, 180.0, 70.0, 140.0), "sand": (100.0, 180.0, 62.0, 124.0)},
    "high": {"clay": (100.0, 360.0, 100.0, 290.0), "sand": (100.0, 270.0, 90.0, 180.0)},
}
# Soil depth on level ground, m, by the class of the soil parent material map, `sources.ground.DEPTH_CLASS`: middles of what can be dug at 0.5 and 1 m (experiments/thin_soils.yaml)
THIN = {"shallow": 0.5, "intermediate_shallow": 0.75, "intermediate": 1.0, "deep_intermediate": 1.25, "deep": 1.5}
THIN_ROCKS = ("chalk", "limestone")
DEEP_CLAY = ("mercia_mudstone", "tertiary_clay", "soft_clay"), ("clayey_till", "glaciolacustrine", "lacustrine")  # units of rock bare of drift, and of drift
DEEP_SAND = ("unconsolidated_tertiary",), ("glaciofluvial_sand_gravel", "river_terrace", "blown_sand", "raised_beach_marine_terrace")

# Bubbling pressure (m) and pore-size index: Rawls et al. 1992, as tabulated in Landlab (SoilInfiltrationGreenAmpt).
# Saturated conductivity (mm a day): twice the Green-Ampt value in Rawls, Brakensiek and Miller 1983 table 2.
# Specific yield: Johnson 1967 (USGS WSP 1662-D) table 29. Which material stands for which texture is a prior.
_CM_H = 2 * 10 * 24
TEXTURES = {
    "sand": (0.0726, 0.694, 11.78 * _CM_H, 0.26),
    "loamy_sand": (0.0869, 0.553, 2.99 * _CM_H, 0.21),
    "sandy_loam": (0.1466, 0.378, 1.09 * _CM_H, 0.21),
    "loam": (0.1115, 0.252, 0.34 * _CM_H, 0.08),
    "silt_loam": (0.2076, 0.234, 0.65 * _CM_H, 0.08),
    "clay_loam": (0.2589, 0.242, 0.10 * _CM_H, 0.07),
    "silty_clay": (0.3419, 0.150, 0.05 * _CM_H, 0.02),
    "clay": (0.3730, 0.165, 0.03 * _CM_H, 0.02),
}

# All priors: the texture each mapped rock or cover weathers to.
COVER_TEXTURE = {
    "till": "clay_loam", "glaciofluvial_sand_gravel": "loamy_sand", "glaciolacustrine": "silty_clay",
    "alluvium": "silt_loam", "river_terrace": "sandy_loam", "peat": "silt_loam", "marine_estuarine": "silty_clay",
    "blown_sand": "sand", "head_colluvium": "loam", "raised_beach_marine_terrace": "loamy_sand",
    "lacustrine": "silty_clay", "other_diamicton": "clay_loam",
}
ROCK_TEXTURE = {
    "unknown": "loam", "chalk": "silt_loam", "limestone": "clay_loam", "sandstone": "sandy_loam", "mudstone_shale": "clay",
    "siltstone_heterolithic": "silt_loam", "conglomerate_breccia": "sandy_loam", "coal_bearing": "clay_loam",
    "evaporite_bearing": "clay_loam", "felsic_igneous": "sandy_loam", "mafic_igneous": "clay_loam", "volcaniclastic": "loam",
    "metamorphic_psammite_quartzite": "sandy_loam", "metamorphic_pelite_schist": "loam", "gneiss_migmatite": "sandy_loam",
    "unconsolidated_tertiary": "sandy_loam",
}
RIVER_LAID = "silt_loam"  # prior: riverbanks and floodplains, whatever the cell's main cover

# Hill peat beside what the geology maps: the share of a square rises from none to all as yearly rain over evaporation goes from the first to
# the second, mm, and falls from all to none over these mean slopes, degrees. Chosen on build squares of the peat maps (experiments/peat_map.yaml).
# Depth of peat where there is any, m: on ground under 10 m above the sea, where the geology maps peat above that, and elsewhere.
PEAT_DEPTH, PEAT_LOW = (1.6, 0.65, 0.2), 10.0
HILL_PEAT_MM = (800.0, 1200.0)
HILL_PEAT_SLOPE = (8.0, 16.0)

# Yearly rain, mm, above which topsoil takes the coarsest texture the soil parent material map names, not the first. Partly a stand-in for Scotland.
COARSE_RAIN_MM = 800.0

# Nitrogen plants can take up, kg N/ha a year on ground never farmed: low, middle, high. Air pollution's share is not added. Sand and hard rock rest on
# measured woods in the Low Countries, the Ardennes and France; the rest are guesses.
NITROGEN = {
    "sand": (30, 60, 100), "hard": (50, 90, 150), "chalk": (40, 80, 130), "limestone": (50, 90, 140), "clay": (50, 90, 140), "till": (40, 80, 120),
    "river": (60, 120, 200), "fen": (40, 85, 130), "bog": (0, 10, 30), "unknown": (40, 80, 140),
}
# The ground water of each rock: days its store takes to run down, and the share of the rock that drains. Fitted to the timing and the size of the
# yearly swing in 334 wells (experiments/rock_water.py). Rock with no wells of its own keeps the soil's yield and `recession_days`.
ROCK_WATER = {
    "chalk": (180.0, 0.041), "limestone": (60.0, 0.025), "sandstone": (120.0, 0.086), "conglomerate_breccia": (120.0, 0.086),
    "unconsolidated_tertiary": (180.0, 0.074), "mudstone_shale": (90.0, 0.024), "siltstone_heterolithic": (90.0, 0.024),
    "coal_bearing": (90.0, 0.024), "evaporite_bearing": (90.0, 0.024),
}
# The same for `table_shape="sloped"` (a water table pinned at the stream, rising with height above it; experiments/sloped_table.yaml). Memories are
# ROCK_WATER's. Yields make the middle swing of build wells right, those with summer water over the ground left out (`experiments/sloped_table.py fit`);
# clay rocks are held at Johnson 1967's clay yield, 0.020, for half the mudstone boreholes tap limestone or greensand beneath. Chalk and limestone lie inside Allen et al. 1997.
# Sandstone's 0.052 is below their 0.10 to 0.15 (experiments/rock_water.py).
ROCK_WATER_SLOPED = {
    "chalk": (180.0, 0.024), "limestone": (60.0, 0.021), "sandstone": (120.0, 0.052), "conglomerate_breccia": (120.0, 0.052),
    "unconsolidated_tertiary": (180.0, 0.070), "mudstone_shale": (90.0, 0.020), "siltstone_heterolithic": (90.0, 0.020),
    "coal_bearing": (90.0, 0.020), "evaporite_bearing": (90.0, 0.020),
}
NITROGEN_ROCK = {
    "chalk": "chalk", "limestone": "limestone", "sandstone": "sand", "conglomerate_breccia": "sand", "unconsolidated_tertiary": "sand",
    "mudstone_shale": "clay", "siltstone_heterolithic": "clay", "coal_bearing": "clay", "evaporite_bearing": "clay", "felsic_igneous": "hard",
    "mafic_igneous": "hard", "volcaniclastic": "hard", "metamorphic_psammite_quartzite": "hard", "metamorphic_pelite_schist": "hard", "gneiss_migmatite": "hard",
}
NITROGEN_COVER = {
    "till": "till", "other_diamicton": "till", "glaciofluvial_sand_gravel": "sand", "river_terrace": "sand", "blown_sand": "sand",
    "raised_beach_marine_terrace": "sand", "glaciolacustrine": "clay", "lacustrine": "clay", "marine_estuarine": "clay", "alluvium": "river", "peat": "fen",
}

# Stand-in for soil water when the process is off, by habitat: share of demand met. All priors.
SQUARE_M = 1000  # land that shares a stream
FIXED_INDEX = {"water": 1.0, "riverbank": 1.0, "floodplain": 1.0, "valley_floor": 1.0, "lower_slope": 0.9,
               "mid_slope": 0.9, "upper_slope": 0.9, "steep": 0.8}

# Fixed canopies: cover, which sets interception, and demand over that of a closed canopy.
CANOPY = {
    "forest": (1.0, 1.0),
    "grass": (0.0, 1.0),  # no interception; potential evaporation is defined for short grass
    "bare": (0.0, VALUE["open_demand"]),
}

# ---- chemistry ----------------------------------------------------------------------------------
# VSD: Posch et al. 2003 (RIVM 259101012). MM: UNECE Mapping Manual 2004, ch. 5.3. RT: Reinds, Thomas et al. 2021
# (UBA Dokumentationen 03/2021).
CHEM = {
    "top_m": (0.2, "the mineral layer Reich et al. 2005 sampled"),
    "k1kh": (0.02, "VSD eq. 3.9: carbonic acid at 8 degC, eq2/m6/atm"),
    "co2_air": (2.8e-4, "carbon dioxide before 1750, atm (ice cores)"),
    "co2_top": (10.0, "MM p. V-26, after Bouten et al. 1987: 5-15 times the air in the E layer"),
    "co2_sub": (17.5, "MM p. V-26, after Bouten et al. 1987: 15-20 times the air in the B layer"),
    "weather_kelvin": (3600.0, "MM eq. 5.39, after Sverdrup 1990"),
    "uptake_half": (0.005, "MM p. V-23: plants take no calcium below 5 meq/m3; here half their fill at that (prior shape)"),
    "field_water": (0.2, "prior: water in a field-moist soil, l/kg, for turning pH into its laboratory value"),
    "deposition": (0.01, "prior: bases in rain and dust beyond sea salt, before industry, eq/m2 a year; Glensaugh had 0.015 in 1993-2007 (Stutter et al. 2011)"),
    "sea_salt": (0.02, "prior: calcium, magnesium and potassium of sea salt in British rain, eq/m3; Glensaugh 0.019"),
    "carbon_top": (3.0, "prior: organic carbon of the top layer, %"),
    "carbon_sub": (0.7, "prior: organic carbon below, %"),
    "carbon_peat": (40.0, "prior: organic carbon of peat, %"),
    "ph_at_0": (3.5, "prior: pH where base status is 0, for the level `off`"),
    "ph_at_1": (7.5, "prior: pH where base status is 1, for the level `off`"),
}
# Acid groups of dissolved organic matter, mol per mol of carbon, and pK = a + b pH + c pH2.
ORGANIC = {
    "santore": (0.023, 4.5, 0.0, 0.0),  # RT section 3.2.3, after Santore et al. 1995; pK: MM p. V-27
    "oliver": (0.120, 0.96, 0.90, -0.039),  # MM eq. 5.47, after Oliver et al. 1983
}
# VSD tables 16 and 17 (log Gapon constants of H and Al against bases) and table 4 (log K and exponent of aluminium).
# Top: 0-30 cm, aluminium at 10-30 cm. Below: 30-60 cm (loess 60-100 cm), aluminium at 30-100 cm.
EXCHANGE = {
    "sand": ((3.253, 0.607, 2.37, 1.88), (3.662, 0.819, 5.20, 2.51)),
    "loess": ((3.170, 0.221, 3.29, 1.90), (3.232, 0.390, 4.55, 2.17)),
    "clay": ((3.620, -0.609, 7.88, 2.65), (3.521, -1.476, 7.88, 2.65)),
    "peat": ((2.773, -0.247, -1.06, 1.31), (2.944, -0.740, -1.06, 1.31)),
}
EXCHANGE_SD = {"sand": (0.311, 0.472), "loess": (0.206, 0.647), "clay": (0.530, 0.731), "peat": (0.190, 0.404)}  # 0-30 cm
SOIL_GROUP = {"sand": "sand", "loamy_sand": "sand", "sandy_loam": "sand", "loam": "clay", "silt_loam": "loess", "clay_loam": "clay",
              "silty_clay": "clay", "clay": "clay"}
# VSD table 5: texture class and its average clay, %. Which class each texture falls in follows its definition.
TEXTURE_CLASS = {"sand": (1, 6.0), "loamy_sand": (1, 6.0), "sandy_loam": (1, 6.0), "loam": (2, 20.0), "silt_loam": (3, 20.0),
                 "clay_loam": (2, 20.0), "silty_clay": (4, 45.0), "clay": (4, 45.0)}
# MM tables 5.13 and 5.14: weathering class by parent material and texture class 1-5.
WEATHERING = {
    "class": {"acidic": (1, 3, 3, 6, 6), "intermediate": (2, 4, 4, 6, 6), "basic": (2, 5, 5, 6, 6)},
    "parent": {"glaciofluvial_sand_gravel": "acidic", "blown_sand": "acidic", "river_terrace": "acidic", "sandstone": "acidic",
               "conglomerate_breccia": "acidic", "felsic_igneous": "acidic", "metamorphic_psammite_quartzite": "acidic",
               "gneiss_migmatite": "acidic", "unconsolidated_tertiary": "acidic", "mafic_igneous": "basic", "volcaniclastic": "basic"},
}
