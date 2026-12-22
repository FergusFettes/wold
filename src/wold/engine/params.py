"""Every number the engine uses, with where it comes from. `prior` marks an assumption."""

DAYS = 30.5  # days a month, as ForClim counts melt (Huber 2019 ch. 2)

P = {
    # one monthly store, ForClim (Huber 2019 ch. 2 eqs. 1-9; Bugmann 1996 p. 2061), as in weald
    "supply_max_mm": (120.0, "ForClim kCw: evaporation from a full store, mm a month"),
    "interception": (0.3, "ForClim kIcpt: share of rain and snow caught by a closed canopy"),
    "grow_t": (5.5, "ForClim kDTT: months at least this warm count in the soil-water index, degC"),
    "snow_t": (-1.0, "ForClim: all snow at or below, degC"),
    "rain_t": (3.0, "ForClim: all rain at or above, degC"),
    "melt_mm_dd": (0.5, "ForClim: snowmelt, mm a degree-day"),
    "awc_mm_m": (150.0, "prior: water a metre of soil holds for plants, the value weald uses"),
    # two layers
    "top_m": (0.3, "prior: thickness of the top layer, the value weald uses"),
    "root_beta": (0.966, "Jackson et al. 1996 table 1, temperate deciduous forest: share of roots above d cm is 1 - beta^d"),
    "easy_share": (0.5, "prior: share of a layer's water drawn without stress (FAO-56 table 22 spans about 0.3 to 0.7)"),
    # water table
    "recession_days": (45.0, "Brutsaert 2008: storage time scale of low flows, 45 +- 15 days"),
    # canopies
    "open_demand": (0.4, "prior: water demand of open ground over that of a closed canopy, weald's value"),
}
VALUE = {k: v[0] for k, v in P.items()}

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

# Stand-in for soil water when the process is off, by habitat: share of demand met. All priors.
FIXED_INDEX = {"water": 1.0, "riverbank": 1.0, "floodplain": 1.0, "valley_floor": 1.0, "lower_slope": 0.9,
               "mid_slope": 0.9, "upper_slope": 0.9, "steep": 0.8}

# Fixed canopies: cover, which sets interception, and demand over that of a closed canopy.
CANOPY = {
    "forest": (1.0, 1.0),
    "grass": (0.0, 1.0),  # no interception; potential evaporation is defined for short grass
    "bare": (0.0, VALUE["open_demand"]),
}
