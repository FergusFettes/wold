| name | value | status | read | source |
|---|---|---|---|---|
| channel_min_km2 | 1.0 | prior | none | prior: smallest drained area that holds a channel |
| channel_chalk_km2 | 16.0 | measured | own | measured: median area drained by natural OS Open Rivers heads on bare chalk (17.2 km2 south, n=328; 9.2 north, n=30). Limestone and covered chalk are near 1 |
| wet_slope_floor | 0.001 | prior | none | prior: gentlest slope that still drains |
| wetness_rescale | 0.1967 | measured | own | measured: class wetness over per-cell wetness, both averaged over the land of Britain (0.105 / 0.535, natural water). One number for every cut, so a cell does not depend on its box |
| wetness_pixel_m | 50.0 | prior | none | chosen: a / tan(slope) depends on pixel size, so terrain is averaged to the nearest size that divides a cell |
| river_carve_m | 30.0 | prior | none | prior: depth mapped rivers are cut into the terrain for routing only, so flats drain along them |
| transmissivity_unknown | 10.0 | prior | none | prior: m2/day where there is no geology |
| river_burn_km2 | 10.0 | prior | none | prior: rivers at least this large take their course from the context terrain |
| bankfull_x_mean | 5.0 | prior | none | prior (landsim priors/rivers.yaml): bankfull over mean flow, British rivers |
| width_coef | 3.33 | published | secondhand | Hey and Thorne 1986: bankfull width = a Q^0.5, a = 4.33 grassy to 2.34 wooded banks |
| bank_top_coef | 0.497 | measured | source | measured: height of the bank top over the water = a W^b, m, on 1355 of the least modified River Habitat Survey sites; 70 to 89 % of the others fall within a factor of 2 (experiments/bank_height.py) |
| bank_top_exponent | 0.421 | measured | source | measured: as bank_top_coef |
| bed_reach_m | 250.0 | prior | none | prior: a river's level is the median ground of its pixels this far up and down it. On 125 squares of lidar the middle river pixel then misses by 0.63 m and not 0.76 (experiments/ground.yaml) |
| bank_top_min_width_m | 1.0 | prior | none | prior: a narrower channel has the banks of one this wide |
| bank_widths | 1.0 | prior | none | prior: riverbank strip as a multiple of channel width, each side |
| bank_min_m | 5.0 | prior | none | prior: narrowest strip, about one tree crown |
| bank_max_m | 30.0 | prior | none | prior: widest strip |
| river_max_width_m | 200.0 | prior | none | prior: mapped water wider than this is a lake or estuary and gets no riverbank |
| floodplain_min_km2 | 10.0 | prior | none | prior: smallest drained area with a floodplain |
| floodplain_b | 0.3 | published | source | Nardi et al. 2019 (GFPLAIN): flood depth in proportion to area^b; a coefficient of 1, in m and km2, is pyflwdir's |
| hollow_m2 | 2000.0 | published | source | Montgomery and Foufoula-Georgiou 1993, Tennessee Valley, California: a channel begins where area x slope squared passes this, m2 |
| valley_search_m | 50.0 | prior | none | prior: look this far along each axis for a channel near a valley bottom, one Terrain 50 pixel |
| hollow_far_m | 5000.0 | prior | none | prior: a longer way to a channel counts as this |
| hollow_slope_floor | 0.01 | prior | none | prior: gentler ground counts as this steep where channels begin |
| steep_deg | 30.0 | prior | none | prior: near the angle of repose of loose debris |
| band_edges_m | (2.0, 10.0, 40.0) | prior | none | prior: height above the nearest stream; bands follow the idea of Swenson et al. 2019 |
| evaporation_exponent | 2.0 | published | secondhand | Turc 1954, Pike 1964: yearly evaporation = P / (1 + (P / PET)^n)^(1/n), PET Thornthwaite and Mather |
| runoff_unknown_mm | 300.0 | prior | none | prior: yearly runoff where there is no climate |
| soil_max_m | 1.5 | prior | none | prior: deepest rooted soil |
| soil_slope_deg | 20.0 | prior | source | landsim t0 rule: depth falls as exp(-slope/20) |
| supply_max_mm | 120.0 | published | source | ForClim kCw: evaporation from a full store, mm a month |
| interception | 0.3 | published | source | ForClim kIcpt: share of rain and snow caught by a closed canopy |
| grow_t | 5.5 | published | source | ForClim kDTT: months at least this warm count in the soil-water index, degC |
| snow_t | -1.0 | published | source | ForClim: all snow at or below, degC |
| rain_t | 3.0 | published | source | ForClim: all rain at or above, degC |
| melt_mm_dd | 0.5 | published | source | ForClim, the old melt rule: mm a degree-day over snow_t on monthly means; fitted to western American snow on 1 April |
| melt_open | 3.51 | published | secondhand | Kuusisto 1980: snowmelt in the open, mm a degree-day over 0 degC, mean of 12 Finnish stations |
| melt_shade | 1.6 | published | secondhand | Kuusisto 1980: melt lost under a closed canopy, mm a degree-day; 0.16 for each tenth of cover |
| rain_warmth | 0.13 | measured | own | measured: a winter day's rain over the month's mean day, more for each degC over the month's mean; 19 MIDAS stations, 301 to 520 m (experiments/day_rain.py), per degC |
| day_spread | 2.7 | measured | own | measured: standard deviation of daily means within a month, November to February, central England 1961 on (HadCET), degC |
| awc_mm_m | 150.0 | prior | none | prior: water a metre of soil holds for plants, the value weald uses |
| top_m | 0.3 | prior | none | prior: thickness of the top layer, the value weald uses |
| root_beta | 0.966 | published | source | Jackson et al. 1996 table 1, temperate deciduous forest: share of roots above d cm is 1 - beta^d |
| root_beta_grass | 0.943 | published | source | Jackson et al. 1996 table 1, temperate grassland |
| easy_share | 0.5 | prior | none | prior: share of a layer's water drawn without stress (FAO-56 table 22 spans about 0.3 to 0.7) |
| recession_days | 45.0 | published | secondhand | Brutsaert 2008: storage time scale of low flows, 45 +- 15 days |
| loose_yield | 0.4 | published | source | van der Schaaf 1999 section 6.2.4: storage coefficient at the top of little humified peat, without pools |
| loose_m | 0.15 | published | source | van der Schaaf 1999 p. 158, read off figure 6.3, which ends there: depth by which it falls to that of the peat below |
| loose_flow | 2.91 | adapted | source | van der Schaaf 1999 table D.1 and D.2: log10 of side-flow with water at the surface, m2 a day, median of 35 sites on two Irish raised bogs, pp. 368 and 369; from 1.2 to 5.2 between sites, with water no deeper than some 0.2 m |
| loose_fade | 14.1 | adapted | source | the same: fall of that logarithm per m of depth to water, median |
| moss_dry_m | 0.15 | published | secondhand | Schouwenaars 1990, in van der Schaaf 1999 p. 15: depth to water beyond which one moss, Sphagnum papillosum, evaporated less in a Dutch lysimeter |
| moss_dry | 0.7 | adapted | secondhand | the same: 20 to 40 % less; the middle |
| bog_held | 0.33 | published | source | JP069 2025 table 14: water a humified peat holds for plants, share of its volume |
| bog_yield | 0.17 | published | source | van der Schaaf 1999 section 6.2.4: 0.15 to 0.20 below the loose peat |
| bog_k | 0.038016 | adapted | source | Morris et al. 2022 model 1 with its term for hyperoceanic climates, blanket peat at 0.5 m, on 3 samples of such peat; without the term 1.25e-8 m/s, 28 times more; 0.15 g/cm3 and von Post 7 are priors; mm a day |
| bog_bfi | 0.226 | published | source | Boorman, Hollis and Lilly 1995 table 3.8 (IH Report 126, p. 35), HOST class 29 raw peat: final bounded base-flow share of runoff from 575 British catchments (unbounded table 3.4 is 0.232, s.e. 0.034; classes 26 and 27 are 0.244 and 0.259 in table 3.8, 0.247 and 0.229 in table 3.4) |
| fen_yield | 0.12 | published | secondhand | Gilman et al. 1990 in Holman et al. 2026 p. 23: 0.10 to 0.14, peat of the Somerset Levels; secondhand |
| fen_supply_mm | 10.0 | published | source | Gilvear et al. 1997 table 5: groundwater into Catfield Fen, 9 to 13 mm a month December to May; one site; run 0 to 40 |
| open_demand | 0.4 | prior | none | prior: water demand of open ground over that of a closed canopy, weald's value |
| gust_factor | 1.52 | published | source | EN 1991-1-4 eqs. 4.7-4.8 at 10 m over open country (roughness 0.05 m): 3-second gust over 10-minute mean |
| gust_rise | 1.04 | measured | own | measured: ERA5 set right by 7 of 14 coastal stations asks for 1.04 times the UK map, 1.10 on the outer west coast (experiments/sea_wind.yaml) |
| gust_height | 0.001 | published | source | UK National Annex to BS EN 1991-1-4, as SCI P394 p. 20: share the wind gains with each metre above the sea |
| gust_shake | 0.566 | published | source | UK form of EN 1991-1-4, SCI P394: 3 / ln(10 / 0.05): what the 3-second gust adds to the mean wind, as a share of it, at 10 m on open flat ground |
| hill_shear | 2.0 | published | source | Taylor and Lee 1984, as revised by Walmsley et al. 1989 (Climatological Bulletin 23, table p. 7): 2 h / L gained at a ridge's crest, and 1.6 on a round hill |
| hill_most | 1.2 | published | source | Taylor and Lee 1984 (Climatological Bulletin 18(2), p. 8): probable upper bound of the share gained |
| gravel_yield | 0.2 | prior | none | prior: specific yield of sand and gravel under a floodplain |
| gravel_transmits | 300.0 | prior | none | prior: m2 a day, some 3 m of gravel at 100 m a day; 100 to 1,000 shown (experiments/gravel_floor.yaml) |
| mound_transmits | 60.0 | fitted | secondhand | fitted: m2 a day, for the mound in `mounded`. Picked from 30 to 1,500 on spent wells and tubes (experiments/plain_days.yaml) |
| flood_winter | 0.89 | measured | own | measured: share of the days over a natural bank that fall in October to March, 139 English gauges (experiments/floods.yaml) |
| flood_power | 3.0 | measured | own | measured: days over a natural bank go as the winter's flow over its mean to this power, 139 English gauges (experiments/floods_years.py) |
| gust_spread | 0.075 | measured | own | measured: fitted to Forestry Commission Bulletin 114 fig. 2.12, read by eye (Larkhill 0.074, Eskdalemuir 0.080, Tiree 0.071): Gumbel scale over the 50-year gust |
| top_m | 0.2 | published | source | the mineral layer Reich et al. 2005 sampled |
| k1kh | 0.02 | published | source | VSD eq. 3.9: carbonic acid at 8 degC, eq2/m6/atm |
| co2_air | 0.00028 | prior | none | carbon dioxide before 1750, atm (ice cores) |
| co2_top | 10.0 | published | secondhand | MM p. V-26, after Bouten et al. 1987: 5-15 times the air in the E layer |
| co2_sub | 17.5 | published | secondhand | MM p. V-26, after Bouten et al. 1987: 15-20 times the air in the B layer |
| weather_kelvin | 3600.0 | published | secondhand | MM eq. 5.39, after Sverdrup 1990 |
| uptake_half | 0.005 | adapted | source | MM p. V-23: plants take no calcium below 5 meq/m3; here half their fill at that (prior shape) |
| field_water | 0.2 | prior | none | prior: water in a field-moist soil, l/kg, for turning pH into its laboratory value |
| deposition | 0.01 | prior | none | prior: bases in rain and dust beyond sea salt, before industry, eq/m2 a year; Glensaugh had 0.015 in 1993-2007 (Stutter et al. 2011) |
| sea_salt | 0.02 | prior | none | prior: calcium, magnesium and potassium of sea salt in British rain, eq/m3; Glensaugh 0.019 |
| carbon_top | 3.0 | prior | none | prior: organic carbon of the top layer, % |
| carbon_sub | 0.7 | prior | none | prior: organic carbon below, % |
| carbon_peat | 40.0 | prior | none | prior: organic carbon of peat, % |
| ph_at_0 | 3.5 | prior | none | prior: pH where base status is 0, for the level `off` |
| ph_at_1 | 7.5 | prior | none | prior: pH where base status is 1, for the level `off` |
| station_width_exp | 0.26 | published | source | Leopold and Maddock 1953, USGS PP 252: width at one place grows as flow^0.26 |
| station_depth_exp | 0.4 | published | source | Leopold and Maddock 1953: and depth as flow^0.40 |
| width_at_mean | 8.04 | measured | source | measured: water width, m, at a mean flow of 1 m3/s. 984 of the least modified River Habitat Survey sites, England (Environment Agency, OGL v3; experiments/river_size.py). On land left out 62 % are within 1.5 |
| width_exp | 0.458 | measured | source | measured: as width_at_mean |
| survey_intercept | 2.251752 | measured | source | measured: log water width in metres at mean and specific flows of one in m3/s and m3/s/km2. River Habitat Survey, 983 English build sites (Environment Agency, OGL v3, experiments/survey_width.yaml) |
| survey_flow_exp | 0.450535 | measured | source | measured: as survey_intercept, slope on log mean flow |
| survey_specific_exp | 0.092735 | measured | source | measured: as survey_intercept, slope on log flow per square kilometre |
| line_scale | 0.790088 | measured | source | measured: median survey to flow width ratio on 95 English build reaches with a mapped line and no section (Environment Agency, OGL v3, experiments/line_width.yaml) |
| section_intercept | 1.630606 | measured | source | measured: log survey width intercept for mapped cross-sections, English River Habitat Survey build sites (Environment Agency, OGL v3, experiments/reach_width.yaml) |
| section_flow_exp | 0.322946 | measured | source | measured: as section_intercept, slope on log mean flow |
| section_specific_exp | 0.086836 | measured | source | measured: as section_intercept, slope on log specific flow |
| section_width_exp | 0.294807 | measured | source | measured: as section_intercept, slope on log median cross-section width |
| mapped_intercept | 1.722311 | measured | source | measured: log survey width intercept where a water polygon matches, experiments/survey_width.yaml |
| mapped_flow_exp | 0.336143 | measured | source | measured: as mapped_intercept, slope on log mean flow |
| mapped_specific_exp | 0.083784 | measured | source | measured: as mapped_intercept, slope on log specific flow |
| mapped_width_exp | 0.252319 | measured | source | measured: as mapped_intercept, slope on log polygon width |
| bankfull_at_mean | 9.596 | measured | own | measured: bankfull width, m, at a mean flow of 1 m3/s. 983 of the least modified River Habitat Survey build sites, England (Environment Agency, OGL v3; experiments/river_width_floods.yaml). On land left out 62 % are within 1.5 |
| bankfull_exp | 0.366 | measured | own | measured: as bankfull_at_mean |
| flood_days_intercept | 2.092 | measured | own | measured: log flood days a year over the 1.5-year natural bank, fitted by L1 to 139 English build gauges (Environment Agency Hydrology API, OGL v3; experiments/river_width_floods.yaml) |
| flood_days_bare_chalk | 2.815 | measured | own | measured: as flood_days_intercept; slope on basin bare chalk share |
| flood_days_runoff_exp | -0.263 | measured | own | measured: as flood_days_intercept; slope on log basin mean runoff, mm a year |
| flood_days_floodplain | 2.901 | measured | own | measured: as flood_days_intercept; slope on basin floodplain share, capped at flood_days_floodplain_cap |
| flood_days_floodplain_cap | 0.25 | prior | none | prior: cap on basin floodplain share in flood_days so flat fenland basins do not extrapolate beyond gauged rivers (experiments/river_width_floods.yaml) |
| flood_days_floodplain_default | 0.076 | measured | own | measured: median basin floodplain share of the 139 English build gauges, used when no floodplain share is supplied (experiments/river_width_floods.yaml) |
| flood_days_runoff_floor | 50.0 | prior | none | prior: minimum mean runoff, mm a year, used in flood_days (experiments/river_width_floods.yaml) |
| flood_longest_share | 0.51 | measured | own | measured: longest unbroken flood as a share of yearly flood days, 139 English build gauges (experiments/floods.yaml) |
| flood_wet_year_mult | 2.5 | measured | own | measured: flood days in the wettest year of ten as a multiple of the mean, 139 English build gauges (experiments/floods.yaml) |
| flood_winter_share | 0.89 | measured | own | measured: share of flood days in October to March, 139 English build gauges (experiments/floods.yaml) |
| run_at_mean | 0.273 | measured | source | measured: same sites, May to September. On land left out 41 % are within 1.5; two surveys of one site agree so on 63 % |
| depth_exp | 0.209 | measured | source | measured: as run_at_mean |
| depth_slope_exp | -0.12 | measured | source | measured: as run_at_mean |
| riffle_share | 0.5 | measured | source | measured: as run_at_mean; depth on a riffle over that of a run in a river of the same size and slope |
| summer_run_log | -1.62249233 | measured | source | measured: log run depth in m at unit flow and slope, 240 summer build runs without reported ponding (Environment Agency River Habitat Survey, OGL v3, experiments/summer_depth.yaml) |
| summer_run_flow | 0.16075641 | measured | source | measured: as summer_run_log, exponent on mean flow in m3/s |
| summer_run_slope | -0.16567745 | measured | source | measured: as summer_run_log, exponent on slope |
| summer_riffle_log | -0.86323078 | measured | source | measured: as summer_run_log, 365 riffles |
| summer_riffle_flow | 0.25586961 | measured | source | measured: as summer_riffle_log, exponent on mean flow in m3/s |
| summer_riffle_slope | 0.08859797 | measured | source | measured: as summer_riffle_log, exponent on slope |
| mapped_riffle_log | -0.25847395 | measured | source | measured: experimental summer fit on 223 mapped riffles, experiments/mapped_depth.yaml |
| mapped_riffle_flow | 0.34143238 | measured | source | measured: as mapped_riffle_log, exponent on mean flow in m3/s |
| mapped_riffle_slope | 0.1077887 | measured | source | measured: as mapped_riffle_log, exponent on slope |
| mapped_riffle_width | -0.22193719 | measured | source | measured: as mapped_riffle_log, exponent on mapped width in m |
| slope_widths | 50.0 | prior | none | prior (landsim priors/rivers.yaml, 20 to 100): slope is taken over this many bankfull widths, several riffles and pools |
| slope_min_m | 1000.0 | prior | none | prior (landsim): and over no less than this, above the noise of OS Terrain 50 |
| slope_max_m | 10000.0 | prior | none | prior (landsim): and no more |
| slope_floor | 1e-05 | prior | none | prior (landsim): flat and tidal reaches |
| carve_max_m | 10.0 | prior | none | prior: deepest cut of a bed below the terrain of its own 50 m pixel. A deeper cut on the recorded network came from a pit on a feeder or a mapped line climbing a hill, not from a channel (experiments/carve_pits.yaml) |
| wait_days | 97.0 | measured | source | measured: with WAITS, fitted to winter over summer flow of 195 near-natural gauges, water waiting once (experiments/autumn_rise.py). On basins left out, the middle river is 1.26 times out, 69 % are within 1.5, and each month is 0.22 of the mean flow out |
| spacing_m | 2000.0 | prior | none | prior: one start place per square this wide |
| gate_m | 500.0 | prior | none | prior: gates closer than this are one, and shutting a gate shuts this far around it, half each way |
| stretch | 0.8 | prior | none | prior: a gate's stretch is the ground that this share of its ways pass one after the other |
| pass_m | 20.0 | prior | none | prior: a stretch whose highest ground stands this far over both its ends is a pass |
| same_ways | 0.5 | prior | none | prior: two gates are one if this share of the ways through either pass both |
| floodplain coefficient | 1.0 | prior | none | flood depth in m = 1.0 * area^0.3 in km2, as pyflwdir has it; Nardi et al. 2019 give no coefficient |
