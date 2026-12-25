# What stands between wold and a release

Written by `wold release blockers`, from `sources/registry.yaml` and `sources/release.yaml`. Quickest to clear first.

## LandIS Portal, public data (soil map, pits and borings of England and Wales) (`landis_public`)

Stops any build that holds it.

- What was found: "In respect of Public Data, you are free to: (a) copy, publish, distribute and transmit the Public Data; (b) adapt the Public Data; (c) exploit the Public Data commercially and non-commercially" (3.1). Of restricted data: "must not publish, disseminate, transmit or otherwise make it available to any third party" (3.3 b).
- Where: LandIS EULA, 1 March 2026
- What holds it: No store. The sweet-ground curve and its fields, by name only.
- What would clear it: A line that every file used was open to a public user, not a privileged one; then the file's name goes into the credit.

## The author line

- What was found: The card may name no person until Fergus approves a line.
- What would clear it: A name, or none, given as `--author` to `wold release build`.

## Whether to publish, and under which name on the hub

- What was found: Publishing is Fergus's own act; no command here does it for anyone else.
- What would clear it: Fergus, by hand.

## National Soil Map of Scotland, 1:250,000 (`hutton_soils250k`)

Stops any build that holds it.

- What was found: "You agree to let the Institute know of any data which have been created by you using the Data including (without limitation) any adaptation of the Data [...] by email to: soils@hutton.ac.uk" (4.2). "If you make the Data available to third parties, you will do so on licence terms equivalent to the provisions of this EULA" (1.4).
- Where: James Hutton Institute Open Data Licence, UK-201704253.3
- What holds it: Stores cut with the Scottish soil map, by name only. Not today's national store.
- What would clear it: The email of clause 4.2, drafted for Fergus to send. A release with it then goes in a share-alike folder of its own, under the same terms.

## SoilGrids250m 2017-03 absolute depth to bedrock (BDTICM) (`soilgrids2017_depth`)

Stops any build that holds it.

- What was found: The metadata name "ODbL v1.0" but link to the page of the DbCL 1.0.
- Where: ISRIC metadata record f36117ea-9be5-4afd-bb7d-7a3e77bf392a
- What holds it: Stores cut with depth to rock outside Britain, by name only. Not today's national store.
- What would clear it: A message to ISRIC asking which of the two holds, or leaving the layer out.

## EMODnet Geology, seabed substrate and sea-floor geology (`emodnet_geology`)

Stops any build that holds it.

- What was found: "Unless indicated otherwise, data products created by EMODnet are owned by the EU and therefore licensed under" CC BY 4.0. "[C]onsult any use restrictions or licences of individual data originators, as noted in the metadata."
- Where: https://emodnet.ec.europa.eu/en/terms-use-emodnet-online-services-data-and-data-products
- What holds it: The drowned land of the national stores named "drowned", and all runs on it. Not today's land.
- What would clear it: Done for new stores, 24 December 2026: history.drowned reads BGS's Offshore Quaternary 250K, and its offshore factor maps, all open. EMODnet's Quaternary map, whose British shapes are BGS's with all rights reserved, is in gb-01851de-drowned only, which is not to go out. Of BGS's words on the 250K map the Open Government Licence holds, by the librarian's reading: its product page and its record's licence field say so, and so does the metadata inside the file. The map service's refusal is one notice over all it serves, among them maps BGS gives openly, and the data came by the download, not the service. Before a release: a line from BGS, drafted for Fergus.

## BGS Superficial Deposit Thickness Model (SDTM) Open V2, GB (`bgs_sdtm`)

Stops any build that holds it.

- What was found: Not allowed without permission: to make the material available to a third party "by submitting it to a hosted AI service, in circumstances where that third party is permitted to retain it for, or use it in, training or developing its models", nor to use it "to train, fine-tune, pre-train or otherwise develop an artificial-intelligence or machine-learning model [...] that will be accessible to any third party".
- Where: BGS Non-Commercial Use Licence v1.0, https://data.bgs.ac.uk/licences/bgs-non-commercial-licence/version/1/
- What holds it: Stores cut with the thickness of loose ground, by name only. Not today's national store.
- What would clear it: Permission from BGS for a hub that serves machine learning, or leaving the layer out. A letter is drafted. If allowed, it goes in a non-commercial folder of its own.

## HadCM3's own mean months every thousand years since 12,000 BP, three sets of runs, 3.75 by 2.5 degrees, from BRIDGE, Bristol (`bridge_hadcm3`)

Stops any build that holds it.

- What was found: None. The makers' pages and guide state no terms.
- Where: https://www.paleo.bristol.ac.uk/ummodel/scripts/papers/Singarayer_and_Valdes_2010.html
- What holds it: Runs with the climates `hadcm3_raw`, `hadcm3_raw_fixed` and `hadcm3_raw_plants`. No store.
- What would clear it: An answer from its makers. A letter is drafted.

## TraCE-21K-II: climate of the last 21,000 years by month, 3.75 degrees, without fresh water put in the sea through the Holocene (`trace21k_ii`)

Stops any build that holds it.

- What was found: None. The makers' pages, the paper's data statement and OSF NUQ2K state no terms.
- Where: https://trace-21k.nelson.wisc.edu/portal.html
- What holds it: Runs with the climate `trace_ii`. No store.
- What would clear it: An answer from its makers. A letter is drafted.

## CHELSA-TraCE21k v1.0 monthly tasmin/tasmax/pr, glacier extent and palaeo-DEM (`chelsa_trace21k`)

Does not stop a build.

- What was found: The record's licence field says CC BY-SA 4.0; its description says CC BY 2.0. The stricter is followed.
- Where: EnviDat, doi:10.16904/envidat.211
- What holds it: Runs with the climate `trace`. No store. The climate through time that wold uses by default is Beyer et al. 2020, CC BY 4.0, and is clear.
- What would clear it: Nothing is needed so long as it stays in a share-alike folder of its own.

## The repository's history, if the code is opened with the data

- What was found: Old commits hold 98 soil profiles under CC BY-NC, home folders, a work address, and figures made with two climates that state no licence.
- What would clear it: Not ready. scripts/clean_history.py makes a cleaned copy in ten seconds, all commits kept, without the 98 profiles, the older values of sealed rows, the private pages, the home folders and the address. But figures from runs with trace_ii and bridge_hadcm3, whose makers state no licence, stand among open results in some sixteen files and eighteen commit messages. The script does not take them out: it lists them and ends with an error. For Fergus, one of: wait for the makers' answers; open the code as one new commit, with those files cut by hand; or judge that such figures may be told. Left besides: the name and address the commits should carry, the code licence, and whether to open it. The data can go without the code.

## Clear

- BGS Geology 625k bedrock and superficial
- BGS Offshore Quaternary 250K, uppermost units of the sea floor
- BGS Soil Parent Material Model, 1 km
- BGS offshore factor map, Quaternary deposits summary lithologies
- BGS offshore factor map, Quaternary thickness
- Bathymetrical Survey of the Scottish Fresh-Water Lochs, areas of lakes before their dams, read by hand
- CHELSA v2.1 monthly climatologies 1981-2010 (tas, tasmin, tasmax, pr, rsds)
- CHELSA-TraCE21k v1.0 monthly tasmin/tasmax/pr, glacier extent and palaeo-DEM
- COSMOS-UK: daily and sub-daily hydrometeorological and soil moisture data
- Climate of each century of the last 21,000 years by month, 1 km (CHELSA-TraCE21k)
- Climate of the last 120,000 years by month, half a degree wide (Beyer, Krapp and Manica 2020), as released for pastclim
- Copernicus DEM GLO-30 Public (1 arc-second DSM)
- DHM25 / 200 m, height model of Switzerland
- Environment Agency LIDAR Composite DTM 2022, 1 m, averaged to 10 m
- GEBCO 2024 Grid, sea floor heights
- HadUK-Grid v1.3.0.ceda 1 km monthly 30-year climatology 1981-2010
- HadUK-Grid v1.3.2.ceda: monthly rain at 5 km, 1950 to 2025
- HydroLAKES v1.0 lake polygons (10 ha and larger)
- MeteoSwiss climate normals on a 1 km grid, temperature and precipitation, 1961-1990 and 1991-2020
- OS Open Names (named places; here, names of water bodies)
- OS Open Rivers (watercourse links with form and name)
- OS Terrain 50 (ASCII grid, 10 km tiles)
- OS Terrain 50, smoothed by wold to pixels of 12.5 m
- OS VectorMap District: surface water and tidal water areas
- PALTIDE, sea level and tides around Britain by thousand years since 21,000 years ago
- River Habitat Survey, survey details and summary results
- TerraClimate v1.1: monthly climate, about 4 km, 1950 to last year
