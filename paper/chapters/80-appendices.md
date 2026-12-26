## Appendix A. Every rule

Made from the records that the code is tested against, in the order of the code. `experiments/` and `checks/` name files that hold how a rule was made, with what was expected and what came out.

{{rules}}

## Appendix B. Every number

{{numbers}}

The same tables, as CSV, are in `paper/tables/`.

## Appendix C. Every data source, with its licence and credit

{{data}}

## Appendix D. Versions, inputs and reproduction

| What | Where | Terms |
|---|---|---|
| code, version 0.1.0 | <https://github.com/FergusFettes/wold>; to be on PyPI as <https://pypi.org/project/wold/>, not there yet on 26 December 2026 | Apache 2.0 |
| national tiles, 1 km | <https://huggingface.co/datasets/fergusfettes/wold-gb>, tag `v1`, folder `natural` | CC BY 4.0, with the credits of ten sources |
| national river lines | the same, folder `rivers` | CC BY 4.0, with the credits of six sources: OS Terrain 50, OS Open Rivers, HadUK-Grid averages and monthly rain, BGS Geology 625k, River Habitat Survey |
| this report and its supplement | `paper/` in the code's repository | not yet set apart from the code's. CC BY 4.0 is proposed, and waits for the author |

The credits in full are in Appendix C and in the `LICENSE` file beside the data. Peat grown through time and the runs with trees are not published as data; their numbers are in the figures' CSV files and the experiment records.

**Software described.** This report describes the wold 0.1.0 source tree shipped with it. The code, configuration and data versions of the individual runs matter more for a score than the report version.

**Frozen evaluation.** The scores in chapters 1 and 10 are the recorded evaluation of the earlier model tagged `report-1` (commit `e07dedc8e5e597a854ce7eddcc1e817ce8364e7c` in the rewritten history). The run record at `2fb40e4cbcf49905bea18aaa278af6b6663c5f35` has identical model source and the check-data changes. The public table of scores is `checks/freeze.yaml`. The internal `checks/test_halves.yaml` records the earlier looks and original commit IDs. The fine grid, deep and thin stores, and later defaults have their own evidence where discussed. The frozen scores do not measure them; section 2.5 lists each with its evidence. The tree results of 11.2 are older than the freeze. They are summaries kept from earlier versions of wold's water and of weald's tree rules, and cannot be made again from this version.

| Data | Name | Mark, the start of its sha256 |
|---|---|---|
| the store, 1 km squares of Great Britain | `gb-68f4a91/natural` | 88d0901fa0ea (`open/manifest.json`) |
| the river lines | `rivers/britain-recorded-3f8ee24f.npz` | 42889e6ad168 |
| peat grown through time | `peat-nation-68f4a91/nation-washes-3.0-lakes.npz` | 532feacf4929 |
| the ground and sea it grew on | `peat-nation-68f4a91/in-sea-open.npz` | 99314df84da7 |

| What to reproduce | Inputs and command | Access |
|---|---|---|
| This document and the provenance tables | `uv run --locked python scripts/paper.py` | Public source copy |
| Report PDF and supplementary files | See `paper/README.md` | Public source copy and the listed render tools |
| Software tests | `uv run --locked pytest -q` | Public source copy, made-up fixtures |
| Scores, parts dropped, bog spread figures | `uv run --with matplotlib python scripts/figures.py OUT scores dropped spread` | Frozen tables and experiment summaries in public source |
| Habitats, river lines, bogs through time figures | Run `scripts/figures.py OUT habitats rivers bogs` with Matplotlib | Matching national store, river lines and peat run named above |
| Coast and valley figures | Run `scripts/figures.py OUT coast valley` with Matplotlib | Matching national store and raw maps under `WOLD_RAW_PATH` |
| Store | `wold recut STORE --out NEW` | Store manifest and the raw maps it names |
| River lines | In Python, `wold.rivers.cut(raw, waits="recorded")` | Raw maps and recorded flow inputs |
| Building part of an observational check | `wold cards 2.4 --build`, for example | Required observations and splits, where access is available |

**What the public copy leaves out.** Some figures require inputs beyond the plotted PNGs and summary CSVs. In particular the CSV beside a map may give totals or a transect only. Individual soil pits, some historical climate runs, and the test and sealed observations stay outside the export. Published scores for those checks are evidence records. An experiment may refer to a withheld script or input. Its command and access are given in the source record when available.

Test parts are not to be scored again: this report has used its look at them. `--build` leaves them shut; the tag `report-1` has no such flag, and its plain `wold cards` opens them.

**One check was altered after the frozen run.** 1.6 scored the river's bed as each pixel has it, 0.78 m, which is the score in this report. The store has beds evened along the river, which gave 0.66 m in the same run, and the check now scores those. It fails either way.

## Appendix E. Words

| Word | Meaning here |
|---|---|
| base status | how limy the ground is, a score from 0, acid, to 1, chalk |
| bog, fen | peat fed by rain alone; peat fed by a river or springs |
| BP | years before 1950 |
| building part, test part, sealed part | places dealt by chance to make rules on, to score them on, and to leave shut |
| conductivity | how fast water moves through ground, m a day or m/s |
| drought index | water that roots drew over water they wanted, 0 to 1, in months of 5.5 °C or more; 1 is no drought |
| gleyed | of soil: wet long enough each year to lose its rust colour |
| judged by | what a check measures wold against: the yardstick |
| habitat | one of eight kinds of ground in a square, by height over the stream and slope |
| look | one scoring of a test part |
| middle | the median |
| peat on both rulers | how much of the mapped peat is found, and how much of what is named is right |
| potential evaporation | what well-watered short grass would lose, by a formula, mm |
| scour | a flood strips the ground and its trees |
| specific yield | the share of the ground's volume that drains when the water falls |
| store | the file that holds every square's ground and climate |
| transmissivity | how much water a metre's width of ground passes sideways, m² a day |
| trial places | twelve squares of 1 km used to try rules with trees |
| wetness | the share of roots that lie below the water |
