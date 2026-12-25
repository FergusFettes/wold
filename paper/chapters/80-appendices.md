## Appendix A. Every rule

Made from the records that the code is tested against, in the order of the code. `experiments/` and `checks/` name files that hold how a rule was made, with what was expected and what came out.

{{rules}}

## Appendix B. Every number

{{numbers}}

The same tables, as CSV, are in `paper/tables/`.

## Appendix C. Every data source, with its licence and credit

{{data}}

## Appendix D. How to run every score and figure again

**The frozen code** is commit `c4efd11`, tagged `report-1`. The checks were run by commit `deb557c`, which has the same `src/`; its changes are in the data of the checks and are listed at the head of `checks/test_halves.yaml`.

| Data | Name | Mark, the start of its sha256 |
|---|---|---|
| the store, 1 km squares of Great Britain | `gb-68f4a91/natural` | 88d0901fa0ea (`open/manifest.json`) |
| the river lines | `rivers/britain-recorded-3f8ee24f.npz` | 42889e6ad168 |
| peat grown through time | `peat-nation-68f4a91/nation-washes-3.0-lakes.npz` | 532feacf4929 |
| the ground and sea it grew on | `peat-nation-68f4a91/in-sea-open.npz` | 99314df84da7 |

| To run again | Command |
|---|---|
| every check, on its building part | `wold cards --build`, from commit `3942413` on, which has the frozen model and this flag |
| one check | `wold cards 2.4 --build` |
| the suite of tests | `uv run pytest -q` |
| the store | `wold recut STORE --out NEW`, by the settings in its manifest, and it says what differs |
| the river lines | in Python, `wold.rivers.cut(raw, waits="recorded")` |
| an experiment | the first lines of its file in `experiments/` give the command. `river_width.py` and `bogs.py` name older stores, which lack a field for topsoil: read them with `texture_rule="lookup"` |
| this document | `wold provenance paper/tables`, then `uv run python scripts/paper.py` |

**What the public copy leaves out.** `peat_dates`, `peat_sample` and `finer_air` of `experiments/`, which this report cites, hold results from data that may not be passed on, and are not in it. Nor are `perched`, `pits_gley` and `winter_held`, which work on single soil pits; their scores are in this report. Nor is most of `checks/data`, as nearly every table there has test or sealed rows. The tests run on made-up data; the checks do not run without those tables.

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
