# wold — agent instructions

Read these before changing models, parameters, or tests:
- Canonical protocol: [docs/protocol.md](docs/protocol.md)
- House style: [docs/house-style.md](docs/house-style.md)
- Cross-repo exposure ledger: `~/orchestrator/exposure-ledger.md`

## Checks & tests

```sh
uv run pytest
uv run ruff check
uv run ty check src/wold/__init__.py tests/typed_use.py
uv run python scripts/compiled_with.py   # required after editing engine/params.py, engine/days.py or engine/water.py
uv run wold provenance paper/tables      # regenerates paper/tables/
uv run python scripts/paper.py           # rebuilds paper/methods.md from paper/chapters/
```

- Keep water/base conservation (`1e-7`), bit-exact `--split` cutting, `scripts/same.py`, and licence algebra intact at all times.

## Data tiers (check `~/orchestrator/exposure-ledger.md` before opening anything)

- **Tier 1 (`dev-panel`, open & reusable — label results `building`):** scorecard build halves + spent v0.1.0 test halves (`checks/test_halves.yaml`), 6 British bogs, Wicken/Chippenham/Catfield/Boxford/Hunworth + 5 §5.4 floodplains, Dun Fell, Bruntland Burn Scheliga 2015–16 & Blumstock Table II means (11 wells), COSMOS-UK, England Peat Map test half + Rannoch/Breadalbane 100 m test sq, NRFA test gauges.
- **Tier 2 (`shut-confirmation` — DO NOT open or quote until Tier 1 clears, upstream bugs are fixed, and candidate + analysis are frozen):**
  - Bruntland Burn Blumstock Table III & figures; Tetzlaff 2014
  - Allt a' Mharcaidh, Coalburn, Defra DTC, Hafren, Eddleston
  - Yarnton Mead (post-1991 years)
  - NSI test pits, 41 gleyed test sites (`4.1`), 19 WoSIS water-held test profiles (`4.3`)
  - Natural England Priority Habitats test half, Arran & 9 pinewoods 100 m peat, 188 test peat dates
  - British hill wind MIDAS test half + Cairn Gorm (`5.5`), HadUK/MIDAS snow test (`5.7`), EMODnet test half + HOLSEA, 21 buried soils (`acid_ground.yaml`)
- **Tier 3 (`sealed-release` — sacred, release-only):** all 10% `sealed` splits (`--release` only) and Ireland.

## Profiles & ceremony

- Develop new hill/water/peat work on a named `integration` profile (e.g. FAO-56 PET) while keeping the release default pinned until paired coupled and factorial checks (e.g. `sun × history-peat` 2×2) pass.
- Single-commit `building` probes during exploration (no binding stop-guillotines); strict two-commit pre-registered forecast → result for Tier-2/3 confirmation and default changes.
- Original verdicts stay verbatim; log revised bars/bounds as exploratory sensitivity until tested prospectively.
