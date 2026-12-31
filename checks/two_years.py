"""3.17 The year's water, worked twice: the river map's formula (`habitat.runoff`) and the engine's soil, from the same rain and air (experiments/dry_year.yaml, issue 207).

The marks belong to the store gb-01851de, where the gaps are 113, 43 and 8 mm. Another store deals other squares: gb-a1ade48-coast gives 117 under 800 mm, 3 from its mark.
The engine is worked on grass, nearer to land without people than ploughed fields are, so part of the gap is today's farming and no fault.

Run by name, on no scorecard: uv run python checks/two_years.py     (WOLD_RAW_PATH and WOLD_GB_STORE set; under a minute). It opens no gauge."""

import datetime
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from engine_rivers import NETWORK, STORE, sent  # noqa: E402

MOST = {"under 800 mm": (0, 800, 120.0), "800 to 1500 mm": (800, 1500, 50.0), "over 1500 mm": (1500, np.inf, 20.0)}  # rain, and the most they may be apart, mm a year
CHECK = dict(
    id="3.17", mark="the two years no further apart than when first told: 120 mm under 800 mm of rain, 50 to 1500, 20 over it. It guards; it does not say that either is right",
    data=[], licence="Open Government Licence v3 (land, rivers, weather)", kind="open", expected="PASS, by how it was set, from 113, 42 and 8 mm on another 1,000 squares", levels=["full"], minutes=1,
)
MANY, SEED = 1000, 207


def apart(formula, engine, rain) -> dict[str, tuple[int, float, float]]:
    """By rain: squares, the formula's mean and the engine's, mm a year."""
    out = {}
    for k, (lo, hi, _) in MOST.items():
        on = (rain >= lo) & (rain < hi)
        out[k] = (int(on.sum()), float(formula[on].mean()), float(engine[on].mean())) if on.any() else (0, np.nan, np.nan)
    return out


def held(told: dict) -> bool:
    """Every band has squares, and is no further apart than MOST lets it be."""
    return all(n > 0 and abs(a - b) <= MOST[k][2] for k, (n, a, b) in told.items())


def dealt():
    """MANY squares by lot: their air by the sun, their recorded years and the store's places."""
    from wold.engine.site import read_cells
    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from wold.sources import Raw
    from wold.sources.climate import sunny
    from wold.sources.records import haduk_years
    from wold.store import fetch, load_manifest

    for p in (STORE, NETWORK):
        if not p.exists():
            raise FileNotFoundError(p)
    f, raw = fetch(BRITAIN, "open", STORE).fields, Raw.default(download=False)
    pet = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float)))
    dry = [not c["treeless"] for c in load_manifest(STORE, "open")["classes"]]
    ok = np.isfinite(pet).all(-1) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["tas"]).all(-1) & (np.nan_to_num(f["site_fraction[class]"])[..., dry].sum(-1) > 0.9)
    row, col = np.divmod(np.sort(np.random.default_rng(SEED).choice(np.flatnonzero(ok), MANY, replace=False)), ok.shape[1])
    air = f["tas"][row, col].astype(float), f["pr"][row, col].astype(float), pet[row, col].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (ok.shape[0] - 1 - row) * 1000 + 500.0, f["dtr"][row, col].astype(float))
    p, _ = read_cells(STORE, BRITAIN, row, col, evaporation="warmth")  # tells bog from fen in the store; the air is by the sun
    return air, years, replace(p, to_channel=to_channel(NETWORK, np.c_[row, col]))


def run(level, data):
    from wold import habitat
    from wold.engine import Engine

    air, years, p = dealt()
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    told = apart(habitat.runoff(*air[1:]), sent(e, air, years).sum(1), air[1].sum(1))
    gap = {k: a - b for k, (_, a, b) in told.items()}
    return dict(value=gap["under 800 mm"], unit="mm a year, the formula's less the engine's, under 800 mm of rain", n=MANY, passed=held(told), parts={k: {"squares": n, "formula": a, "engine": b} for k, (n, a, b) in told.items()})


if __name__ == "__main__":
    from wold import cards

    root = Path(__file__).parent
    r = cards._run(Path(__file__), "full", root / "data", "")
    print(r.pop("trace", ""), r)
    if r["state"] not in ("NOT RUN", "BROKEN"):
        commit = (cards._git(root, "rev-parse", "--short", "HEAD") or "").strip() + ("+" if cards._git(root, "status", "--porcelain", "--", "../src") else "")
        cards.keep(root, CHECK["id"], r | {"date": datetime.date.today().isoformat(), "wold": commit})
