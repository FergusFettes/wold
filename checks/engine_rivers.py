"""3.16 The rivers wold's own water table makes, month by month. Check 3.2 reads the river network, which never sees that table (experiments/engine_rivers.yaml).

Run by name, on no scorecard: uv run python checks/engine_rivers.py [build | test]     (WOLD_RAW_PATH and WOLD_GB_STORE set; about a minute a part)"""

import csv
import datetime
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rivers_data import FLOWS, LICENCE, NETWORK, beside, factor, months  # noqa: E402

CHECK = dict(
    id="3.16", mark="the middle river's months within 0.13 of its mean flow; winter over summer within a factor of 1.25, and three in four within 1.5", data=["checks/data/river_gauges.csv", "checks/data/below_towns.csv"], licence=LICENCE,
    kind="split", parts=["build", "test"], expected="FAIL. Build is known: months 0.225 out, winter over summer 1.27, 70 % within 1.5. Test: months 0.21 to 0.24, winter over summer 1.20 to 1.30", levels=["full"], minutes=1,
)
STORE = Path(os.environ.get("WOLD_GB_STORE", Path(__file__).parents[1] / "out/gb-01851de/natural"))
BASINS = NETWORK.parent / "basins.npz"
SETTLE = 3  # years run before any is counted


def squares(d, f) -> np.ndarray:
    """The store's square for each cell of the basins, by its climate, which is of the same grid; -1 where there is none."""
    key = lambda t, p: np.ascontiguousarray(np.concatenate([t, p], 1).astype("f4").round(3) + 0.0).view("V96").ravel()  # noqa: E731
    first = {v.tobytes(): i for i, v in enumerate(key(f["tas"].reshape(-1, 12), f["pr"].reshape(-1, 12)))}
    return np.array([first.get(v.tobytes(), -1) for v in key(d["tas"], d["pr"])])


def sent(e, air, years) -> np.ndarray:
    """What an engine sends its streams less what it takes from them, mm by month, the mean of the recorded years."""
    (tas, pr, pet), (at, off), out = air, years, np.zeros_like(air[0])
    for y in range(-SETTLE, n := len(off["tas"])):
        for m in range(12):
            t, p, v = (off[k][max(y, 0)][at, m] for k in ("tas", "pr", "pet"))
            before = e.books[0, :, 3].copy()
            e.month((tas[:, m] + t)[None], (pr[:, m] * p)[None], (pet[:, m] * v)[None])
            out[:, m] += (y >= 0) * (e.books[0, :, 3] - before) / n
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError(f"the books are {np.abs(e.residual()).max():.1e} mm out")
    return out


def rivers_of(part: str) -> tuple[list[str], np.ndarray]:
    """The gauges of a part with a basin, and their months over their mean flow."""
    on = {r["id"] for r in csv.DictReader(open(Path(__file__).parent / "data/river_gauges.csv")) if r["part"] == part}
    ids = [i for i in (str(int(v)) for v in np.load(BASINS)["id"]) if i in on]
    real = months(part, ids)
    if real is None:
        raise FileNotFoundError(f"{FLOWS}: flows are not kept in git. Run experiments/monthly_flows.py")
    return ids, real / real.mean(1, keepdims=True)


def swing(v) -> np.ndarray:
    return v[:, [11, 0, 1]].mean(1) / v[:, 5:8].mean(1)


def miss(made, real) -> tuple[float, float, float]:
    """Of the middle river: its months' mean error, winter over summer times out; and the share of rivers within 1.5. A river with nothing in summer is out without limit."""
    with np.errstate(divide="ignore"):
        out = factor(np.maximum(swing(np.maximum(made, 1e-12)), 0), swing(real))
    return float(np.median(np.abs(made - real).mean(1))), float(np.median(out)), float((out <= 1.5).mean())


def run(level, data, **engine):
    from wold import habitat, rivers
    from wold.engine import Engine
    from wold.engine.site import read_cells
    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from wold.sources import Raw
    from wold.sources.climate import sunny
    from wold.sources.records import haduk_years
    from wold.store import fetch, load_manifest

    for p in (BASINS, STORE, NETWORK):
        if not p.exists():
            raise FileNotFoundError(p)
    data.file("river_gauges.csv")
    from dataclasses import replace

    ids, real = rivers_of(data.part)
    d, f, raw = np.load(BASINS), fetch(BRITAIN, "open", STORE).fields, Raw.default(download=False)
    mine = {str(int(v)): k for k, v in enumerate(d["id"])}
    share, at = d["km2"][[mine[i] for i in ids]].astype(float), squares(d, f)
    pet = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float))).reshape(-1, 12)
    dry = [not c["treeless"] for c in load_manifest(STORE, "open")["classes"]]
    land = np.nan_to_num(f["site_fraction[class]"][..., dry]).sum(-1).ravel() > 0  # a square that is all water has no table and is left out
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1) & land[at[use]]]
    row, col = np.divmod(at[use], f["elevation"].shape[1])
    air = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    p, _ = read_cells(STORE, BRITAIN, row, col, evaporation="warmth")  # tells bog from fen in the store; the air is `pet`, by the sun
    e = Engine(replace(p, to_channel=to_channel(NETWORK, np.c_[row, col])), ["detailed"], ["simple"], ["off"], cover="grass", **engine)
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    made = w @ rivers.to_year(sent(e, air, years), habitat.runoff(*air[1:]))
    made /= made.mean(1, keepdims=True)

    seen = np.median(rivers_of("build")[1], 0)
    same, flat = (miss(np.broadcast_to(v / v.mean(), real.shape), real) for v in (seen, np.ones(12)))
    month, out, within = miss(made, real)
    again = beside(data, ids, lambda on: dict(zip(("months", "winter_over_summer_times_out", "within_1.5"), miss(made[on], real[on]), strict=True)))
    lean = np.median(made, 0) / np.median(real, 0)
    return dict(value=month, unit="of the mean flow out, middle river's months", n=len(ids), baseline=same[0], passed=month <= 0.13 and out <= 1.25 and within >= 0.75,
                parts={"winter_over_summer_times_out": out, "within_1.5": within, "nothing_in_summer": int((made[:, 5:8].mean(1) <= 0).sum()), "april_over_measured": float(lean[3]), "october_over_measured": float(lean[9]),
                       "same_months_for_all": same, "no_season": flat} | again)


if __name__ == "__main__":
    import numba as nb

    from wold import cards

    nb.set_num_threads(4)
    root, i = Path(__file__).parent, CHECK["id"]
    for part in sys.argv[1:] or ["build"]:
        if part not in CHECK["parts"]:
            raise SystemExit(f"a part is one of {CHECK['parts']}")
        r = cards._run(Path(__file__), "full", root / "data", part)
        print(r.pop("trace", ""), r)
        if r["state"] not in ("NOT RUN", "BROKEN"):
            commit = (cards._git(root, "rev-parse", "--short", "HEAD") or "").strip() + ("+" if cards._git(root, "status", "--porcelain", "--", "../src") else "")
            cards.keep(root, i, r | {"date": datetime.date.today().isoformat(), "wold": commit})
            if part == "test":
                print("looks", cards.look(root, i, part, cards._code(root.parent / "src/wold", Path(__file__))))
