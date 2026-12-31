"""Whose fault are the dry rivers: the table's or the roots'? (deep_climb.yaml)

uv run python experiments/deep_climb.py STORE BASINS.npz NRFA_FOLDER LINES.npz    # basins under 800 mm of rain, at most 40 squares each; under a minute; WOLD_RAW_PATH set

Two roots, two tables. What leaves the soil for the table, what climbs back, and what the stream gets, mm by month; then the soil's own water sent through one store of each length of days."""

import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from grass_roots import under  # noqa: E402

ARMS, TABLES, WAITS = ("forest", "cover/climb"), {"as it is": {}, "by rock": {"rock_table": True}}, (45, 90, 180, 365, 730)


def run(job):
    arm, how, p, air, (at, off) = job
    e, (tas, pr, pet), n = under(arm)(p, ["detailed"], ["simple"], ["off"], cover="grass", **how), air, len(off["tas"])
    out = np.zeros((3, n, *tas.shape))  # to the table, climbs, to the stream
    for y in range(-3, n):
        k = max(y, 0)
        for m in range(12):
            was = e.books[0, :, 3].copy()
            f = e.month((tas[:, m] + off["tas"][k][at, m])[None], (pr[:, m] * off["pr"][k][at, m])[None], (pet[:, m] * off["pet"][k][at, m])[None])
            if y >= 0:
                out[:, y, :, m] = *((np.nan_to_num(f[w][0]) * p.area).sum(-1) / p.area.sum(-1) for w in ("recharge", "risen")), e.books[0, :, 3] - was
    return out


def wait(net, days):
    """`net` (years, basins, 12) through one store that empties over `days`; the first year run three times to settle."""
    a, held, out = np.exp(-30.4 / days), np.zeros(net.shape[1]), np.zeros(net.shape)
    for y in [0, 0, 0, *range(len(net))]:
        for m in range(12):
            held = held + net[y, :, m]
            out[y, :, m] = held * (1 - a)
            held = held * a
    return out.mean(0)


def main(store, basins, folder, lines):
    import engine_flow as ef
    from daily_flows import places
    from sun_wind_evaporation import forms

    from wold.engine.site import read_cells
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from wold.sources import Raw
    from wold.sources.records import haduk_years
    from wold.store import fetch

    d, ids, share = ef.basins(basins)
    f, raw = fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at, pet = places(d, f), forms(raw, f)["FAO 56"].reshape(-1, 12)
    dry = np.nansum(share * np.nan_to_num(d["pr"]).sum(1), 1) < 800
    share, ids = share[dry], [i for i, k in zip(ids, dry, strict=True) if k]
    draw, keep = np.random.default_rng(0), np.zeros(share.shape, bool)
    for i, v in enumerate(share):
        keep[i, draw.permutation(np.flatnonzero(v > 0))[:40]] = True
    share = share * keep
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1)]
    row, col = np.divmod(at[use], 660)
    air = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    p, _ = read_cells(store, BRITAIN, row, col)
    p = replace(p, to_channel=to_channel(lines, np.c_[row, col]))
    total = {}
    for r in csv.DictReader((Path(folder) / "monthly_build.csv").open()):
        total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    real = np.array([[np.mean(total[i, m]) for m in range(12)] for i in ids])
    k = [str(int(i)) for i in d["id"]]
    flow = real.mean(1) * 31557.6 / np.array([d["km2"][k.index(i)].sum() for i in ids])  # mm a year
    real /= real.mean(1, keepdims=True)
    swing = lambda v: v[:, [11, 0, 1]].mean(1) / v[:, 5:8].mean(1)  # noqa: E731
    out = lambda v: np.log(swing(np.maximum(v / v.mean(1, keepdims=True), 1e-6)) / swing(real))  # noqa: E731
    say = lambda v: " ".join(f"{x:5.1f}" for x in v.mean(0)) + f" | {v.sum(1).mean():.0f}"  # noqa: E731
    jobs = [(a, t) for t in TABLES for a in ARMS]
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(jobs, pool.map(run, [(a, TABLES[t], p, air, years) for a, t in jobs]), strict=True))
    print(f"{len(ids)} basins under 800 mm, {len(use)} squares; mm a month over the basins, January to December | year")
    for a, t in jobs:
        v = np.einsum("bs,ysmk->ybmk", w, np.moveaxis(got[a, t], 0, -1))
        print(f"table {t}, {a}")
        for k, what in enumerate(("to the table", "climbs", "to the stream")):
            print(f"  {what:14s}{say(v[..., k].mean(0))}")
        miss = v[..., 2].mean(0).sum(1) - flow
        rng = np.random.default_rng(0)
        few = np.quantile([np.median(miss[rng.integers(len(ids), size=len(ids))]) for _ in range(1000)], [0.05, 0.95]).round()
        print(f"  yearly flow less the measured {np.median(flow):.0f}, middle basin: {np.median(miss):+.0f} mm ({few[0]:+.0f} to {few[1]:+.0f}); size of the miss {np.median(np.abs(miss)):.0f}")
        print(f"  winter over summer, over the measured: {np.exp(np.median(out(v[..., 2].mean(0)))):.2f}")
        if t == "as it is":
            net = v[..., 0] - v[..., 1]
            print("  to the table less climb, through one store of days:", ", ".join(f"{n} {np.exp(np.median(out(q))):.2f}, month out {np.median(np.abs(np.maximum(q / q.mean(1, keepdims=True), 0) - real).mean(1)):.2f}" for n in WAITS for q in [wait(net, n)]))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main(*sys.argv[1:])
