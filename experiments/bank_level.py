"""What water the River Habitat Survey's bank heights were measured from, and the correction to mean flow.

uv run --with openpyxl python experiments/bank_level.py data/raw/rhs/rhs_survey_details.zip out/gb/natural

The survey gives its date and the depth of the water, d. If the river then carried a share q of its mean flow, water at mean flow stands
d (q^-f - 1) higher, and the bank is that much lower over it. f = 0.40 is depth against flow at one station (Leopold and Maddock 1953, p. 9).
Do the dates give q? If they do, depth should follow the flow expected for the month (average climate of the site's cell, wold's soil store,
a drainage time of 45 days) with a slope near f, across surveys and within sites surveyed twice. They do not, so q stays a range."""

import json
import sys

import numpy as np
import pandas as pd
from bank_height import BINS, DEPTH, LEFT, RIGHT, WIDTH

import wold
from wold.engine import Engine, Places

F, SHARES = 0.40, (0.2, 0.5, 0.8)  # SHARES: prior, flows at which a river is fit for survey, over the mean
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def expected(clim):
    """Each month's mean flow over the year's, (sites, 12), of ground whose water reaches the river through one store."""
    n = len(clim["tas"])
    one = np.ones((n, 1))
    p = Places([str(i) for i in range(n)], ["lower_slope"], one, one, 50.0 * one, 0.0 * one, np.full((n, 1), "silt_loam"))
    e = Engine(p, ["fine"], ["simple"], ["off"], cover="grass")
    for _ in range(12):  # settles: the soil starts full and the ground empties in months
        before, out = e.books.copy(), []
        for m in range(12):
            e.month(*(clim[k][None, :, m] for k in ("tas", "pr", "pet")))
            out.append((e.books - before)[0, :, 3])
            before = e.books.copy()
    q = np.stack(out, -1) / DAYS
    return q / (q @ DAYS / DAYS.sum())[:, None]


def easting(ref):
    a, b = (ord(c) - 65 - (c > "I") for c in ref[:2])
    e, n = ((a - 2) % 5) * 5 + b % 5, 19 - a // 5 * 5 - b // 5
    k = (len(ref) - 2) // 2
    return (e * 1e5 + int(ref[2:2 + k]) * 10 ** (5 - k), n * 1e5 + int(ref[2 + k:]) * 10 ** (5 - k))


def slope(x, y, group=None):
    """Least squares slope and its 95 % range; within groups if given."""
    if group is not None:
        x, y = (v - pd.Series(v).groupby(group).transform("mean").to_numpy() for v in (x, y))
        dof = len(x) - len(np.unique(group)) - 1
    else:
        x, y, dof = x - x.mean(), y - y.mean(), len(x) - 2
    b = x @ y / (x @ x)
    return b, 1.96 * np.sqrt(((y - b * x) ** 2).sum() / dof / (x @ x))


def main():
    import zipfile

    with zipfile.ZipFile(sys.argv[1]) as z, z.open(z.namelist()[0]) as f:
        d = pd.read_excel(f, sheet_name="Data")
    for c in (LEFT, RIGHT, WIDTH, DEPTH):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["month"] = pd.to_datetime(d["SURVEY_DATE"], dayfirst=True, errors="coerce").dt.month
    ok = (d[[LEFT, RIGHT, WIDTH, DEPTH]] > 0).all(axis=1) & (d[WIDTH] < 200) & (d[[LEFT, RIGHT]] < 15).all(axis=1) & d["month"].notna()
    ok &= d["NGR_SITE"].astype(str).str.fullmatch(r"[A-HJ-Z]{2}(\d\d){3,5}")
    d = d[ok].copy()
    xy = np.array([easting(r) for r in d["NGR_SITE"]])
    m = json.loads(open(f"{sys.argv[2]}/open/manifest.json").read())
    tile = wold.fetch(m["bounds"], "open", sys.argv[2])
    row, col = ((m["bounds"][3] - xy[:, 1]) // m["res"]).astype(int), ((xy[:, 0] - m["bounds"][0]) // m["res"]).astype(int)
    inside = (row >= 0) & (row < m["shape"][0]) & (col >= 0) & (col < m["shape"][1])
    d, row, col = d[inside], row[inside], col[inside]
    clim = {k: tile.fields[k][row, col] for k in ("tas", "pr", "pet")}
    good = np.isfinite(clim["pet"]).all(-1) & np.isfinite(clim["pr"]).all(-1)
    d, clim = d[good].reset_index(drop=True), {k: v[good].astype(float) for k, v in clim.items()}
    month = d["month"].to_numpy(int) - 1
    at = np.arange(len(d))
    d["share"], d["bank"] = expected(clim)[at, month], d[[LEFT, RIGHT]].mean(axis=1)
    kept = ((d["LEFT_BTH_EQUALS_BFH"] == "YES") & (d["RIGHT_BTH_EQUALS_BFH"] == "YES") & d["HMS_CLASS"].isin([1, 2])).to_numpy()
    print(f"{kept.sum()} banks kept for the height line; surveys May to October {d['month'][kept].between(5, 10).mean():.0%}")
    print(f"expected flow in the survey's month over the year's mean: median {np.median(d['share'][kept]):.2f}, middle 80 % {np.quantile(d['share'][kept], .1):.2f} to {np.quantile(d['share'][kept], .9):.2f}")

    lx, ld, lw = np.log(d["share"].to_numpy()), np.log(d[DEPTH].to_numpy()), np.log(d[WIDTH].to_numpy())
    print("\nchecks: slope of log depth on log expected flow (0.40 if the season is all that differs)")
    X = np.stack([np.ones(len(d)), lw, lx, np.log(clim["pr"].sum(-1))], -1)
    b, *_ = np.linalg.lstsq(X, ld, rcond=None)
    s2 = ((ld - X @ b) ** 2).sum() / (len(d) - 4)
    print(f"  across {len(d)} surveys, given width and rain: {b[2]:+.2f} +- {1.96 * np.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2]):.2f}")
    site = d["SITE_ID"].astype(str)
    twice = (site.map(site.value_counts()) > 1).to_numpy()
    g = site[twice].to_numpy()
    for what, y in (("depth", ld), ("bank height", np.log(d["bank"].to_numpy()))):
        v, e = slope(lx[twice], y[twice], g)
        print(f"  within {len(np.unique(g))} sites surveyed more than once, {what}: {v:+.2f} +- {e:.2f}")

    k = d[kept]
    bank, width, depth = (k[c].to_numpy() for c in ("bank", WIDTH, DEPTH))
    print("\nm that water at mean flow stands above the water surveyed, if the survey met a flow of ... of the mean; share of the bank's height")
    print("width       n    bank   depth   " + "   ".join(f"{q:>12.1f}" for q in SHARES))
    for lo, hi in BINS:
        w = (width >= lo) & (width < hi)
        cells = [np.median(depth[w]) * (q**-F - 1) for q in SHARES]
        print(f"{lo:3d}-{hi:<3d} m {w.sum():5d} {np.median(bank[w]):6.2f} {np.median(depth[w]):6.2f}   " + "   ".join(f"{c:5.2f} ({c / np.median(bank[w]):4.0%})" for c in cells))


if __name__ == "__main__":
    main()
