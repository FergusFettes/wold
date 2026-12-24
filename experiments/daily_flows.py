"""Flashiness and slow flow of the build gauges against the share of tight ground in their basins (daily_flows.yaml).

uv run python experiments/daily_flows.py STORE BASINS.npz LANDIS_FOLDER     under a minute; the first run fetches for some minutes

Days are kept in data/raw/nrfa/daily_build.npz, which git ignores: the archive's terms do not let its flows be passed on, nor kept for over 30 days.
Fetched on 2026-12-23: delete by 2027-01-22."""

import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from wold.history.guard import BRITAIN
from perched import by_pit, ground, kept, kind, shares
from scipy.stats import rankdata, spearmanr
from wet_ground import ROOT

from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch

URL = "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?format=json-object&data-type=gdf&station={}"
DAYS = np.arange("2000-01-01", "2025-01-01", dtype="datetime64[D]")


def one(gauge: str) -> np.ndarray:
    with urllib.request.urlopen(urllib.request.Request(URL.format(gauge), headers={"User-Agent": "wold"}), timeout=90) as r:
        s = json.load(r)["data-stream"]
    out = np.full(len(DAYS), np.nan, "f4")
    for t, v in zip(s[::2], s[1::2], strict=True):
        if v is not None and "2000" <= t[:4] <= "2024":
            out[(np.datetime64(t[:10]) - DAYS[0]).astype(int)] = v
    return out


def slow(q: np.ndarray) -> float:
    """The base flow index: lows of five-day blocks, those under 1/0.9 of both neighbours joined by a line."""
    n = len(q) // 5
    block = q[: n * 5].reshape(n, 5)
    ok = np.isfinite(block).all(1)
    low = np.where(ok, np.where(np.isfinite(block), block, np.inf).min(1), np.nan)
    at = np.arange(n) * 5 + np.where(np.isfinite(block), block, np.inf).argmin(1)
    turn = np.r_[False, (0.9 * low[1:-1] < low[:-2]) & (0.9 * low[1:-1] < low[2:]), False]
    if turn.sum() < 20:
        return np.nan
    t = np.arange(at[turn][0], at[turn][-1] + 1)
    line, seen = np.interp(t, at[turn], low[turn]), q[t]
    k = np.isfinite(seen)
    return np.minimum(line, seen)[k].sum() / seen[k].sum()


def places(d, f) -> np.ndarray:
    """The square of the store each cell of the basins is, found by its climate, which comes from the same grid."""
    key = lambda t, p: np.ascontiguousarray(np.concatenate([t, p], 1).astype("f4").round(3) + 0.0).view("V96").ravel()  # noqa: E731
    mine, theirs = key(d["tas"], d["pr"]), key(f["tas"].reshape(-1, 12), f["pr"].reshape(-1, 12))
    first = {v.tobytes(): i for i, v in enumerate(theirs)}
    at = np.array([first.get(v.tobytes(), -1) for v in mine])
    dry = ~np.isfinite(d["pr"]).all(1)
    print(f"cells found by their climate: {np.mean(at[~dry] >= 0):.1%} of {(~dry).sum()}, {dry.sum()} without any")
    return at


def main(store: str, path: str, landis: str) -> None:
    d = np.load(path)
    build = {r["id"] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in build for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    kept_in = ROOT / "data/raw/nrfa/daily_build.npz"
    if not kept_in.exists():
        with ThreadPoolExecutor(3) as ex:
            np.savez_compressed(kept_in, id=ids, q=np.stack(list(ex.map(one, ids))))
    z = np.load(kept_in)
    q = z["q"][[list(z["id"]).index(i) for i in ids]].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    f = fetch(BRITAIN, "open", store).fields
    enum = lambda v, names: np.array(names)[np.nan_to_num(v).astype(int)]  # noqa: E731
    at, rows = ground(kept(Path(landis)), f)
    s = shares(kind(enum(f["superficial_class"][at[:, 0], at[:, 1]], SUPERFICIAL), enum(f["bedrock_class"][at[:, 0], at[:, 1]], BEDROCK)), by_pit(rows)[0] < 999)
    rock = enum(d["bedrock_class"], BEDROCK)
    tight = share @ np.array([s.get(v, s[""]) for v in kind(enum(d["superficial_class"], SUPERFICIAL), rock)])
    rain, slope = (share @ np.nan_to_num(v) for v in (d["pr"].astype(float).sum(1), f["slope"].ravel()[places(d, f)].astype(float)))
    known = np.stack([share @ (rock == "chalk"), share @ (rock == "limestone"), np.log(rain), np.log(km2.sum(1)), slope], 1)
    whole = np.isfinite(q).mean(1) > 0.6
    change = np.abs(np.diff(q, axis=1))
    flash = np.log(np.nansum(change, 1) / np.nansum(np.where(np.isfinite(change), q[:, 1:], np.nan), 1))
    base = np.array([slow(v) for v in q])
    basin = np.array([int(i) // 1000 for i in ids])
    for title, more in (("all", whole), ("no chalk or limestone over a fifth", whole & (known[:, :2].sum(1) < 0.2))):
        print(f"{title}: {more.sum()} gauges, tight share {np.percentile(tight[more], [10, 50, 90]).round(2)}")
        for name, y in (("slow share", base), ("flashiness, log", flash)):
            on = more & np.isfinite(y)
            X = np.column_stack([np.ones(on.sum()), known[on]])
            fold = np.unique(basin[on], return_inverse=True)[1] % 6

            def left_out(a, v):
                out = np.zeros(len(v))
                for i in range(6):
                    out[fold == i] = a[fold == i] @ np.linalg.lstsq(a[fold != i], v[fold != i], rcond=None)[0]
                return out

            rest, t = y[on] - left_out(X, y[on]), tight[on] - left_out(X, tight[on])
            better = y[on] - left_out(np.column_stack([X, tight[on]]), y[on])
            names, r = np.unique(basin[on]), np.random.default_rng(0)
            rows_of = {b: np.flatnonzero(basin[on] == b) for b in names}
            draws = [np.corrcoef(rankdata(rest[j]), rankdata(t[j]))[0, 1] for j in (np.concatenate([rows_of[b] for b in r.choice(names, len(names))]) for _ in range(500))]
            print(f"  {name:16s} with tight share alone {spearmanr(tight[on], y[on]).statistic:+.2f}; over the rivals {spearmanr(t, rest).statistic:+.2f}, nine in ten of redrawn basins {np.quantile(draws, [0.05, 0.95]).round(2)}; error left out {np.sqrt(np.mean(rest**2)):.3f} without, {np.sqrt(np.mean(better**2)):.3f} with; spread {y[on].std():.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
