"""The engine's soil water against COSMOS-UK, by month, 2015-2022: the yearly cycle, and dry years against wet. Report only.

uv run python experiments/moisture_check.py out/cosmos --store out/gb/natural     (WOLD_RAW_PATH set)
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from wold.engine import Engine, site
from wold.sources import Raw
from wold.sources.records import terraclimate

URL = "https://cosmos-api.ceh.ac.uk/collections/1D/locations/{}?datetime=2015-01-01T00:00:00Z/2022-12-31T00:00:00Z&parameter-name=cosmos_vwc"
YEARS = np.arange(2015, 2023)


def with_height(*a, _fetch=site.fetch):
    """The national store predates height over the stream. Only the water table needs it, and that is off here."""
    tile = _fetch(*a)
    tile.fields.setdefault("height_over_stream[class]", np.zeros_like(tile.fields["soil_depth[class]"]))
    return tile


def series(name: str, folder: Path) -> np.ndarray:
    """Monthly mean water content, %, (years, 12); nan where fewer than 20 days were measured."""
    p = folder / f"{name}.json"
    if not p.exists():
        ask = urllib.request.Request(URL.format(name), headers={"User-Agent": "wold"})
        with urllib.request.urlopen(ask, timeout=60) as r:
            p.write_bytes(r.read())
    c = json.loads(p.read_text())["coverages"][0]
    v = pd.Series(np.array(c["ranges"]["cosmos_vwc"]["values"], float), pd.to_datetime(c["domain"]["axes"]["t"]["values"])).dropna()
    g = v.groupby([v.index.year, v.index.month]).agg(["mean", "size"])
    out = np.full((len(YEARS), 12), np.nan)
    for (y, m), r in g.iterrows():
        if r["size"] >= 20 and y in YEARS:
            out[y - YEARS[0], m - 1] = r["mean"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--store", type=Path, required=True)
    a = ap.parse_args()
    site.fetch = with_height
    folder = a.out / "vwc"
    folder.mkdir(parents=True, exist_ok=True)
    sites = json.loads((a.out / "sites.json").read_text())
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    with ThreadPoolExecutor(4) as pool:
        seen = list(pool.map(lambda s: series(s["id"], folder), sites))
    raw, rows = Raw.default(), []
    kept, places = [], []
    for s, v in zip(sites, seen, strict=True):
        point = (s["id"], *to.transform(s["lon"], s["lat"]))
        try:
            site.read([a.store], [point])
        except ValueError as no:
            if "no land" not in str(no):
                raise
            continue
        if np.isfinite(v).sum() >= 48:
            kept.append((s, v))
            places.append(point)
    p, _ = site.read([a.store] * len(places), places)
    met = [terraclimate(raw, s["lon"], s["lat"]) for s, _ in kept]
    levels = ["simple", "fine", "detailed"]
    wood = np.array([("wood" in s["cover"]) or ("forest" in s["cover"]) for s, _ in kept])
    runs = [(soil, cover) for soil in levels for cover in ("off", "grass")]
    e = Engine(p, [r[0] for r in runs], ["off"] * len(runs), [r[1] for r in runs])
    water = []
    for y in range(YEARS[0] - 5, YEARS[-1] + 1):
        i = int(np.flatnonzero(met[0]["years"] == y)[0])
        out = e.year({k: np.broadcast_to(np.stack([m[k][i] for m in met]), (len(runs), len(met), 12)) for k in ("tas", "pr", "pet")}, keep=True)
        if y >= YEARS[0]:
            m = out["months"]
            water.append(m["soil"] + (m["subsoil"] if "subsoil" in m else 0))
    water = np.stack(water)  # years, runs, places, habitats, months
    big = p.area.argmax(1)
    for r, (soil, cover) in enumerate(runs):
        for j, (s, v) in enumerate(kept):
            if (cover == "off") != wood[j]:
                continue
            x = water[:, r, j, big[j]]
            ok = np.isfinite(v)
            xm, vm = np.where(ok, x, np.nan), v
            cx, cv = np.nanmean(xm, 0), np.nanmean(vm, 0)
            ax, av = xm - cx, vm - cv
            z = lambda q: (q - np.nanmean(q)) / np.nanstd(q)  # noqa: E731
            summer = slice(5, 9)
            sx, sv = np.nanmean(ax[:, summer], 1), np.nanmean(av[:, summer], 1)
            good = np.isfinite(sx) & np.isfinite(sv)
            rows.append((soil, s["id"], s["cover"], s["soil"], np.corrcoef(z(cx), z(cv))[0, 1], int(cx.argmin()) + 1, int(cv.argmin()) + 1,
                         np.corrcoef(ax[ok], av[ok])[0, 1], np.corrcoef(sx[good], sv[good])[0, 1] if good.sum() > 3 else np.nan))
    t = pd.DataFrame(rows, columns=["soil", "site", "cover", "ground", "r_cycle", "driest_model", "driest_seen", "r_departures", "r_summers"])
    t.to_csv(a.out / "check.csv", index=False)
    print(f"{len(kept)} sites, {int(wood.sum())} wooded")
    print(t.groupby("soil", sort=False)[["r_cycle", "driest_model", "driest_seen", "r_departures", "r_summers"]].median().round(2).to_string())
    print(t[t.soil == "simple"].groupby("ground")[["r_cycle", "r_departures", "r_summers"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
