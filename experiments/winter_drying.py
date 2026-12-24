"""Water lost from topsoil on dry winter days at COSMOS-UK stations, by how likely the ground is tight (winter_drying.yaml).

uv run python experiments/winter_drying.py STORE LANDIS_FOLDER SITES.json CACHE     about a minute; the first run fetches"""

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from wold.history.guard import BRITAIN
from perched import by_pit, ground, kept, kind, shares
from pyproj import Transformer
from scipy.stats import spearmanr

from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch

NAMES = ("cosmos_vwc", "d86_75m", "precip", "pe")
URL = "https://cosmos-api.ceh.ac.uk/collections/1D/locations/{}?datetime=2015-01-01T00:00:00Z/2025-12-31T00:00:00Z&parameter-name=" + ",".join(NAMES)
DRY_MM, WET_MM, DAYS = 0.5, 5.0, 4


def daily(name: str, folder: Path) -> pd.DataFrame | None:
    p = folder / f"{name}.json"
    if not p.exists():
        with urllib.request.urlopen(urllib.request.Request(URL.format(name), headers={"User-Agent": "wold"}), timeout=60) as r:
            p.write_bytes(r.read())
    out = {}
    for c in json.loads(p.read_text())["coverages"]:
        for k, v in c["ranges"].items():
            out[k] = pd.Series(np.array(v["values"], float), pd.to_datetime(c["domain"]["axes"]["t"]["values"]).tz_localize(None).normalize())
    d = pd.DataFrame(out)
    return d.asfreq("D") if set(NAMES) <= set(d) else None


def spells(d: pd.DataFrame) -> np.ndarray:
    """(spells, DAYS): mm lost each dry day, less evaporation. Day one is the first day under DRY_MM, against the wet day before."""
    depth = d["d86_75m"].rolling(5, center=True, min_periods=1).median()
    rain, wet, pe, month = (np.asarray(v) for v in (d["precip"], d["cosmos_vwc"], d["pe"], d.index.month))
    deep, out = np.asarray(depth), []
    for i in range(2, len(d) - DAYS):
        if month[i] in (11, 12, 1, 2, 3) and rain[i - 2: i].sum() >= WET_MM and rain[i - 1] >= DRY_MM and (rain[i: i + DAYS] < DRY_MM).all():
            loss = -np.diff(wet[i - 1: i + DAYS]) / 100 * deep[i] * 10 - pe[i: i + DAYS]
            if np.isfinite(loss).all():
                out.append(loss)
    return np.array(out).reshape(-1, DAYS)


def main(store: str, landis: str, sites: str, cache: str) -> None:
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True)
    f = fetch(BRITAIN, "open", store).fields
    enum = lambda k, names, r, c: np.array(names)[np.nan_to_num(f[k][r, c]).astype(int)]  # noqa: E731
    at, rows = ground(kept(Path(landis)), f)
    s = shares(kind(enum("superficial_class", SUPERFICIAL, *at.T), enum("bedrock_class", BEDROCK, *at.T)), by_pit(rows)[0] < 999)
    here = [q for q in json.loads(Path(sites).read_text()) if q["soil"] == "Mineral soil"]
    with ThreadPoolExecutor(4) as ex:
        days = list(ex.map(lambda q: daily(q["id"], folder), here))
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform([q["lon"] for q in here], [q["lat"] for q in here])
    r, c = 1229 - (np.array(y) // 1000).astype(int), (np.array(x) // 1000).astype(int)
    k = kind(enum("superficial_class", SUPERFICIAL, r, c), enum("bedrock_class", BEDROCK, r, c))
    table = []
    for q, d, g in zip(here, days, k, strict=True):
        if d is None or len(z := spells(d)) < 10:
            continue
        w = d["cosmos_vwc"]
        winter = w[w.index.month.isin((12, 1, 2))]
        table.append((q["id"], g, s.get(g, s[""]), len(z), *z.mean(0), z[:, 1:].mean(1).std() / np.sqrt(len(z)), winter.median() / w.quantile(0.95), d["d86_75m"].median(), w.quantile(0.95)))
    t = pd.DataFrame(table, columns=["id", "ground", "tight", "spells", "d1", "d2", "d3", "d4", "se", "full", "depth", "wettest"])
    late = t[["d2", "d3", "d4"]].mean(1)
    print(f"{len(t)} of {len(here)} stations; sensed to {t.depth.median():.0f} cm; loss less evaporation, mm a day, middle station: day 1 {t.d1.median():.2f}, 2 {t.d2.median():.2f}, 3 {t.d3.median():.2f}, 4 {t.d4.median():.2f}")
    for name, v in (("loss on day 1", t.d1), ("loss on days 2 to 4", late), ("winter over wettest", t.full)):
        a = spearmanr(t.tight, v)
        print(f"  tight share with {name}: {a.statistic:+.2f} (luck gives as much {a.pvalue:.0%} of the time)")
    for name, on in (("tight share over 0.45", t.tight > 0.45), ("0.25 to 0.45", (t.tight > 0.25) & (t.tight <= 0.45)), ("under 0.25", t.tight <= 0.25)):
        if on.any():
            print(f"  {name}, {on.sum()} stations: day 1 {t.d1[on].median():.2f}, days 2 to 4 {late[on].median():.2f}, quarters {np.percentile(late[on], [25, 75]).round(2)}; winter over wettest {t.full[on].median():.2f}")
    print(t.assign(late=late).sort_values("late")[["id", "ground", "tight", "spells", "d1", "late", "se", "full", "depth", "wettest"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
