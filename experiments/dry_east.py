"""Rivers under 800 mm of rain: altered by people, or by wold's soil? (dry_east.yaml)

uv run python experiments/dry_east.py out/rivers/basins.npz [STORE LANDIS_FOLDER]     (under a minute; WOLD_RAW_PATH set)

The archive's notes on the build gauges go to data/raw/nrfa/notes_build.json, which git ignores; fetched 2026-12-23, delete by 2027-01-22."""

import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from autumn_rise import ROOT, nearest, runoff, seen, winter
from river_months import flow
from scipy.stats import spearmanr

from wold import rivers
from wold.sources import Raw

FIELDS = "factors-affecting-runoff,benchmark,lcm2015-cropland,lcm2015-built-up-areas,saar-1991-2020,saar-1961-1990"
URL = "https://nrfaapps.ceh.ac.uk/nrfa/ws/station-info?format=json-object&fields=" + FIELDS + "&station={}"


def note(gauge: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(URL.format(gauge), headers={"User-Agent": "wold"}), timeout=60) as r:
        return json.load(r)["data"][0]


def main(path: str) -> None:
    d = np.load(path)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    kept = ROOT / "data/raw/nrfa/notes_build.json"
    if not kept.exists():
        with ThreadPoolExecutor(3) as ex:
            kept.write_text(json.dumps(dict(zip(ids, ex.map(note, ids), strict=True))))
    notes = json.loads(kept.read_text())
    share = km2 / km2.sum(1, keepdims=True)
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    tas, pr, pet = (share @ np.where(ok[:, None], np.nan_to_num(d[c].astype(float)), 0) / (share @ ok)[:, None] for c in ("tas", "pr", "pet"))
    group = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
    part = np.stack([share[:, group == j].sum(1) for j in range(len(rivers.WAITS))], 1)
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    q = runoff(tas, pr, pet, nearest(Raw.default(download=False), x, y), "off")
    lime = np.array([n in ("chalk", "limestone") for n in rivers.WAITS])
    v = flow(np.array([*rivers.WAITS.values(), np.log(rivers.P["wait_days"])]), q, part, lime)
    months, area = seen(ids), np.array([float(place[i]["area_km2"]) for i in ids])
    gauged = (months * rivers_days()).sum(1) * 86400 / (area * 1e6) * 1000
    rain = pr.sum(1)
    swing, loss = np.log(winter(v) / winter(months)), rain - gauged
    mine = rain - q.sum(1)
    codes = np.array([str(notes[i].get("factors-affecting-runoff") or "") for i in ids])
    bench = np.array([bool(notes[i].get("benchmark")) for i in ids])
    crop, town = (np.array([float(notes[i].get(f"lcm2015-{c}") or 0) for i in ids]) for c in ("cropland", "built-up-areas"))
    clear = bench | (codes == "N")
    print("codes, all 195:", {c: int((codes == c).sum()) for c in sorted(set(codes))}, f"benchmark {bench.sum()}")
    for t, on in (("under 800 mm", rain < 800), ("800 to 1500", (rain >= 800) & (rain < 1500)), ("over 1500", rain >= 1500)):
        print(f"{t}, {on.sum()} gauges")
        for name, g in (("all", rain > 0), ("undisturbed", clear), ("no code given", ~clear & (codes == "")), ("altered", ~clear & (codes != "")), ("of these, effluent", ~clear & (np.char.count(codes, "E") > 0)),
                        ("undisturbed, no chalk or lime", clear & (part[:, :2].sum(1) < 0.2)), ("cropland over half", crop > 0.5), ("cropland under a quarter", crop < 0.25)):
            s = on & g
            if s.sum() >= 3:
                gap = mine[s] - loss[s]
                print(f"  {name:30s} {s.sum():3d}: swing {np.exp(np.median(swing[s])):.2f} of the gauge's, {np.exp(np.median(np.abs(swing[s]))):.2f} out | yearly loss gauge {np.median(loss[s]):.0f}, wold {np.median(mine[s]):.0f} mm, wold more by {np.median(gap):+.0f} (quarters {np.percentile(gap, 25):+.0f}, {np.percentile(gap, 75):+.0f}); runoff {np.median(gauged[s]):.0f}")
    if len(sys.argv) > 2:
        towns(town, rain, part, swing, tight_share(d, share, sys.argv[2], sys.argv[3]), mine - loss, tas.mean(1))
    s = rain < 800
    print("under 800 mm, one by one: id, code, benchmark, rain, wold's more loss, swing over the gauge's, chalk and lime, crops, town")
    for i in np.flatnonzero(s)[np.argsort(-swing[s])]:
        print(f"  {ids[i]:>6s} {codes[i] or '-':6s} {'B' if bench[i] else ' '} {rain[i]:.0f} {mine[i] - loss[i]:+5.0f} {np.exp(swing[i]):.2f} {part[i, :2].sum():.2f} {crop[i]:.2f} {town[i]:.2f}")


def tight_share(d, share, store: str, landis: str) -> np.ndarray:
    """The share of each basin with a tight subsoil, by the build pits (perched.py)."""
    from wold.history.guard import BRITAIN
    from perched import by_pit, ground, kept, kind, shares

    from wold.sources.ground import BEDROCK, SUPERFICIAL
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    names = lambda v, n: np.array(n)[np.nan_to_num(v).astype(int)]  # noqa: E731
    at, rows = ground(kept(Path(landis)), f)
    s = shares(kind(names(f["superficial_class"][at[:, 0], at[:, 1]], SUPERFICIAL), names(f["bedrock_class"][at[:, 0], at[:, 1]], BEDROCK)), by_pit(rows)[0] < 999)
    return share @ np.array([s.get(v, s[""]) for v in kind(names(d["superficial_class"], SUPERFICIAL), names(d["bedrock_class"], BEDROCK))])


def towns(town, rain, part, swing, tight, gap, warm) -> None:
    lime = part[:, :2].sum(1) >= 0.2
    print("towns apart, a tenth of the basin built up or more")
    for t, on in (("under 800 mm", rain < 800), ("all", rain > 0)):
        for name, g in (("towns", town >= 0.1), ("country, chalk or lime", (town < 0.1) & lime), ("country, neither", (town < 0.1) & ~lime)):
            s = on & g
            print(f"  {t:13s} {name:24s} {s.sum():3d}: swing {np.exp(np.median(swing[s])):.2f} of the gauge's, {np.exp(np.median(np.abs(swing[s]))):.2f} out; likeness of tight share with swing missed {spearmanr(tight[s], -swing[s]).statistic:+.2f}; wold's more loss {np.median(gap[s]):+.0f} mm")
    s = town < 0.1
    for name, v in (("rain", rain), ("mean warmth", warm)):
        print(f"  country, {s.sum()}: likeness of wold's extra loss with {name} {spearmanr(v[s], gap[s]).statistic:+.2f}")


def rivers_days() -> np.ndarray:
    return np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


if __name__ == "__main__":
    main(sys.argv[1])
