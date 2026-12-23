"""Water a soil holds, measured, against one number and against its texture (water_held.yaml).

uv run python experiments/water_held.py fetch          layers and split into data/raw/water_held.csv, sealed values left out
uv run python experiments/water_held.py build|test"""

import csv
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from wold.cards import deal
from wold.engine.storage import available_water

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from c4_2_texture import usda  # noqa: E402

OUT = Path("data/raw/water_held.csv")
COUNTRIES = ["United Kingdom", "Netherlands", "Germany", "France", "Sweden"]
WANTED = ["wv0033", "wv1500", "sand", "clay", "orgc"]
AS_WOLD = {"silt": "silt_loam", "silty_clay_loam": "clay_loam", "sandy_clay_loam": "clay_loam", "sandy_clay": "clay"}
ORGANIC = 2.5  # %, the share the paper's own table by class takes


def fetch() -> None:
    def layer(a):
        name, country = a
        f = f"<Filter><PropertyIsEqualTo><PropertyName>country_name</PropertyName><Literal>{country}</Literal></PropertyIsEqualTo></Filter>"
        q = dict(SERVICE="WFS", VERSION="1.1.0", REQUEST="GetFeature", TYPENAME=f"ms:wosis_latest_{name}", FILTER=f, PROPERTYNAME="profile_id,upper_depth,lower_depth,value_avg,dataset_id")
        r = urllib.request.Request("https://maps.isric.org/mapserv?map=/map/wosis_latest.map&" + urllib.parse.urlencode(q), headers={"User-Agent": "wold"})
        text = urllib.request.urlopen(r, timeout=100).read().decode("utf8", "replace")
        got = {}
        for part in re.findall(rf"<ms:wosis_latest_{name} .*?</ms:wosis_latest_{name}>", text, re.S):
            v = dict(re.findall(r"<ms:(\w+)>([^<]*)<", part))
            got[v["profile_id"], v["upper_depth"], v["lower_depth"]] = v["value_avg"], v["dataset_id"]
        return a, got

    with ThreadPoolExecutor(3) as ex:
        got = dict(ex.map(layer, [(n, c) for c in COUNTRIES for n in WANTED]))
    rows = [(c, *k) for c in COUNTRIES for k in got["wv0033", c] if all(k in got[n, c] for n in WANTED[:4])]
    part = deal([r[1] for r in rows], "water held")
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["country", "profile", "upper", "lower", "dataset", "part", *WANTED])
        for r in sorted(rows):
            p = part[r[1]]
            w.writerow([*r, got["wv0033", r[0]][r[1:]][1], p, *("" if p == "sealed" else got[n, r[0]].get(r[1:], ("",))[0] for n in WANTED)])
    print(len(rows), "layers;", {k: sum(v == k for v in part.values()) for k in ("build", "test", "sealed")}, "profiles")


def saxton(sand, clay, om):
    """Water at 33 and 1500 kPa, by volume: Saxton and Rawls 2006 eq. 1 and 2, as in USDA's saxpar.for. Shares by weight, organic matter in %."""
    a = -0.024 * sand + 0.487 * clay + 0.006 * om + 0.005 * sand * om - 0.013 * clay * om + 0.068 * sand * clay + 0.031
    b = -0.251 * sand + 0.195 * clay + 0.011 * om + 0.006 * sand * om - 0.027 * clay * om + 0.452 * sand * clay + 0.299
    return b + 1.283 * b**2 - 0.374 * b - 0.015, a + 0.14 * a - 0.02


def toth(sand, clay, oc):
    """Water at 33 and 1500 kPa, by volume: Toth et al. 2015, PTF09 and PTF12 as in the authors' euptf. All in %."""
    silt, r = 100 - sand - clay, 1 / (oc + 1)
    wet = 0.24492111 - 0.18865123 * r + 0.0045269154 * clay + 0.0015353851 * silt + 0.0014424744 * r * silt - 5.1105632e-05 * clay * silt + 0.00086761934 * r * clay
    dry = 0.098776351 + 0.0021270765 * clay - 0.0008365778 * silt - 0.07669914 * r + 3.8528396e-05 * clay * silt + 0.0023295246 * clay * r + 0.00094979441 * silt * r
    return wet, dry


def by_class(rule=lambda sand, clay: saxton(sand, clay, ORGANIC)) -> dict[str, float]:
    """mm a metre at the middle of each texture class of wold's."""
    at = [(c + 0.5, s + 0.5, 99 - c - s) for c in range(100) for s in range(100 - c)]
    names = np.array([AS_WOLD.get(u := usda(c, s, z), u) for c, s, z in at])
    at = np.array(at) / 100
    out = {}
    for n in sorted(set(names)):
        clay, sand = at[names == n][:, :2].mean(0)
        wet, dry = rule(sand, clay)
        out[str(n)] = float(1000 * (wet - dry))
    return out


def main(part: str) -> None:
    rows = [r for r in csv.DictReader(OUT.open()) if r["part"] == part]
    n = {k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in WANTED}
    held = 10 * (n["wv0033"] - n["wv1500"])
    ok = np.isfinite(held) & (held > 0)
    clay, sand = n["clay"], n["sand"]
    names = np.array([AS_WOLD.get(u := usda(c, s, 100 - c - s), u) for c, s in zip(clay, sand, strict=True)])
    who = np.array([r["profile"] for r in rows])
    print(part, int(ok.sum()), "layers of", len(set(who[ok])), "profiles; dropped, no positive difference:", int((~ok).sum()))
    table = by_class()
    print("by class, mm a metre:", {k: round(v) for k, v in table.items()})
    om = np.where(np.isfinite(n["orgc"]), n["orgc"] * 0.1724, ORGANIC)
    wet, dry = saxton(sand / 100, clay / 100, np.minimum(om, 8))
    w = np.array([1 / (who[ok] == p).sum() for p in who[ok]])

    def middle(v):
        o = np.argsort(v)
        return v[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)]

    z = held[ok]
    top = (np.array([float(r["upper"]) for r in rows]) < 30).astype(bool)
    british = np.array([float(available_water(k, 0.3)[0]) / 0.3 if t else float(available_water(k, 1.3)[1]) for k, t in zip(names, top, strict=True)])
    euro = by_class(lambda s, c: toth(100 * s, 100 * c, 1.5))
    print("European, by class:", {k: round(v) for k, v in euro.items()})
    ew, ed = toth(sand, clay, np.where(np.isfinite(n["orgc"]), n["orgc"] / 10, 1.5))
    print(f"measured, middle {middle(z):.0f}")
    for title, says in (("flat", np.full(len(z), 150.0)), ("class", np.array([table[k] for k in names])[ok]), ("own", 1000 * (wet - dry)[ok]), ("british", british[ok]), ("european", 1000 * (ew - ed)[ok]), ("its class", np.array([euro[k] for k in names])[ok])):
        print(f"  {title:10s} middle miss {middle(np.abs(says - z)):4.0f} mm, mean {np.average(np.abs(says - z), weights=w):4.0f}; leans {np.average(says - z, weights=w):+4.0f}")
    for k in sorted(set(names[ok])):
        q = names[ok] == k
        print(f"    {k:11s}{q.sum():3d} layers {len(set(who[ok][q])):2d} profiles: measured {np.median(z[q]):4.0f} ({z[q].min():.0f} to {z[q].max():.0f}), class says {table[k]:.0f}; at 33 kPa {np.median(n['wv0033'][ok][q]):.0f} %, at 1500 {np.median(n['wv1500'][ok][q]):.0f} %")


if __name__ == "__main__":
    fetch() if sys.argv[1] == "fetch" else main(sys.argv[1])
