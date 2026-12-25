"""Bavaria's drought of 2018 to 2020 by the index weald's trees read, and the growth its two shapes lose (bavaria_drought.yaml).

uv run python experiments/bavaria_drought.py fetch OUT.npz                          the German weather service's grids, read and not kept; a minute or two
uv run --with-editable WEALD python experiments/bavaria_drought.py judge OUT.npz    seconds"""

import gzip
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

SITE = "https://opendata.dwd.de/climate_environment/CDC"
MONTHS = ("01_Jan", "02_Feb", "03_Mar", "04_Apr", "05_May", "06_Jun", "07_Jul", "08_Aug", "09_Sep", "10_Oct", "11_Nov", "12_Dec")
YEARS = range(2005, 2021)
# Bavaria, degrees east and north, by hand off a map
OUTLINE = [(9.0, 50.1), (9.9, 50.55), (10.6, 50.35), (11.5, 50.4), (12.1, 50.3), (12.5, 49.9), (13.0, 49.3), (13.8, 48.75), (13.0, 48.2), (12.9, 47.6), (11.5, 47.5), (10.3, 47.3), (9.6, 47.55), (10.1, 48.2), (10.3, 48.7), (10.1, 49.5), (9.3, 49.75)]
EVERY_KM = 10
STORES = (90, 170, 240)


def get(path):
    with urllib.request.urlopen(urllib.request.Request(f"{SITE}/{path}", headers={"User-Agent": "wold"}), timeout=60) as r:
        return r.read()


def grid(path, rows, columns, scale):
    raw = get(path)
    lines = gzip.decompress(raw).decode().splitlines()
    assert int(lines[0].split()[1]) == 654 and int(lines[1].split()[1]) == 866, path
    empty = float(lines[5].split()[1])
    v = np.array([np.array(lines[6 + r].split(), float)[c] for r, c in zip(rows, columns, strict=True)])
    return np.where(v == empty, np.nan, v * scale), hashlib.sha256(raw).hexdigest()


def fetch(out):
    import shapely
    from pyproj import Transformer

    ring = shapely.Polygon(np.column_stack(Transformer.from_crs(4326, 31467, always_xy=True).transform(*zip(*OUTLINE, strict=True))))
    r, c = (v.ravel() for v in np.meshgrid(np.arange(0, 866, EVERY_KM), np.arange(0, 654, EVERY_KM), indexing="ij"))
    x, y = 3_280_414.7 + (c + 0.5) * 1000, 5_237_500.6 + (866 - r - 0.5) * 1000
    inside = shapely.contains_xy(ring, x, y)
    r, c, x, y = r[inside], c[inside], x[inside], y[inside]
    jobs = []
    for year in YEARS:
        for m, name in enumerate(MONTHS, 1):
            jobs += [(f"grids_germany/monthly/precipitation/{name}/grids_germany_monthly_precipitation_{year}{m:02d}.asc.gz", 1.0), (f"grids_germany/monthly/air_temperature_mean/{name}/grids_germany_monthly_air_temp_mean_{year}{m:02d}.asc.gz", 0.1), (f"grids_germany/monthly/evapo_p/grids_germany_monthly_evapo_p_{year}{m:02d}.asc.gz", 0.1)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda j: grid(j[0], r, c, j[1]), jobs))
    v = np.array([g[0] for g in got]).reshape(len(YEARS), 12, 3, -1)
    state = {}
    for name, path in (("pr", "precipitation/regional_averages_rr"), ("tas", "air_temperature_mean/regional_averages_tm")):
        rows = []
        for m in range(1, 13):
            text = get(f"regional_averages_DE/monthly/{path}_{m:02d}.txt").decode("latin-1").splitlines()
            at = [s.strip() for s in text[1].split(";")].index("Bayern")
            rows.append([float(q.split(";")[at]) for q in text[2:] if q[:4].isdigit() and int(q[:4]) in YEARS])
        state[name] = np.array(rows).T
    np.savez_compressed(out, pr=v[:, :, 0], tas=v[:, :, 1], pet=v[:, :, 2], x=x, y=y, state_pr=state["pr"], state_tas=state["tas"], files=[j[0] for j in jobs], sha256=[g[1] for g in got])


def judge(path):
    from weald.processes import rates, water
    from weald.taxa.library import load

    d, spec = np.load(path), yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
    whole = np.isfinite(d["pr"]).all((0, 1)) & np.isfinite(d["pet"]).all((0, 1)) & np.isfinite(d["tas"]).all((0, 1))
    pr, tas, pet = (np.moveaxis(d[k][:, :, whole], -1, 0) for k in ("pr", "tas", "pet"))
    years = np.array(YEARS)
    usual, dry = (years >= 2006) & (years <= 2017), years >= 2018
    print(f"{whole.sum()} points of {whole.size}; rain a year {pr[:, usual].sum(-1).mean():.0f} mm and {pr[:, dry].sum(-1).mean():.0f}, the service's own {d['state_pr'][usual].sum(1).mean():.0f} and {d['state_pr'][dry].sum(1).mean():.0f}; warmth {tas[:, usual].mean():.1f} and {tas[:, dry].mean():.1f} C, its own {d['state_tas'][usual].mean():.1f} and {d['state_tas'][dry].mean():.1f}; evaporation {pet[:, usual].sum(-1).mean():.0f} and {pet[:, dry].sum(-1).mean():.0f} mm")
    lib = load()
    limit = {k: float(np.asarray(lib.value("kdrtol"))[list(lib.names).index(k)]) for k in spec["counted"]["lost"]}
    shapes = {"gate": lambda s: np.sqrt(np.clip(1 - s, 0, 1)), "graded": lambda s: 1 / (1 + (s / rates.DROUGHT_HALF) ** rates.DROUGHT_N)}
    thorn = np.stack([water.thornthwaite(t, np.full(len(t), 49.0)) for t in np.moveaxis(tas, 1, 0)], 1)
    ways = {"points, the judge": (pr, pet, tas), "points, Thornthwaite's": (pr, thorn, tas), "the state's mean as one place": tuple(v.mean(0, keepdims=True) for v in (pr, pet, tas))}
    for way, (p, e, t) in ways.items():
        for store in STORES:
            two = lambda v: np.stack([v[:, :-1], v[:, 1:]], 2)  # noqa: E731
            i = np.concatenate([np.full((len(p), 1), np.nan), water.forclim_bucket(two(p), two(e), two(t), np.full((len(p), len(years) - 1), float(store)))], 1)
            print(f"{way}, {store} mm: index {np.median(i[:, usual].mean(1)):.2f} and {np.median(i[:, dry].mean(1)):.2f}; by year from 2015", np.round(np.median(i[:, 10:], 0), 2).tolist())
            for shape, f in shapes.items():
                say, out = [], 0
                for kind, counted in spec["counted"]["lost"].items():
                    bare = f((1 - i) / limit[kind])
                    lost = [np.median(1 - q[:, dry].mean(1) / np.maximum(q[:, usual].mean(1), 1e-9)) for q in (np.sqrt(bare), bare)]
                    out += not counted / 2 <= lost[0] <= counted * 2
                    say.append(f"{kind} {lost[0]:.2f} ({lost[1]:.2f}) for {counted:.2f}")
                print(f"   {shape:6s} " + ", ".join(say) + f"; {out} of 4 outside half to twice")


if __name__ == "__main__":
    {"fetch": fetch, "judge": judge}[sys.argv[1]](sys.argv[2])
