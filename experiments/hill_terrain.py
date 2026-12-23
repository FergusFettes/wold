"""Where a station stands in its land, and the pairs of hill and lowland stations (hill_pairs.yaml). Reads no gust.

uv run python experiments/hill_terrain.py FOLDER   (usable.json and dem.npz inside; writes stations.csv)"""

import csv
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import uniform_filter

HERE = Path(__file__).parent
SPEC = yaml.safe_load((HERE / "hill_pairs.yaml").read_text())
STEP = 100.0


def lift(z: np.ndarray, step: float, winds) -> np.ndarray:
    """Share the wind near the ground gains over a low hill, before the shear of the wind near the ground adds to it: linear theory,
    the height field filtered by (k.w)^2 / |k|, mean over the winds. A ridge h / (1 + (x / L)^2) gives h / L at its crest."""
    n = z.shape[0]
    edge = np.hanning(n + 2)[1:-1] ** 0.25  # to zero at the border, flat within
    f = np.fft.fft2((z - z.mean()) * np.outer(edge, edge))
    k = 2 * np.pi * np.fft.fftfreq(n, step)
    ky, kx = np.meshgrid(-k, k, indexing="ij")  # rows run south
    size = np.hypot(kx, ky)
    size[0, 0] = 1.0
    w = np.radians(np.asarray(winds, float))
    filt = np.mean([(kx * np.sin(a) + ky * np.cos(a)) ** 2 for a in w], 0) / size
    return np.fft.ifft2(f * filt).real


def coarse(z: np.ndarray, cells: int) -> np.ndarray:
    return uniform_filter(z, cells) if cells > 1 else z


def main(folder: Path):
    at = json.loads((folder / "usable.json").read_text())
    dem = np.load(folder / "dem.npz")["z"].astype(float)
    m = dem.shape[1] // 2
    yy, xx = np.indices(dem.shape[1:]) - m
    near = np.hypot(xx, yy) * STEP <= SPEC["base_radius_m"]
    rows = []
    for s, z in zip(at, dem, strict=True):
        winds = SPEC["winds_from"]
        base = z[near].mean()
        rows.append({"id": s["id"], "name": s["name"], "lat": s["lat"], "lon": s["lon"], "z": s["z"], "base": base, "relief": z[near].std(),
                     "lift": lift(z, STEP, winds)[m, m], "lift_1km": lift(coarse(z, 10), STEP, winds)[m, m], "z_1km": coarse(z, 10)[m, m],
                     "winters": len(s["mast"])})
    far = lambda a, b: 111.2 * math.hypot(a["lat"] - b["lat"], (a["lon"] - b["lon"]) * math.cos(math.radians(a["lat"])))  # noqa: E731
    kept = [r for r in rows if r["lat"] >= SPEC["south_limit"] and r["z"] <= SPEC["top_m"]]
    for r in kept:
        above = r["z"] - r["base"]
        r["kind"] = ("lowland" if r["relief"] < 35 and r["z"] < 450 and abs(above) < 15 else "hill" if above >= 40 else "valley" if above <= -40
                     else "upland" if r["base"] >= 450 else "")
    years = {s["id"]: set(s["mast"]) for s in at}
    low = [r for r in kept if r["kind"] == "lowland"]
    out = [r for r in kept if r["kind"]]
    # stations of one massif go to one half; each kind is split in turn, by a fixed shuffle
    group = {}
    for r in sorted(out, key=lambda r: r["id"]):
        r["group"] = next((g for i, g in group.items() if g[1] == r["kind"] and far(r, g[2]) < SPEC["group_km"]), (r["id"], r["kind"], r))
        group.setdefault(r["group"][0], r["group"])
    for kind in ("hill", "valley", "upland", "lowland"):
        g = sorted((zlib.crc32(f"{SPEC['seed']}{i}".encode()), i) for i, v in group.items() if v[1] == kind)
        half = {i: "both" if kind == "lowland" else "build" if k % 2 == 0 else "test" for k, (_, i) in enumerate(g)}
        for r in out:
            if r["kind"] == kind:
                r["half"] = half[r["group"][0]]
    for r in out:
        r["group"] = r["group"][0]
        mates = sorted((far(r, q), q["id"]) for q in low if q is not r and len(years[r["id"]] & years[q["id"]]) >= SPEC["winters"])
        r["mates"] = " ".join([i for d, i in mates if d <= SPEC["mate_km"]][: SPEC["mates"]])
    out = [r for r in out if len(r["mates"].split()) >= SPEC["fewest_mates"]]
    with open(folder / "stations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for kind in ("hill", "valley", "upland", "lowland"):
        for half in ("build", "test", "both"):
            q = [r for r in out if r["kind"] == kind and r["half"] == half]
            if q:
                print(f"{kind:8s} {half:5s} {len(q):3d}  " + (", ".join(f"{r['name'][:18]} {r['z']:.0f}/{r['base']:.0f} {r['lift']:.2f}/{r['lift_1km']:.2f}" for r in q) if kind != "lowland" else ""))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
