"""Numbers of chapter 4 that come from the frozen store and river lines. Run from the wold checkout."""

import json
from pathlib import Path

import numpy as np
import rasterio

from wold.rivers import Network

r = Path("out/gb-68f4a91/natural/open")
m = json.loads((r / "manifest.json").read_text())
f, one = np.full((*m["shape"], 8), np.nan), {k: np.full(m["shape"], np.nan) for k in ("land_fraction", "dammed_lake")}
x0, _, _, y1 = m["bounds"]


def at(group, field, index=None):
    return next(n + 1 for n, b in enumerate(m["groups"][group]) if b["field"] == field and b["index"] == index)


for b in m["blocks"]:
    if b["group"] not in ("habitat", "static"):
        continue
    bx0, _, _, by1 = b["bounds"]
    R, C = round((y1 - by1) / m["res"]), round((bx0 - x0) / m["res"])
    with rasterio.open(r / b["path"]) as s:
        w = np.s_[R:R + s.height, C:C + s.width]
        if b["group"] == "habitat":
            f[w] = np.moveaxis(s.read([at("habitat", "site_fraction[class]", k) for k in range(8)]), 0, -1)
        else:
            for k in one:
                one[k][w] = s.read(at("static", k))
part = np.nan_to_num(one["land_fraction"])
land = part >= 0.5
print("squares half land or more", land.sum(), "; with any land", (part > 0).sum())
print("habitat shares of the former, %", {c["name"]: round(100 * float(np.nanmean(f[land][:, k])), 2) for k, c in enumerate(m["classes"])})
print("dammed_lake squares by code", {int(k): int((one["dammed_lake"] == k).sum()) for k in range(4)})
h = m["habitat"]
print({k: v for k, v in h.items() if not k.startswith("environments")})
print({k: m["fields"][k].get("sources") for k in ("elevation", "tas", "pr", "dtr", "rsds")}, m["fields"]["tas"].get("period"))
print("MB", sum(b["bytes"] for b in m["blocks"]) / 1e6, "files", len(m["blocks"]))
n = Network.load("out/rivers/britain-recorded-3f8ee24f.npz")
print("river lines", n.name(), n.cell.size, "pixels; mean flow m3/s at 10, 50, 90 % and most", np.percentile(n.mean, [10, 50, 90, 100]).round(3), "; mouths", (n.down < 0).sum())
