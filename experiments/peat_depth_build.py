"""Peat depth on the build squares against what wold knows of the ground (peat_depth.yaml).

uv run python experiments/peat_depth_build.py STORE"""

import sys

import numpy as np
from peat_probes import OUT, middle, weights

from wold.store import fetch, load_manifest


def ground(store, x, y):
    f, m = fetch([0, 0, 660_000, 1_230_000], "open", store).fields, load_manifest(store, "open")
    r, c = 1229 - (y // 1000).astype(int), (x // 1000).astype(int)
    out = {k: f[k][r, c].astype(float) for k in ("elevation", "slope", "base_status")}
    out["spare"] = (f["pr"].sum(-1) - f["pet"].sum(-1))[r, c]
    out["mapped"] = np.nan_to_num(f["superficial_class"][r, c]) == m["fields"]["superficial_class"]["enum"].index("peat")
    return out


def main(store: str) -> None:
    d = np.load(OUT)
    on = (d["part"] == 1) & np.isfinite(d["depth"])
    short = ~d["bottom"][on]
    z, w, g, peaty = d["depth"][on], weights(d, on), ground(store, d["x"][on], d["y"][on]), d["peaty"][on]
    print("not reached and over 0:", int((short & (z > 0)).sum()), "| peaty and 0:", int((peaty & (z == 0)).sum()), "| not peaty and over 0.1:", int((~peaty & (z > 0.1)).sum()))
    km = np.array([f"{int(a // 1000)}_{int(b // 1000)}" for a, b in zip(d["x"][on], d["y"][on], strict=True)])
    print("10 km square, 1 km squares, probes, peaty share, depth where over 0 at 25 50 75 %, height, slope, rain over evaporation, base, mapped peat")
    for s in sorted(set(d["square"][on])):
        q = d["square"][on] == s
        v = z[q & (z > 0)]
        print(f"{s:7s}{len(set(km[q])):3d}{q.sum():5d}  {np.average(peaty[q], weights=w[q]):.2f}  {np.round(np.percentile(v, [25, 50, 75]), 2) if len(v) else '-'}  " + "  ".join(f"{np.median(g[k][q]):.4g}" for k in ("elevation", "slope", "spare", "base_status")) + f"  {g['mapped'][q].mean():.2f}")
    has = z > 0
    print("where there is any, middle:", round(middle(z[has], w[has]), 2))
    for k in ("elevation", "slope", "spare", "base_status"):
        a, b = (np.argsort(np.argsort(v[has])) for v in (g[k], z))
        print("rank correlation with", k, round(float(np.cov(a, b, aweights=w[has])[0, 1] / np.sqrt(np.cov(a, aweights=w[has]) * np.cov(b, aweights=w[has]))), 2))


if __name__ == "__main__":
    main(sys.argv[1])
