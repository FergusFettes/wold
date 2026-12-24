"""Bogs and fens of 100 m cells worked by the square kilometre: is their ground kept, and is it wet where they lie (cell_rivers.yaml).

uv run python experiments/square_bogs.py FOLDER_OF_STORES NAMES"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold import Engine, Record, Weather, fetch, load_manifest, read_cells, squares

WAY = 200.0  # m to a channel, the same everywhere: this tells of the sorting, not of these bogs


def main(folder: str, names: str) -> None:
    for name in names.split(","):
        store = Path(folder) / f"{name}-100m"
        m = load_manifest(store, "open")
        f = fetch(m["bounds"], "open", store).fields
        share, soil = f["site_fraction[class]"], [not c["treeless"] for c in m["classes"]]
        r, c = np.nonzero((share[..., soil].sum(-1) > 0) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["pet"].sum(-1)))
        p, g = read_cells(store, m["bounds"], r, c)
        p, land = replace(p, to_channel=np.full(len(r), WAY)), share[r, c][:, soil].sum(-1)
        s = squares(p, land, m["bounds"], 100, r, c)
        deep = {}
        for k, q, v in (("alone", p, lambda x: x), ("by the square", s.places, s.climate)):
            now = [np.asarray(v(g[n].astype(float))) for n in ("tas", "pr", "pet")]
            e = Engine(q, ["detailed"], ["simple"], ["off"], cover="grass")
            w = Weather(*now, Record(np.arange(1), *(x[None] for x in now)), np.zeros((1, 1), int), np.zeros(1, int), ["off"])
            for _ in range(6):
                out = e.year(w.year(0))["water_depth"]
            deep[k] = (s.lay(out) if k != "alone" else out)[0].mean(-1)
        own = ~np.isin(p.habitats, ("riverbank", "floodplain"))
        for k in ("bog", "fen"):
            on = getattr(p, k)
            if not on.any():
                continue
            of = [on[s.of == i].mean() for i in range(len(s.places.names))]
            a = p.area * land[:, None] * own
            mean = lambda d, w: np.nansum(d * a * w[:, None]) / (a * w[:, None]).sum()  # noqa: E731
            held = (s.places.area * getattr(s.places, k) * ~np.isin([h.split(", ")[0] for h in s.places.habitats], ("riverbank", "floodplain"))).sum(1) @ np.bincount(s.of, land)
            print(f"{name:10s} {k}: {on.mean():.2f} of cells, {sum(0 < x < 1 for x in of)} of {len(of)} squares part {k}; its ground {(a * on[:, None]).sum():.1f} in cells, {held:.1f} in squares; "
                  + "; ".join(f"{n}: water {mean(d, on):.2f} m down on it, {mean(d, ~on):.2f} off it" for n, d in deep.items()))


if __name__ == "__main__":
    main(*sys.argv[1:])
