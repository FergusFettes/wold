"""How much of England does `downhill` wet, and does it wet the right squares? Building squares only (downhill_nation.yaml).

uv run python experiments/downhill_nation.py gather CELLS.npz      the ground of the squares, from wold-gb; once
uv run python experiments/downhill_nation.py run CELLS.npz OUT.npz
uv run python experiments/downhill_nation.py score OUT.npz"""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold import hub
from wold.engine import Engine
from wold.engine.site import _places
from wold.history.start import to_channel
from wold.sources.ground import DRIFT_UNITS
from wold.store import fetch, load_manifest

ROOT = Path(__file__).parents[1]
ROWS, STRIP, TOP = 1230, 110, 1_230_000  # England lies under 660 km north; strips of 110 km
WET_M, YEARS, TILL_M, LEAK, WAY_M = 0.5, 10, 0.6, 0.2, 275.0
SUMMER, WINTER = slice(3, 9), [11, 0, 1]
ARMS = {"as it is": (False, False), "slopes feed": (True, False), "till holds water": (False, True), "both": (True, True)}
LOW = ("riverbank", "floodplain", "valley_floor", "lower_slope")


def gather(to: str) -> None:
    """The fields of every building square with a fifth of it land or more."""
    dealt, store = np.load(ROOT / "checks/data/wet_ground_build.npz")["dealt"], hub.data().store

    def strip(first):
        f = fetch((0, TOP - (first + STRIP) * 1000, 660_000, TOP - first * 1000), "open", store).fields
        share = np.asarray(f["site_fraction[class]"], float)[..., 1:]
        at = np.argwhere(dealt[first : first + STRIP] & np.isfinite(np.asarray(f["pr"], float).sum(-1)) & (np.nansum(share, -1) > 0.2))
        return {"at": at + [first, 0]} | {f"f {k}": np.asarray(v)[tuple(at.T)] for k, v in f.items()}

    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(strip, range(ROWS - 6 * STRIP, ROWS, STRIP)))
    np.savez(to, **{k: np.concatenate([v[k] for v in got]) for k in got[0]})
    print(sum(len(v["at"]) for v in got), "squares")


def work(at, f, manifest, lines) -> dict:
    p, g = _places((("wold-gb", f"{r}_{c}", manifest, {k: v[i] for k, v in f.items()}) for i, (r, c) in enumerate(at)), "named", "mapped")
    way = to_channel(lines, at)
    p = replace(p, to_channel=np.where(np.nan_to_num(way) > 0, way, WAY_M))
    share = np.where([c["treeless"] for c in g["classes"]], 0, g["site_fraction[class]"]) * 100
    till = np.isin(np.nan_to_num(g["drift_unit"]).astype(int), [DRIFT_UNITS.index(u) for u in ("till", "clayey_till", "other_diamicton")])
    dry = ~np.isin(p.habitats, ("water", "riverbank", "floodplain")) & till[:, None]
    out = {"at": at, "share": share, "high": p.height, "peat": np.array([c == "peat" for c in g["cover"]]), "habitats": np.array(p.habitats), "till": till, "rock": np.array(g["rock"])}
    year = {k: np.asarray(g[k], float)[None] for k in ("tas", "pr", "pet")}
    for name, (feeds, holds) in ARMS.items():
        e = Engine(replace(p, perch=np.where(dry, TILL_M, 0.0), perch_leak=np.where(dry, LEAK, 0.0)) if holds else p, ["simple"], ["simple"], ["off"], cover="grass", downhill=feeds)
        for _ in range(YEARS):
            y = e.year(year)["water_depth"][0]
        assert np.abs(e.residual()).max() < 1e-5
        out[f"summer {name}"], out[f"winter {name}"] = y[..., SUMMER].mean(-1).astype("f4"), y[..., WINTER].mean(-1).astype("f4")
    return out


def run(cells: str, to: str) -> None:
    data = hub.data()
    with np.load(cells) as z:
        at, f = z["at"], {k[2:]: z[k] for k in z.files if k != "at"}
    out = work(at, f, load_manifest(data.store, "open"), str(data.rivers))
    np.savez_compressed(to, **out)
    print(len(at), "squares")


def score(path: str) -> None:
    z, d = np.load(path), np.load(ROOT / "checks/data/wet_ground_build.npz")
    at, share, names = z["at"], np.nan_to_num(z["share"]), list(z["habitats"])
    on = share.sum(1) > 20
    at, share, high, peat = at[on], share[on], z["high"][on], z["peat"][on]
    fen = np.where(peat, 0, sum(d[k][tuple(at.T)] for k in ("fen", "flush", "reed")))
    block = np.unique(at[:, 0] // 10 * 1000 + at[:, 1] // 10, return_inverse=True)[1]
    land = share.sum(1)

    def lift(wet):
        """Wet share of land on squares by their fen, over the same with each square's wet share made that of its 10 km block."""
        part = wet / land
        near = np.bincount(block, wet) / np.bincount(block, land)
        return (fen * part).sum() / max((fen * near[block]).sum(), 1e-9)

    def lowest(area):
        order = np.argsort(np.where(share > 0, high, np.inf), None)
        limit = high.ravel()[order][np.searchsorted(np.cumsum(share.ravel()[order]), area)]
        return (share * (high <= limit)).sum(1)

    print(f"{len(at)} squares of building blocks, {fen.sum():.0f} ha of fen off peat on {np.sum(fen > 1)}")
    base = None
    for name in [k[7:] for k in z.files if k.startswith("summer ")]:
        summer, winter = z[f"summer {name}"][on], z[f"winter {name}"][on]
        wet = (share * (summer < WET_M)).sum(1)
        print(f"\n{name}: land wet in summer {wet.sum() / land.sum():.1%}, in winter {(share * (winter < WET_M)).sum() / land.sum():.1%}; lift for fen {lift(wet):.2f}, lowest ground of the same area {lift(lowest(wet.sum())):.2f}")
        for h in LOW:
            i = names.index(h)
            w = share[:, i]
            print(f"  {h:13} {w.sum() / land.sum():5.1%} of land; wet in summer {(w * (summer[:, i] < WET_M)).sum() / w.sum():4.0%}, in winter {(w * (winter[:, i] < WET_M)).sum() / w.sum():4.0%}, at the surface in winter {(w * (winter[:, i] < 0.02)).sum() / w.sum():4.0%}")
        if base is None:
            base = wet
        elif (wet - base).sum() > 0:
            print(f"  what it adds: {(wet - base).sum() / land.sum():.1%} of land, lift for fen {lift(np.maximum(wet - base, 0)):.2f}")


if __name__ == "__main__":
    {"gather": gather, "run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
