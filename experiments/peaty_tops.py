"""Peaty tops on mineral soil in Scotland: against the peat wold grows, and by a rule from water, summer warmth and slope (peaty_tops.yaml).

uv run python experiments/peaty_tops.py STORE INPUTS PEAT     (building squares; WOLD_RAW_PATH set; half a minute)
uv run python experiments/peaty_tops.py STORE INPUTS PEAT PARTS.npz     (against peat grown in parts of a square)"""

import sys

import numpy as np
from peat_missed import DATA, scottish_soils
from pits_gley import ahead
from scipy.optimize import minimize
from sweet_ground import drained

from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.store import fetch


def curve(x, part, weight):
    """The likeliest logistic share."""
    f = lambda b: (weight * (np.logaddexp(0, x @ b) - part * (x @ b))).sum() / weight.sum()  # noqa: E731
    return minimize(f, np.zeros(x.shape[1])).x


def beside(v, seen, store, r, c) -> None:
    """Water and gentle slope at the same task as `v`, with the range of its lead over 50 km blocks."""
    f, half = fetch(BRITAIN, "open", store).fields, seen >= 0.5
    water = drained(f["pr"][r, c], f["pet"][r, c])
    of, rng = [np.flatnonzero(r // 50 * 100 + c // 50 == b) for b in np.unique(r // 50 * 100 + c // 50)], np.random.default_rng(0)
    again = [np.concatenate([of[k] for k in rng.integers(len(of), size=len(of))]) for _ in range(400)]
    lead = np.quantile([ahead(v[j], half[j]) - ahead(water[j], half[j]) for j in again], [0.05, 0.95])
    filled = np.zeros(len(v))
    filled[np.argsort(-water)[: int(v.sum())]] = 1
    print(f"  rank by water {ahead(water, half):.2f}, gentle slope {ahead(-f['slope'][r, c], half):.2f}, the parts {ahead(v, half):.2f}, ahead of water by {lead.round(2)}; the wettest squares filled to the same amount miss by {np.abs(filled - seen).mean():.3f}")


def parts(store: str, inputs: str, run: str, grown: str) -> None:
    """The map's shares against those of whole-square bogs and of bogs grown in parts, on the squares of the second."""
    soil = scottish_soils(Raw.default(download=False))
    with np.load(inputs) as z, np.load(run) as w, np.load(grown) as g:
        r, c = z["at"][g["square"]].T
        whole, deep = w["bog"][-1, 0][g["square"]] / 100.0, g["bog"][-1].astype(float)
    on = (np.load(DATA / "peat_map.npz")["part"][r, c] == 1) & np.isfinite(soil["peat"][r, c])
    peat, both = soil["peat"][r, c][on], (soil["peat"] + soil["peaty top"])[r, c][on]
    print(f"{on.sum()} building squares of Scotland; depth of parts, m, at a tenth, half and nine tenths {np.quantile(deep[on], [0.1, 0.5, 0.9]).round(2)}")
    for name, d in {"whole square": whole[on][:, None], "in parts": deep[on]}.items():
        for what, least, seen in (("peat", 0.5, peat), ("peat or peaty", 0.1, both), ("peaty top", None, both - peat)):
            v = (d >= least).mean(1) if least else ((d >= 0.1) & (d < 0.5)).mean(1)
            if name == "in parts" and what == "peat":
                beside(v, seen, store, r[on], c[on])
            print(f"  {name:13s}{what:14s} mean share {v.mean():.2f}, map {seen.mean():.2f}; mean miss {np.abs(v - seen).mean():.3f}, by one share {np.abs(seen.mean() - seen).mean():.3f}; rank of squares half so {ahead(v, seen >= 0.5):.2f}")


def main(store: str, inputs: str, run: str) -> None:
    raw, f = Raw.default(download=False), fetch(BRITAIN, "open", store).fields
    soil = scottish_soils(raw)
    part = np.load(DATA / "peat_map.npz")["part"] == 1
    with np.load(run) as z:
        bog = np.full(part.shape, np.nan)
        bog[tuple(z["at"].T)] = z["bog"][-1, 0] / 100
    water = np.where(np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1), drained(f["pr"], f["pet"]), np.nan)
    on = part & np.isfinite(soil["peat"]) & np.isfinite(water) & np.isfinite(f["slope"]) & np.isfinite(bog) & (np.nan_to_num(f["land_fraction"]) > 0.9)
    peat, top, grown = soil["peat"][on], soil["peaty top"][on], bog[on]
    print(f"{on.sum()} building squares of Scotland: peat {peat.mean():.2f}, peaty top {top.mean():.2f} of the ground")
    for name, q in {"no peat grown": grown < 0.05, "0.05 to 0.5 m": (grown >= 0.05) & (grown < 0.5), "0.5 to 1.5 m": (grown >= 0.5) & (grown < 1.5), "over 1.5 m": grown >= 1.5}.items():
        if q.any():
            print(f"  {name:14s} {q.mean():4.0%} of squares: peat {peat[q].mean():.2f}, peaty top {top[q].mean():.2f}, neither {1 - (peat + top)[q].mean():.2f}")

    x = np.stack([np.ones(on.sum()), np.log(water[on] / 1000), f["tas"][on][:, 4:9].mean(1) - 11, np.log(np.maximum(f["slope"][on], 0.3) / 5)], 1).astype(float)
    r, c = np.nonzero(on)
    block, both = r // 100 * 100 + c // 100, np.clip(peat + top, 0, 1)
    told, flat = np.empty((2, len(peat))), np.empty((2, len(peat)))
    of = np.divide(peat, both, out=np.zeros(len(peat)), where=both > 0)
    s = lambda b: 1 / (1 + np.exp(-(x @ b)))  # noqa: E731
    for b in np.unique(block):
        q = block != b
        wet, deep = s(curve(x[q], both[q], np.ones(q.sum()))), s(curve(x[q], of[q], both[q]))
        told[:, ~q] = np.stack([wet, wet * (1 - deep)])[:, ~q]
        flat[0, ~q], flat[1, ~q] = both[q].mean(), top[q].mean()
    for name, v, seen in (("peaty or peat", 0, both), ("peaty top alone", 1, top)):
        half = seen >= 0.5
        print(f"{name}: middle miss {np.median(np.abs(told[v] - seen)):.2f}, mean {np.abs(told[v] - seen).mean():.3f}, by one share {np.median(np.abs(flat[v] - seen)):.2f} and {np.abs(flat[v] - seen).mean():.3f}; "
              f"half of it or more, {half.mean():.0%} of squares, at a rank of {ahead(told[v], half):.2f}, by water alone {ahead(x[:, 1], half):.2f}, by peat grown {ahead(grown, half):.2f}")
    print("curves (one, log of water over 1,000 mm, summer over 11 degrees, log of slope over 5 degrees): " + f"{curve(x, both, np.ones(len(x))).round(2)}, {curve(x, of, both).round(2)}")


if __name__ == "__main__":
    parts(*sys.argv[1:5]) if len(sys.argv) > 4 else main(*sys.argv[1:4])
