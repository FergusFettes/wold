"""The share of hill ground with a pan or tight layer by slope and water drained, set on pits and judged on borings elsewhere (hill_share.yaml).

uv run python experiments/hill_share.py STORE LANDIS_FOLDER      building parts, England and Wales; seconds"""

import sys
from pathlib import Path

import numpy as np
from hill_held import HILL_M, kind, steep
from pits_gley import table
from sweet_ground import drained

from wold.history.guard import BRITAIN, before
from wold.store import fetch

BANDS = ((0, 3), (3, 6), (6, 11), (11, 90))


def read(store: str, path: Path):
    f, old = fetch(BRITAIN, "open", store).fields, before(store)
    on = (np.nan_to_num(old["superficial_class"]) == 0) & (f["elevation"] >= HILL_M) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
    rows = [(kind(str(q["SUBGROUP"])), 1229 - int(q["NORTHING"] // 1000), int(q["EASTING"] // 1000), steep(q)) for q in table(path) if q["EASTING"] and steep(q) is not None]
    rows = [q for q in rows if q[0] not in ("", "peat") and 0 <= q[2] < on.shape[1] and on[q[1], q[2]]]
    what, r, c, deg = (np.array(v) for v in zip(*rows, strict=True))
    return what != "free", np.log(drained(f["pr"][r, c], f["pet"][r, c]) / 1000), np.tan(np.radians(deg)), deg, r // 100 * 100 + c // 100


def fit(x, yes):
    b = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (yes - p))
    assert np.abs(x.T @ (yes - 1 / (1 + np.exp(-x @ b)))).max() < 1e-6, "not settled"
    return b


def main(store: str, folder: str) -> None:
    pit, bore = (read(store, Path(folder) / f"{v}.build.jsonl") for v in ("NSIsite", "AUGERsite"))
    forms = {"one share": lambda w, s: np.stack([1 + 0 * w], 1), "slope": lambda w, s: np.stack([1 + 0 * w, s], 1), "slope and water": lambda w, s: np.stack([1 + 0 * w, s, w], 1)}
    held, water, tan, deg, block = bore
    told = {k: np.empty(len(held)) for k in forms}
    for b in np.unique(block):
        on, out = block == b, pit[4] != b
        for k, form in forms.items():
            told[k][on] = 1 / (1 + np.exp(-form(water[on], tan[on]) @ fit(form(pit[1][out], pit[2][out]), pit[0][out])))
    print(f"{len(pit[0])} pits; judged on {len(held)} borings in {len(np.unique(block))} squares of 100 km")
    for a, b in BANDS:
        q = (deg >= a) & (deg < b)
        print(f"  {a} to {b - 1} degrees: {q.sum()} borings, held {held[q].mean():.2f}; " + ", ".join(f"{k} {v[q].mean():.2f}" for k, v in told.items()) if q.any() else f"  {a} to {b - 1}: none")
    of, rng = [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(0)
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(1000)]
    miss = {k: (v - held) ** 2 for k, v in told.items()}
    print("Brier " + ", ".join(f"{k} {v.mean():.3f}" for k, v in miss.items()))
    for k in ("one share", "slope"):
        print(f"  slope and water better than {k} in {np.mean([(miss[k] - miss['slope and water'])[q].mean() > 0 for q in draws]):.0%} of draws")
    print("curves on all pits: " + "; ".join(f"{k} {np.round(fit(form(pit[1], pit[2]), pit[0]), 3)}" for k, form in forms.items()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
