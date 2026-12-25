"""Whether hill soil over a pan or tight layer can carry the spare rain to a burn, against pits, lost dated peats and the peat map (hill_held.yaml).

uv run python experiments/hill_sheds.py OUT LANDIS_FOLDER      OUT: the folder of stores and runs; build parts; a minute"""

import sys
from pathlib import Path

import numpy as np
import peat_dates
from hill_held import HILL_M, kind
from pits_gley import table

from wold.history.guard import BRITAIN, before
from wold.sources.ground import transmissivity
from wold.store import fetch

DEEP, SOIL_T = 0.35, {"high, Svartberget": 8.6 * (0.1 + 0.45 / np.log(10) * (1 - 10 ** (-(0.35 - 0.1) / 0.45))), "low, Maesnant": 0.81 * 0.35}


def drawn(yes, block, n=400):
    of, rng = [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(0)
    return [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(n)]


def main(out: str, folder: str) -> None:
    store = f"{out}/gb-68f4a91/natural"
    f, old = fetch(BRITAIN, "open", store).fields, before(store)  # `old` has the ground without today's peat, as history sees it
    way = np.load(f"{out}/burns/ways-29e2a945.npz")["mapped"]
    spare = (f["pr"].astype(float) - f["pet"]).sum(-1) / 365.25 / 1000
    fall = np.tan(np.radians(f["slope"].astype(float))) / (2 * way)
    rock_t = transmissivity({k: np.nan_to_num(old[k]).astype(int) for k in ("bedrock_class", "superficial_class")})
    bare, high = np.nan_to_num(old["superficial_class"]) == 0, f["elevation"] >= HILL_M
    known = np.isfinite(spare) & np.isfinite(fall)
    carries = {"rock": rock_t * fall >= spare} | {k: t * fall >= spare for k, t in SOIL_T.items()}

    for name, rows in (("pits", table(Path(folder) / "NSIsite.build.jsonl")), ("borings", table(Path(folder) / "AUGERsite.build.jsonl"))):
        rows = [(kind(str(q["SUBGROUP"])), 1229 - int(q["NORTHING"] // 1000), int(q["EASTING"] // 1000), int(q["SLOPE"])) for q in rows if q["EASTING"] and str(q["SLOPE"] or "").isdigit()]
        rows = [q for q in rows if q[0] and 0 <= q[2] < bare.shape[1] and known[q[1], q[2]] and bare[q[1], q[2]] and high[q[1], q[2]]]
        what, r, c, s = (np.array(v) for v in zip(*rows, strict=True))
        held, own = what != "free", np.tan(np.radians(s)) / (2 * way[r, c])
        leaky, block = rock_t[r, c] * own >= spare[r, c], r // 20 * 1000 + c // 20
        for k, t in SOIL_T.items():
            can = t * own >= spare[r, c]
            a, b = held[leaky & ~can], held[leaky & can]
            gap = [held[q][leaky[q] & ~can[q]].mean() - held[q][leaky[q] & can[q]].mean() for q in drawn(held, block) if (leaky[q] & can[q]).any() and (leaky[q] & ~can[q]).any()] or [np.nan]
            print(f"{name}, rock carries the rain, soil {k} ({t:.2f} m2 a day): held {a.mean() if len(a) else np.nan:.2f} of {len(a)} where the soil cannot, {b.mean() if len(b) else np.nan:.2f} of {len(b)} where it can; more by {np.percentile(gap, 5):+.2f} to {np.percentile(gap, 95):+.2f}")

    z = np.load(f"{out}/peat-nation-68f4a91/in-sea-open-sun.npz")
    r, c = z["at"].T
    rec = peat_dates.records()
    near = peat_dates.around(z["at"], rec["x"], rec["y"])
    begun = {k: peat_dates.begun(np.load(f"{out}/evaporation-peat/dates-{k}.npz")) for k in ("sun", "sun-streams")}
    lost = (begun["sun-streams"] < 0) & (begun["sun"] >= 0)
    build = np.load("experiments/peat_sample.npz")["square"]
    for k in SOIL_T:
        for where, on in (("bare rock over 200 m", bare & high), ("bare rock anywhere", bare)):
            start = (~carries["rock"] | (on & ~carries[k]))[r, c]
            close = np.append(start, False)[near].any(1)
            north = r[build] < 680
            print(f"{k}, {where}: can start a bog, north {start[build][north].mean():.0%} for {(~carries['rock'])[r, c][build][north].mean():.0%}, south {start[build][~north].mean():.0%} for {(~carries['rock'])[r, c][build][~north].mean():.0%}; near lost peats {close[lost].mean():.0%} of {lost.sum()}, the others {close[~lost].mean():.0%}")

    m = np.load("checks/data/peat_map.npz")
    r, c = np.nonzero((m["part"] == 1) & np.isfinite(m["percent"]) & known & bare & high & carries["rock"])
    peat, block = m["percent"][r, c].astype(float), r // 20 * 1000 + c // 20
    print(f"peat map, build squares over {HILL_M} m on bare rock that carries the rain: {len(r)} in {len(np.unique(block))} squares of 20 km, mapped {peat.mean():.1f} %")
    lots = drawn(peat, block)
    dry = {"soil, high T": SOIL_T["high, Svartberget"] * fall[r, c] / spare[r, c], "slope alone": fall[r, c] * 2 * way[r, c], "rain alone": -spare[r, c], "rock, as now": rock_t[r, c] * fall[r, c] / spare[r, c]}
    for k in SOIL_T:
        can = carries[k][r, c]
        if can.any():
            gap = [peat[q][~can[q]].mean() / max(peat[q][can[q]].mean(), 1e-9) for q in lots if can[q].any() and (~can[q]).any()]
            print(f"  soil {k}: {peat[~can].mean():.1f} % of {(~can).sum()} where it cannot, {peat[can].mean():.1f} % of {can.sum()} where it can; times {np.percentile(gap, 5):.1f} to {np.percentile(gap, 95):.1f}")
    want = peat.sum() / 100
    for k, v in dry.items():
        some = np.argsort(v, kind="stable")[: int(round(want * 2))]
        print(f"  the squares that hold twice the mapped bog, taken by {k}: mapped {peat[some].mean():.1f} %")


if __name__ == "__main__":
    main(*sys.argv[1:3])
