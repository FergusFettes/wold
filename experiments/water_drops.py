"""One part of the water left out at a time: what it saves, and what it does to wetness and drought (experiments/water_drops.yaml). WOLD_RAW_PATH set.

uv run python experiments/water_drops.py run STORE IN.npz RUN.npz LINES FOLDER ARM[,ARM...]     each beside the whole, for its cost
uv run python experiments/water_drops.py table FOLDER"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold.engine.core import TABLE
from wold.exchange import Dealt, MapGround, aged
from wold.history.grown import Grown
from wold.sources import Raw
from wold.store import load_manifest

EVERY, START, YEARS, SPIN, CROWNS, DEEP_M, AGAIN = 8, 6000, 120, 20, 0.7, 3.0, 0.18  # AGAIN: a repeated year over a worked one, for all Britain on the box
ARMS = {
    "whole": {}, "luck-1": {"deal": 1}, "luck-2": {"deal": 2},
    "steps-10": {"steps": 10}, "steps-2": {"steps": 2}, "steps-1": {"steps": 1},
    "no-rivers": {"rivers": False}, "no-sea": {"sea": False}, "no-peat": {"peat": False},
    "floodplain-drains": {"held_floodplain": False}, "no-table": {"rivers": False, "sea": False, "table": "off"},
    "average-year": {"swing": False}, "worked-20": {"worked": 20}, "worked-10": {"worked": 10}, "worked-1": {"worked": 1},
    "todays-climate": {"past": False},
}  # fmt: skip


def ground(store, inputs, run, lines, deal=0, steps=4, rivers=True, sea=True, peat=True, table=None, swing=True, past=True, **more):
    box = load_manifest(store, "open")["bounds"]
    at = (g := MapGround(store, box, every=EVERY)).squares
    base = aged(store, box, at, START if past else 0)
    grown = Grown.read(inputs, run, *at, START) if peat else None
    weather = Dealt(Raw.default(download=False), *at, g.fields["dtr"], base, YEARS, deal) if swing else lambda year, *_: base(year)
    g = MapGround(store, box, 1, weather, steps, replace(grown, sea=None) if peat and not sea else grown, lines if rivers else None, every=EVERY, **more)
    if table:
        for e in [g.engine] + ([g.mire] if peat else []):
            e._table[:] = TABLE.index(table)
    return g


def work(g):
    """The years' index, wetness and depth, (years, squares, habitats), the ground of each, and processor seconds a worked year. Bog's own class is laid back on the slopes."""
    out, took, spent = {k: [] for k in ("aet_pet_tm", "wetness", "water_depth")}, [], g.engine.year
    crowns = {"crown_cover": np.full(g.share.shape, CROWNS)}

    def timed(*a, **k):
        worked.append(1)
        return spent(*a, **k)

    g.engine.year = timed
    for y in range(YEARS):
        t, worked = time.process_time(), []
        f = {k: v[0] for k, v in g.forcing(range(y, y + 1)).items()}
        if worked and y >= 2:
            took.append(time.process_time() - t)
        g.accept(y, crowns)
        if y >= SPIN:
            for k, v in out.items():
                v.append(f[k][g.at])
    share = g.share[g.at] * ~np.array([c.treeless for c in g.classes])
    return {k: np.array(v) for k, v in out.items()} | {"share": share, "names": np.array([c.name for c in g.classes])}, float(np.median(took)), len(took)


def measures(f):
    index, order = f["aet_pet_tm"], np.sort(f["aet_pet_tm"], 0)
    return {"index": index.mean(0), "dry": order[: len(index) // 10].mean(0), "wetness": f["wetness"].mean(0), "depth": np.minimum(f["water_depth"], DEEP_M).mean((0, -1)), "share": f["share"], "names": f["names"]}


def run(store, inputs, grown, lines, folder, arms):
    base = None
    for a in ["whole", *(a for a in arms.split(",") if a != "whole")]:
        f, s, n = work(ground(store, inputs, grown, lines, **ARMS[a]))
        base = base or s
        if a != "whole" or not (Path(folder) / "whole.npz").exists():
            np.savez_compressed(Path(folder) / f"{a}.npz", **measures(f), cost=s / base, seconds=s)
        print(json.dumps({"arm": a, "cost": round(s / base, 3), "s a year": round(s, 4), "years timed": n}), flush=True)


def table(folder):
    got = {a: dict(np.load(Path(folder) / f"{a}.npz")) for a in ARMS if (Path(folder) / f"{a}.npz").exists()}
    names, kinds = got["whole"]["names"], ("index", "dry", "wetness", "depth")
    share = got["whole"]["share"]

    def off(a, b, k):  # without grown peat there is no class for bog, the last
        n = min(got[a][k].shape[1], got[b][k].shape[1])
        return got[a][k][:, :n] - got[b][k][:, :n]

    rms = lambda d: float(np.sqrt((d**2 * share[:, : d.shape[1]]).sum() / share[:, : d.shape[1]].sum()))  # noqa: E731
    luck = {k: float(np.sqrt(np.mean([rms(off(a, b, k)) ** 2 for a, b in (("whole", "luck-1"), ("whole", "luck-2"), ("luck-1", "luck-2"))]))) for k in kinds}
    print(f"squares {len(share)}; luck " + ", ".join(f"{k} {v:.4f}" for k, v in luck.items()))
    print("| Part | Cost | Index | Dry years | Wetness | Depth, m | Times luck, worst | Ground moved | Most moved | Verdict |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in got:
        if a in ("whole", "luck-1", "luck-2"):
            continue
        d = {k: off(a, "whole", k) for k in kinds}
        w = (s := share[:, : d["index"].shape[1]]) / s.sum()
        mean, times = {k: float((v * w).sum()) for k, v in d.items()}, {k: rms(v) / luck[k] for k, v in d.items()}
        moved = ((np.abs(d["index"]) > 0.05) | (np.abs(d["depth"]) > 0.25)) * w
        worst = max(times, key=times.get)
        small = all(abs(mean[k]) <= (0.05 if k == "depth" else 0.005) for k in kinds)
        verdict = "free" if times[worst] <= 1 and small else "rough" if times[worst] <= 3 else "earns its keep"
        most = int(np.argmax(moved.sum(0) / np.maximum(w.sum(0), 1e-9)))
        part = ARMS[a].get("worked", 100) / 100  # a repeated year is not worked, only handed on
        cost = float(got[a]["cost"]) if part == 1 else part + (1 - part) * AGAIN
        print(f"| {a} | {cost:.2f} | " + " | ".join(f"{mean[k]:+.3f} ({rms(d[k]):.3f})" for k in kinds) + f" | {times[worst]:.1f}, {worst} | {moved.sum():.1%} | {names[most]}, {moved.sum(0)[most] / w.sum(0)[most]:.0%} of it | {verdict} |")


if __name__ == "__main__":
    {"run": run, "table": table}[sys.argv[1]](*sys.argv[2:])
