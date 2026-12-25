"""The usual bogs and the bogs in parts on the ground as it lay before peat and silt (fens_laid.yaml). Bogs never meet the sea, so only fens the sea reaches are grown again, with some it never reaches as a check.

uv run python experiments/fens_laid.py grow BEFORE_IN.npz TODAY_IN.npz GROWN.npz [SQUARES=all] [PROCESSES=2]
uv run python experiments/fens_laid.py pack BEFORE_IN.npz GROWN.npz NATION.npz OUT.npz        the usual bogs, with these fens and the silt under them
uv run python experiments/fens_laid.py parts NATION_BEFORE.npz NATION.npz PARTS.npz OUT.npz    bogs in parts, the same
uv run python experiments/fens_laid.py tell BEFORE_IN.npz NATION_BEFORE.npz TODAY_IN.npz NATION.npz"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wold.history.grown import ON_SILT, Grown
from wold.history.nation import month, take
from wold.history.peat import RULES, START, fens
from wold.history.sea import Behind

CHECK, BLOCK, ON = 1000, 250, 10  # squares the sea never reaches, grown to see that nothing else has moved; at once; cm of peat to have any
SLACK = 0.01  # cm between two kinds of processor; the file is in whole cm and was grown on the box
USE = RULES["standard"] | {"washes": 3.0}


def sea(z):
    return Behind(*(z[f"s_{k}"].astype(float) for k in ("z", "sill", "far", "levels")))


def one(args):
    path, s = args
    z = np.load(path)
    p, at = take(z, s)
    b = sea(z).some(s)
    climate = lambda age: {k: v[:1] if k == "pet" else v for k, v in at(age).items()}  # noqa: E731
    return fens(p, climate, 1, silted=True, told=False, river=b, silt=b.silt(), height=z["s_height"][s], **month(20), **{k: v for k, v in USE.items() if k != "sea"})[:, :, 0].astype("f4")


def grow(before, today, out, squares="all", processes="2"):
    z, now, t = np.load(before), np.load(today), time.time()
    for k in now.files:
        if not k.startswith("s_") and not np.array_equal(z[k], now[k], equal_nan=now[k].dtype.kind == "f"):
            raise ValueError(f"{k} is not the same in both")
    plain, reach = z["floodplain"] > 0.01, np.zeros(len(z["at"]), bool)
    for b in (sea(z), sea(now)):
        for age in range(0, START + 1, 100):
            reach |= b(age) > 0
    rng = np.random.default_rng(0)
    wet, dry = np.flatnonzero(plain & reach), np.sort(rng.permutation(np.flatnonzero(plain & ~reach))[:CHECK])
    s = np.r_[wet, dry] if squares == "all" else rng.permutation(np.r_[wet, dry])[: int(squares)]
    print(f"{plain.sum():,} floodplains, the sea ever reaches {len(wet):,}; grown here {len(s):,}", flush=True)
    with ProcessPoolExecutor(int(processes)) as pool:
        got = np.concatenate(list(pool.map(one, [(before, s[i:i + BLOCK]) for i in range(0, len(s), BLOCK)])), 2)
    np.savez_compressed(out, s=s, reach=reach[s], fen=got[0], silt=got[1])
    print(f"{time.time() - t:.0f} s", flush=True)


def cm(v):
    return np.round(v * 100).astype("u2")


def pack(before, grown, nation, out):
    with np.load(before) as z, np.load(grown) as g, np.load(nation) as n:
        assert np.array_equal(z["at"], n["at"]) and json.loads(str(n["rules"])) == USE
        s, never = g["s"], ~g["reach"]
        gap = np.abs(100 * g["fen"][:, never].astype(float) - n["fen"][:, 0][:, s[never]])
        print(f"{never.sum()} squares the sea never reaches, {gap.size:,} depths: over half a cm off the file's whole cm on {(gap > 0.5).sum()}, by {max(gap.max() - 0.5, 0):.4f} cm at most; silt there {g['silt'][:, never].max()}")
        if gap.max() > 0.5 + SLACK or g["silt"][:, never].max() > 0:
            sys.exit(1)
        fen, silt = n["fen"].copy(), np.zeros_like(n["fen"])
        fen[:, 0, s], silt[:, 0, s] = cm(g["fen"]), cm(g["silt"])
        np.savez_compressed(out, **{k: n[k] for k in n.files if k != "fen"}, **{ON_SILT: fen, "silt": silt})


def parts(before, nation, path, out):
    with np.load(before) as b, np.load(nation) as n, np.load(path) as p:
        at = {(int(r), int(c)): i for i, (r, c) in enumerate(b["at"])}
        s = np.array([at[int(r), int(c)] for r, c in p["at"]])
        assert np.array_equal(p["fen"], n["fen"][:, 0][:, s])
        np.savez_compressed(out, **{k: p[k] for k in p.files if k != "fen"}, **{ON_SILT: b[ON_SILT][:, 0][:, s], "silt": b["silt"][:, 0][:, s]})
        print(f"{len(s):,} squares")


def tell(before_in, before, today_in, today):
    z = np.load(before_in)
    rows, columns = z["at"].T
    east, north, plain = columns + 0.5, 1229.5 - rows, z["floodplain"] > 0.01
    where = {"the Fens": (east > 510) & (east < 570) & (north > 270) & (north < 340), "Somerset": (east > 325) & (east < 355) & (north > 125) & (north < 155), "all floodplains": plain}
    runs = {"before": Grown.read(before_in, before, rows, columns, START), "today's": Grown.read(today_in, today, rows, columns, START)}
    print("bogs the same to the bit:", np.array_equal(runs["before"].bog, runs["today's"].bog))
    for name, w in where.items():
        w = w & plain
        for run, g in runs.items():
            on = g.fen[:, w] >= ON / 100
            last = on[-1]
            first = g.age[on[:, last].argmax(0)] if last.any() else [np.nan]
            print(f"{name}, {run}: {w.sum():,} squares, peat now on {last.mean():.1%}, middle {np.median(g.fen[-1, w][last]):.2f} m, begun {np.quantile(first, [0.9, 0.5, 0.1])}")
            for age in (6000, 4000, 2000, 0):
                bog, fen, over = g.at(age)
                silt = 0 if g.silt is None else g.silt[np.flatnonzero(g.age >= age)[-1], w]
                print(f"   {age:5d} BP: peat {(fen[w] >= ON / 100).mean():.0%}, river over the ground by any {(over[w] < 0).mean():.0%}, by 0.5 m {(over[w] < -0.5).mean():.0%}; 2 m of silt or more {np.mean(silt >= 2):.0%}")


if __name__ == "__main__":
    {"grow": grow, "pack": pack, "parts": parts, "tell": tell}[sys.argv[1]](*sys.argv[2:])
