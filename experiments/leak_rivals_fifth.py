"""Why high, steep ground grows half its peat, and Welsh surplus on rough and farmed ground (leak_rivals.yaml, fifth round). Building squares alone.

Arguments as leak_rivals_fourth.py. LANDIS as leak_rivals_third.py: counts and shares are told, never a boring.
uv run --with scikit-learn python experiments/leak_rivals_fifth.py free OUT STORE COUNTRIES ARMS                  missing peat on ground called tight and not
uv run --with scikit-learn python experiments/leak_rivals_fifth.py grow OUT STORE COUNTRIES ARMS TO.npz PROCESSES     never-ploughed fifths, all shut, one thing changed at a time
uv run --with scikit-learn python experiments/leak_rivals_fifth.py why OUT STORE COUNTRIES ARMS GROWN.npz
uv run --with scikit-learn python experiments/leak_rivals_fifth.py rough OUT STORE COUNTRIES ARMS LANDIS"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import leak_rivals as lr
import leak_rivals_deep as ld
import leak_rivals_fourth as l4
import leak_rivals_third as l3
import numpy as np
from bog_set import CLOGS, SIDE
from peat_early import Sloping

from wold.engine.core import _look
from wold.history import nation, peat

ARMS = {"as it is": {}, "rain up 10 %": {"rain": 1.1}, "evaporation down 20 %": {"air": 0.8}, "sideways 0.81 m a day": {"side": 0.81}, "growth 2 degrees warmer": {"warmer": 2.0}, "0.3 m of peat at the start": {"given": 0.3}, "none washed out": {"washes": 0.0}}
MANY, LINE = 1500, 14.5
MADE = peat.made


def one(args):
    path, s, way, tan, clayey, arm = args
    how = ARMS[arm]
    with np.load(path) as z:
        p, at = nation.take(z, s)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.ones((len(s), 1), bool))
    side = how.get("side", float(SIDE)) * 1000 / _look(p.texture, (2,))[..., 0]
    Working = type("Working", (Sloping,), {"clayey": clayey[:, None], "clogs": CLOGS, "side": side})

    def air(age):
        k = {n: v[1:2] if n == "pet" else v for n, v in at(age).items()}
        return k | {"pr": k["pr"] * how.get("rain", 1.0), "pet": k["pet"] * how.get("air", 1.0)}

    with patch.object(peat, "Engine", Working), patch.object(peat, "made", lambda t: MADE(t + how.get("warmer", 0.0))):
        bog, lost = peat.bogs(p, air, 1, seed=0, washes=how.get("washes", peat.WASHED), given=how.get("given", 0.0), **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[-1, 0]


class Ground:
    def __init__(self, out, store, countries, arms):
        self.d = d = ld.Deep(out, store, countries)
        self.path, self.f, self.s, self.clayey, self.ways = l4.ready(out, store, arms)
        self.held, self.there = l4.tight(self.path, self.f, self.ways["mapped"], {})
        self.least = np.where(d.scots, 0.5, 0.4)[:, None]
        with np.load(Path(arms) / "sun-working-0.npz") as z:
            assert (z["at"] == d.g.at).all()
            self.bog = np.nan_to_num(z["bog"][:2, -1])
        self.wild = d.known & ((d.high >= l3.HIGH_M) | (d.g.slope >= l3.STEEP_DEG))
        self.places = {**d.nations, "all": np.ones(len(d.known), bool)}

    def share(self, v):
        return (v * self.there).mean(1) * self.d.free

    def now(self):
        return self.share(np.where(self.held, self.bog[0], self.bog[1]) >= self.least)


def free(*paths):
    g = Ground(*paths)
    d, now = g.d, g.now()
    deep = d.deep
    tight = g.share(g.held)
    loose = np.maximum(1 - tight, 0)
    missing = np.maximum(deep - now, 0)
    sure = np.minimum(np.maximum(deep - tight, 0), missing)
    even = missing * np.clip(loose / np.maximum(1 - now, 1e-9), 0, 1)
    most = np.minimum(missing, loose)
    shut, open_ = g.share(g.bog[0] >= g.least), g.share(g.bog[1] >= g.least)
    for kind, on in (("every square", d.known), ("never ploughed", g.wild)):
        for name, i in g.places.items():
            k = i & on
            part = lambda v, k=k: lr.ranged(d, lambda q: 100 * v[q[k[q]]].sum() / missing[q[k[q]]].sum(), 0)  # noqa: E731
            print(f"{kind}, {name}: {k.sum()} squares, tight {100 * tight[k].mean():.0f} %; mapped {100 * deep[k].mean():.1f}, grown {100 * now[k].mean():.1f}, missing {100 * missing[k].mean():.1f}, surplus {100 * np.maximum(now - deep, 0)[k].mean():.1f}; of the missing on free ground, %: certain {part(sure)}, even {part(even)}, most {part(most)}; "
                  f"grown if all were shut {100 * shut[k].mean():.1f} (less mapped {lr.ranged(d, lambda q, k=k: 100 * (shut - deep)[q[k[q]]].mean())}), if all were free {100 * open_[k].mean():.2f}")
    print("nine cells, slope by spare rain: squares, mapped, grown, if all were shut, tight %")
    cut = np.quantile(d.spare[d.known], (1 / 3, 2 / 3))
    wet, lean = np.digitize(d.spare, cut), np.digitize(d.g.slope, (4, 8))
    for a, slope in enumerate(("under 4", "4 to 8", "over 8")):
        for b, rain in enumerate((f"under {cut[0]:.0f} mm", "middle", f"over {cut[1]:.0f}")):
            k = d.known & (lean == a) & (wet == b)
            if k.any():
                print(f"  {slope} degrees, {rain}: {k.sum()}, {100 * deep[k].mean():.1f}, {100 * now[k].mean():.1f}, {100 * shut[k].mean():.1f}, {100 * tight[k].mean():.0f}")
    _, _, slope, there = g.f["parts"]
    for name, i in g.places.items():
        k = (i & g.wild)[:, None] & there
        a, b = k & g.held, k & ~g.held
        deg = np.degrees(np.arctan(slope))
        text = lambda q: f"slope {np.median(deg[q]):.1f}, bog when shut {100 * (g.bog[0] >= g.least)[q].mean():.1f} %, any peat of 0.1 m {100 * (g.bog[0] >= 0.1)[q].mean():.1f} %"  # noqa: E731
        gentle = l4.tight(g.path, g.f | {"parts": (*g.f["parts"][:2], np.minimum(slope, np.tan(np.radians(3))), there)}, g.ways["mapped"], {})[0]
        print(f"never-ploughed fifths, {name}: tight {a.sum()}, {text(a)}; free {b.sum()}, {text(b)}; of the free, tight if no steeper than 3 degrees {100 * gentle[b].mean():.0f} %")


def grow(*paths):
    *paths, to, processes = paths
    g, t = Ground(*paths), time.time()
    way, tan, _, _ = g.f["parts"]
    r, k = np.nonzero(g.there & g.wild[:, None])
    pick = np.sort(np.random.default_rng(6).permutation(len(r))[:MANY])
    r, k = r[pick], k[pick]
    jobs = [(n, b) for n in range(len(ARMS)) for b in np.array_split(np.arange(len(r)), 6)]
    bog, names = np.zeros((len(ARMS), len(r)), "f4"), list(ARMS)
    with ProcessPoolExecutor(int(processes)) as pool:
        for (n, b), got in zip(jobs, pool.map(one, [(g.path, g.s[r[b]], way[r[b], k[b]], tan[r[b], k[b]], g.clayey[r[b]], names[n]) for n, b in jobs]), strict=True):
            bog[n, b] = got
    np.savez_compressed(to, row=r, part=k, arms=np.array(names), bog=bog)
    print(f"{len(r)} of {len(pick)} fifths, {time.time() - t:.0f} s")


def why(*paths):
    *paths, grown = paths
    g, z = Ground(*paths), np.load(grown)
    d, r, k, bog = g.d, z["row"], z["part"], z["bog"]
    on = (bog >= g.least[r].T) * d.free[r]
    held, block = g.held[r, k], d.g.block[r]
    rng, of = np.random.default_rng(1), [np.flatnonzero(block == b) for b in np.unique(block)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(400)]
    for kind, w in (("shut everywhere", np.ones(len(r), bool)), ("on tight ground alone", held)):
        for name, i in g.places.items():
            q = i[r] & w
            print(f"{kind}, {name}: {q.sum()} fifths, mapped on their squares {100 * d.deep[r][q].mean():.1f}, grown {100 * on[0][q].mean():.1f}, peat under 0.1 m {100 * (bog[0][q] < 0.1).mean():.0f} %, from there to the line {100 * ((bog[0] >= 0.1) & (on[0] == 0))[q].mean():.0f} %")
            for n, arm in enumerate(z["arms"].tolist()[1:], 1):
                moved = [100 * (on[n] - on[0])[j[q[j]]].mean() for j in draws if q[j].any()]
                print("    {}: {:+.1f} ({:+.1f} to {:+.1f})".format(arm, 100 * (on[n] - on[0])[q].mean(), *np.quantile(moved, (0.05, 0.95))))


def rough(*paths):
    *paths, landis = paths
    g = Ground(*paths)
    d, now = g.d, g.now()
    at, peaty, use, slope = l3.borings(paths[0], landis, {tuple(v) for v in l3.building(paths[0])[0]})
    where = {tuple(v): n for n, v in enumerate(d.g.at)}
    row = np.array([where.get(tuple(v), -1) for v in at])
    england, wales = l3.peat_deep.england(at, paths[2])
    is_rough = np.array([any(w in v for w in l3.ROUGH) for v in use])
    farmed = np.array([any(w in v for w in l3.FARMED) for v in use]) & ~is_rough
    print("borings in Wales:", int(wales.sum()), "of them on sampled squares", int((wales & (row >= 0)).sum()))
    m = np.load(lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][at[:, 0], at[:, 1]] / 100
    with np.load(g.path) as z:
        n = {tuple(v): j for j, v in enumerate(z["at"])}
        n = np.array([n[tuple(v)] for v in at])
        warm, spare = z["k_tas"][n].max(1), (z["k_pr"][n] - z["k_sun"][n]).sum(1)
    steep = (np.nan_to_num(slope) >= l3.STEEP_CLASS) | (g.f["elevation"][at[:, 0], at[:, 1]] >= l3.HIGH_M)
    block = (at[:, 0] // 20) * 100 + at[:, 1] // 20
    rng = np.random.default_rng(1)

    def tell(name, on):
        if on.sum() < 10:
            return print(f"  {name}: {on.sum()} borings, too few")
        i = np.flatnonzero(on)
        of = [i[block[i] == b] for b in np.unique(block[i])]
        def got(j):
            s = j[row[j] >= 0]
            return [100 * peaty[j].mean(), 100 * m[j].mean(), 100 * now[row[s]].mean() if len(s) else np.nan, 100 * (now[row[s]] - peaty[s]).mean() if len(s) else np.nan]
        again = np.array([got(np.concatenate([of[v] for v in rng.integers(len(of), size=len(of))])) for _ in range(400)])
        low, top = np.nanquantile(again, (0.05, 0.95), 0)
        print(f"  {name}: {on.sum()} borings, {(on & (row >= 0)).sum()} on grown squares, {len(of)} blocks, July {warm[on].mean():.1f}, spare {spare[on].mean():.0f} mm; " + "; ".join(f"{k} {a:.1f} ({b:.1f} to {c:.1f})" for k, a, b, c in zip(("peat found", "peat mapped on the square", "grown", "grown less found"), got(i), low, top, strict=True)))

    for land, here in (("Wales", wales), ("England", england)):
        print(land)
        for name, k in (("rough", is_rough), ("farmed", farmed), ("not told", ~is_rough & ~farmed)):
            for text, w in ((f"July over {LINE}", warm > LINE), (f"July {LINE} or under", warm <= LINE)):
                tell(f"{name}, {text}", here & k & w)
            for low in (14.5, 15.0, 15.5):
                tell(f"{name}, July {low} to {low + 0.5}, not steep nor high", here & k & (warm > low) & (warm <= low + 0.5) & ~steep)


if __name__ == "__main__":
    {"free": free, "grow": grow, "why": why, "rough": rough}[sys.argv[1]](*sys.argv[2:])
