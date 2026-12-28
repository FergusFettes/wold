"""Hill soil that lets water off sideways at the speed measured in Britain, and not at the speed of steep forest slopes abroad (hill_side.yaml).

uv run python experiments/hill_side.py grow IN.npz STORE OUT.npz PROCESSES SIDE SEED [SQUARES]                                   SIDE, m a day today; the squares over 200 m alone, five soils each
uv run python experiments/hill_side.py score IN.npz STORE WAYS.npz COUNTRIES.geojson WORKING.npz=OUT.npz ...                 one pair a seed; WORKING of pan_nation.py `grow`, by the sun
uv run python experiments/hill_side.py low IN.npz STORE WAYS.npz COUNTRIES.geojson WORKING.npz=OUT.npz ...                   looked at after: how much of the miss in England and Wales is low ground's

Low ground keeps the growths of pan_nation.py. What lies under each fifth is laid on afterwards, by pit_layer.py's arms."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pan_nation
import peat_sample
import pit_layer
import tight_leak
from finer_peat import right
from peat_early import CLAYEY

from wold.history import peat
from wold.history.guard import before
from wold.sources.ground import SUPERFICIAL

KEEP = ("tight shut, rest free", "tight shut, rest layer", "tight leaks 0.2, rest free", "tight leaks 0.2, rest layer", "tight leaks 0.2, rest pits 0.2, bare hills", "tight leaks 0.2, rest pits 0.2, all hills", "all ground leaks 0.2")
CHOSEN = "tight leaks 0.2, rest pits 0.2, all hills"  # named before the national run


def one(args):
    side, *rest = args
    pan_nation.SIDE = side
    return pan_nation.one(tuple(rest))


def grow(path, store, out, processes, side, seed, squares="0"):
    t, q, f = time.time(), np.load(peat_sample.PICKED), tight_leak.ground(store)
    r, c = q["at"].T
    hills = np.flatnonzero(f["elevation"][r, c] >= peat_sample.HILL_M)
    hills = np.sort(np.random.default_rng(1).permutation(hills)[: int(squares) or None])
    s, (way, tan, _, there) = q["square"], f["parts"]
    clayey = np.isin(np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int), [SUPERFICIAL.index(k) for k in CLAYEY])
    i, k = np.nonzero(there[hills])
    i = hills[i]
    bits = np.array_split(np.random.default_rng(0).permutation(len(i)), max(1, len(i) // 250))
    bog = np.full((len(pan_nation.SOILS), *way.shape), np.nan, "f4")
    jobs = [(n, b) for n in range(len(bog)) for b in bits]
    with ProcessPoolExecutor(int(processes)) as pool:
        for (n, b), got in zip(jobs, pool.map(one, [(side, path, s[i[b]], way[i[b], k[b]], tan[i[b], k[b]], clayey[i[b]], pan_nation.SOILS[n], "sun", "working", int(seed)) for n, b in jobs]), strict=True):
            bog[n][i[b], k[b]] = got[-1]
    np.savez_compressed(out, at=q["at"], hills=hills, bog=bog)
    print(f"{side} m a day, seed {seed}: {len(hills):,} squares, {len(i):,} fifths, {time.time() - t:.0f} s; bog today, % of fifths:", {str(v): round(100 * float((b[i, k] >= peat.BOG_M).mean()), 1) for v, b in zip(pan_nation.SOILS, bog, strict=True)}, flush=True)


def score(path, store, ways, countries, *pairs):
    g, m = pit_layer.Ground(path, store, ways, countries), np.load(pan_nation.PEAT)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all()
    mapped, high = (m["percent"][r, c] >= 50).astype(float), g.high[:, 0]
    g.regions["Scotland's hills"] = g.regions["Scotland"] & high
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(tight_leak.DRAWS)]
    lead = lambda b, i, by: float(np.subtract(*right(b[i], mapped[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    print("squares and % mapped:", {k: (int(on.sum()), round(100 * float(mapped[on].mean()), 1)) for k, on in g.regions.items()})
    for pair in pairs:
        fast, slow = (np.load(v) for v in pair.split("="))
        assert (fast["at"] == g.at).all() and (slow["at"] == g.at).all() and (slow["hills"] == np.flatnonzero(high)).all()
        peat_m = fast["bog"][:, -1]
        before_, now = (pit_layer.arms(g, (v >= peat.BOG_M).astype(float)) for v in (peat_m, np.where(high[:, None], np.nan_to_num(slow["bog"]), peat_m)))
        for name in KEEP:
            b, a, text = now[name], before_[name], []
            for region, here in g.regions.items():
                i = np.flatnonzero(here)
                text.append(f"{region} {100 * b[i].mean():.1f} % (was {100 * a[i].mean():.1f}), right {right(b[i], mapped[i], g.wet[i])[0]:.1f}, lead {lead(b, i, g.wet):+.1f} (was {lead(a, i, g.wet):+.1f}), over rain drained by slope {lead(b, i, g.drained):+.1f}")
                if region in ("all", "England and Wales", "its hills"):
                    two = np.array([(lead(b, j, g.wet), lead(a, j, g.wet), lead(b, j, g.drained)) for d in draws for j in [d[here[d]]]])
                    text[-1] += f" (lead {np.nanpercentile(two[:, 0], [5, 95]).round(1).tolist()}, less the fast one's {np.nanpercentile(two[:, 0] - two[:, 1], [5, 95]).round(1).tolist()}, over drained {np.nanpercentile(two[:, 2], [5, 95]).round(1).tolist()})"
            print(f"{pair.split('=')[1].split('/')[-1]}, {'* ' if name == CHOSEN else ''}{name}: " + "; ".join(text), flush=True)


def low(path, store, ways, countries, *pairs):
    """The chosen arm in England and Wales, as grown, with its low ground bare of bog, and with the low ground's bog cut evenly to the amount mapped. Then each nation apart, as grown, for their maps count different peat."""
    g, m = pit_layer.Ground(path, store, ways, countries), np.load(pan_nation.PEAT)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all()
    mapped, high, i = (m["percent"][r, c] >= 50).astype(float), g.high[:, 0], np.flatnonzero(g.regions["England and Wales"])
    under, wales = ~high[i], pit_layer.welsh(countries, g.at, g.regions["England and Wales"])[i]
    print(f"low ground: {under.sum()} squares, {mapped[i][under].sum():.0f} mapped, {mapped[i][~under].sum():.0f} on hills")
    for pair in pairs:
        fast, slow = (np.load(v)["bog"] for v in pair.split("="))
        peat_m = np.where(high[:, None], np.nan_to_num(slow), fast[:, -1])
        whole, was = (pit_layer.arms(g, (v >= peat.BOG_M).astype(float))[CHOSEN] for v in (peat_m, fast[:, -1]))
        b = whole[i]
        for name, v in {"as grown": b, "low ground bare": np.where(under, 0, b), "low ground cut to its mapped amount": np.where(under, b * mapped[i][under].sum() / b[under].sum(), b)}.items():
            mine, rain = right(v, mapped[i], g.wet[i])[:2]
            hard = right(v, mapped[i], g.drained[i])[1]
            print(f"{pair.split('=')[1].split('/')[-1]}, {name}: {v.sum():.0f} squares' worth of bog, {v[under].sum():.0f} on low ground; right {mine:.1f}, lead {mine - rain:+.1f}, over rain drained by slope {mine - hard:+.1f}")
        with np.load(path) as z:
            rain_mm = z["k_pr"][np.load(peat_sample.PICKED)["square"]].sum(1)[i]
        wet = {f"{a} to {z}": (rain_mm >= a) & (rain_mm < z) & under for a, z in ((0, 900), (900, 1300), (1300, 9999))}
        for nation, there in {"both": wales | ~wales, "England": ~wales, "Wales": wales}.items():
            print(f"  low ground by rain, mm, {nation}: squares, bog grown, mapped:", {k: (int((on & there).sum()), round(float(b[on & there].sum()), 1), int(mapped[i][on & there].sum())) for k, on in wet.items()})
        cymru = np.isin(np.arange(len(high)), i[wales])
        england = g.regions["England and Wales"] & ~cymru
        for name, on in {"England": england, "England's hills": england & high, "England's low ground": england & ~high, "Wales": cymru, "Wales's hills": cymru & high, "Scotland": g.regions["Scotland"], "all but Wales": ~cymru}.items():
            j, text = np.flatnonzero(on), []
            for v in (whole, was):
                mine, rain = right(v[j], mapped[j], g.wet[j])[:2]
                text.append(f"{v[j].sum():.0f} grown, lead {mine - rain:+.1f}, over rain drained by slope {mine - right(v[j], mapped[j], g.drained[j])[1]:+.1f}")
            print(f"  {name}, {len(j)} squares, {mapped[j].sum():.0f} mapped: {text[0]} (was {text[1]})")


if __name__ == "__main__":
    {"grow": grow, "score": score, "low": low}[sys.argv[1]](*sys.argv[2:])
