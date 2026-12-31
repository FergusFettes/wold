"""What July warmth stands for on Britain's deep peat (leak_outsider.yaml, fourth round). Every never-ploughed building square of the peat map; nothing is grown.

uv run --with lerc --with scikit-learn python experiments/leak_july.py gather OUT KEPT COUNTRIES    layers and peat of each square, into KEPT/july.npz; England's depth is fetched
uv run --with scikit-learn python experiments/leak_july.py height OUT KEPT COUNTRIES               July at like height, height at like July
uv run --with scikit-learn python experiments/leak_july.py stand OUT KEPT COUNTRIES                each layer in the place of July and of height
uv run --with scikit-learn python experiments/leak_july.py thin OUT KEPT COUNTRIES                 shallow peat beside deep
uv run --with scikit-learn python experiments/leak_july.py lie OUT KEPT COUNTRIES                  how peat and each layer fall with height, northward and eastward
uv run --with scikit-learn python experiments/leak_july.py bend OUT KEPT COUNTRIES                 one curve of July for the three nations"""

import sys
from pathlib import Path

import leak_outsider as lo
import numpy as np
import pan_nation
import peat_deep
import peat_ground
import peat_sample
import wild_judge

BLOCK, FAR_BLOCK, DRAWS = 50, 100, 100  # km, km, times
NATIONS = {"England": 0, "Wales": 1, "Scotland": 2}
CLIMATE = ("sun hours, May to September", "damp of the air, summer", "height over the cloud base, summer", "height over the cloud base, year", "wind", "coldest month", "yearly swing", "day's highest, July", "rain falling as snow", "summer rain", "summer evaporation", "wettest months' rain")
SHAPE = ("flattest fifth", "flat share, under 4 degrees", "above the 2 km round", "above the 7 km round", "longest way to a hollow", "flat and above the 2 km round")
PEOPLE = ("names in 3 km", "names in 15 km", "way to 4 names", "ploughable ground in 11 km", "way to ploughable ground")


def raw_climate(at):
    from wold.sources import Raw
    from wold.sources.climate import _uk

    raw, got = Raw.default(download=False), {}
    for k in ("sun", "pv", "sfcWind", "tasmax", "tas"):
        a, t, res = _uk(str(raw.get("hadukgrid", f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")), k)
        x, y = at[:, 1] * 1000 + 500, (1230 - at[:, 0]) * 1000 - 500
        got[k] = a[:, ((t.f - y) // res).astype(int), ((x - t.c) // res).astype(int)].T.astype(float)
        got[k][np.abs(got[k]) > 1e6] = np.nan
    return got


def gather(out, kept, countries):
    from peat_missed import scottish_soils
    from scipy.ndimage import distance_transform_edt

    from wold.sources import Raw
    from wold.sources.climate import steam

    out, kept = Path(out), Path(kept)
    path, store = str(out / "peat-nation-a1ade48-coast/in-sea-open.npz"), str(out / "gb-a1ade48-coast/natural")
    with np.load(path) as z:
        at = z["at"]
        tan, pr, sun, tas = (z[k].astype(float) for k in ("p_slope", "k_pr", "k_sun", "k_tas"))
    r, c = at.T
    f = pan_nation.fetch(pan_nation.BRITAIN, "open", store).fields
    high, steep, m = f["elevation"][r, c].astype(float), np.degrees(np.arctan(tan[:, 0])), np.load(pan_nation.PEAT)
    eng, wales = peat_deep.england(at, countries)
    nation = np.select([eng, wales], [0, 1], 2)
    never = (steep > lo.STEEP) | (high > lo.HIGH)
    i = np.flatnonzero((m["part"][r, c] == 1) & never & ~(eng & peat_deep.shut(at)))
    grid = lambda v, fill=0.0: (lambda g: (g.__setitem__((r, c), v), g)[1])(np.full(m["part"].shape, fill))  # noqa: E731
    land, relief = grid(1.0), {}
    for name, half in (("above the 2 km round", 2), ("above the 7 km round", 7)):
        relief[name] = high - (wild_judge.around(grid(high), half) / np.maximum(wild_judge.around(land, half), 1))[r, c]
    farm = grid((~never & (high <= 250)).astype(float))
    _, _, slope, there = pan_nation.parts(store, at[i])
    way = pan_nation.parts(store, at[i])[0]
    nan = lambda v: np.where(there, v, np.nan)  # noqa: E731
    deg = np.degrees(np.arctan(slope))
    with np.load(kept / "lived.npz") as z:
        lived = z["lived"].astype(float)[::-1]  # its rows run from the south
    three = wild_judge.around(lived, 1)
    w, summer = raw_climate(at[i]), slice(4, 9)
    vapour = w["pv"] / 10
    dew = 237.3 * np.log(vapour / 0.6108) / (17.27 - np.log(vapour / 0.6108))
    base = 125 * (w["tas"] - dew)  # m from the ground up to where rising air makes cloud
    flat, up = np.nanmin(nan(deg), 1), relief["above the 2 km round"][i]
    v = {
        "rain": pr[i].sum(1), "slope": np.sqrt(steep[i]), "tight": np.nanmean(nan(peat_ground.tight(path, str(out / lo.UNITS), i, slope=slope).astype(float)), 1), "July": tas[i].max(1), "height": high[i] / 100, "north": (1230 - r[i]) / 100.0,
        "sun hours, May to September": w["sun"][:, summer].sum(1), "damp of the air, summer": (vapour / steam(w["tas"]))[:, summer].mean(1), "height over the cloud base, summer": -base[:, summer].mean(1), "height over the cloud base, year": -base.mean(1), "wind": w["sfcWind"].mean(1),
        "coldest month": tas[i].min(1), "yearly swing": np.ptp(tas[i], 1), "day's highest, July": w["tasmax"].max(1), "rain falling as snow": (pr[i] * np.clip((2.5 - tas[i]) / 5, 0, 1)).sum(1), "summer rain": pr[i][:, summer].sum(1), "summer evaporation": sun[i][:, summer].sum(1),
        "wettest months' rain": np.sort(pr[i], 1)[:, -4:].sum(1), "flattest fifth": -np.sqrt(flat), "flat share, under 4 degrees": np.nanmean(np.where(there, deg < 4, np.nan), 1), "above the 2 km round": up, "above the 7 km round": relief["above the 7 km round"][i],
        "longest way to a hollow": np.nanmax(nan(way), 1), "flat and above the 2 km round": ((flat < 4) & (up > 0)).astype(float), "names in 3 km": np.log1p(three[r[i], c[i]]), "names in 15 km": np.log1p(wild_judge.around(lived, 7)[r[i], c[i]]),
        "way to 4 names": np.log1p(distance_transform_edt(three < 4)[r[i], c[i]]), "ploughable ground in 11 km": (wild_judge.around(farm, 5) / np.maximum(wild_judge.around(land, 5), 1))[r[i], c[i]], "way to ploughable ground": np.log1p(distance_transform_edt(farm < 1)[r[i], c[i]]),
    }  # fmt: skip
    soils = scottish_soils(Raw.default(download=False))
    percent, scots = m["percent"][r[i], c[i]] / 100, nation[i] == 2
    deep, any_ = np.where(scots, soils["peat"][r[i], c[i]], percent), np.where(scots, (soils["peat"] + soils["peaty top"])[r[i], c[i]], np.nan)
    want = np.flatnonzero((nation[i] == 0) & (percent >= peat_deep.PEATY / 100))
    share = english(at[i[want]])
    e = nation[i] == 0
    deep[e], any_[e] = 0.0, percent[e]
    deep[want], any_[want] = share[:, 1], share[:, 0]
    np.savez_compressed(kept / "july.npz", at=at[i], nation=nation[i], deep=deep, any=any_, square=i, **{f"x {k}": a for k, a in v.items()})
    print({k: (int((nation[i] == n).sum()), int((deep[nation[i] == n] >= 0.5).sum())) for k, n in NATIONS.items()}, "squares, half deep;", "missing", {k: int((~np.isfinite(a)).sum()) for k, a in v.items() if (~np.isfinite(a)).any()})


def english(at):
    """Shares of each square with peaty soil of any depth and over 0.4 m, off the England Peat Map as peat_deep.py `fetch`."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import lerc

    p = peat_deep
    r, c = at.T
    first = (c * 1000 - p.LEFT) // p.CELL, (p.TOP - (1230 - r) * 1000) // p.CELL
    tiles = sorted({((y + j) // p.TILE, (x + i) // p.TILE) for x, y in zip(*first, strict=True) for i in (0, 99) for j in (0, 99)})

    def one(tile):
        with urllib.request.urlopen(p.URL.format(*tile), timeout=60) as got:
            code, v, on = lerc.decode(got.read())[:3]
        assert code == 0 and v.shape == (p.TILE, p.TILE)
        return np.where(np.ones_like(v, bool) if on is None else on.astype(bool), v, np.nan).astype("f4")

    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(tiles, pool.map(one, tiles), strict=True))
    scale, share = 100 if max(float(np.nanmax(v)) for v in got.values() if np.isfinite(v).any()) > 30 else 1, np.zeros((len(at), 2))
    for n, (x, y) in enumerate(zip(*first, strict=True)):
        j, i = np.mgrid[y : y + 100, x : x + 100]
        v = np.empty((100, 100))
        for a, b in set(zip((j // p.TILE).ravel().tolist(), (i // p.TILE).ravel().tolist(), strict=True)):
            on = (j // p.TILE == a) & (i // p.TILE == b)
            v[on] = got[a, b][j[on] % p.TILE, i[on] % p.TILE] / scale
        has = np.isfinite(v) & (v > 0)
        share[n] = has.mean(), (has & (v > p.DEEP + 1e-4)).mean()
    print(f"{len(tiles)} tiles for {len(at)} squares of England, divided by {scale}")
    return share


class Told:
    def __init__(self, kept):
        z = np.load(Path(kept) / "july.npz")
        self.v = {k[2:]: z[k].astype(float) for k in z.files if k.startswith("x ")}
        ok = np.isfinite(np.column_stack([*self.v.values(), z["deep"]])).all(1)
        self.v = {k: a[ok] for k, a in self.v.items()}
        self.at, self.nation, self.deep, self.any = (z[k][ok] for k in ("at", "nation", "deep", "any"))
        self.base = np.column_stack([self.v["rain"], self.v["rain"] ** 2, self.v["slope"], self.v["tight"]])
        self.near, self.wide = peat_sample.block(self.at, BLOCK), peat_sample.block(self.at, FAR_BLOCK)
        self.sets = {"Britain": self.nation >= 0, "Britain, nations apart": self.nation >= 0, "England and Wales": self.nation < 2, **{k: self.nation == n for k, n in NATIONS.items()}}

    def x(self, name, *layers):
        nations = [self.nation == n for n in (0, 1)] if name == "Britain, nations apart" else [self.nation == 0] if name == "England and Wales" else []
        return np.column_stack([*(self.v[k] for k in layers), self.base, *nations])

    def draws(self, i, n=DRAWS):
        rng, of = np.random.default_rng(1), [i[self.near[i] == b] for b in np.unique(self.near[i])]
        return [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(n)]


def fit(x, y):
    """A share's log odds by Newton's steps, with a faint pull to nought."""
    m, d = x.mean(0), np.maximum(x.std(0), 1e-9)
    z = np.c_[np.ones(len(y)), (x - m) / d]
    g, pull = np.zeros(z.shape[1]), np.r_[0.0, np.full(x.shape[1], 0.01)]
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(z @ g, -30, 30)))
        step = np.linalg.solve((z * (p * (1 - p))[:, None]).T @ z + np.diag(pull + 1e-9), z.T @ (y - p) - pull * g)
        g += np.clip(step, -3, 3)
        if np.abs(step).max() < 1e-6:
            break
    return g[1:] / d, lambda w: 1 / (1 + np.exp(-np.clip(g[0] + (w - m) / d @ g[1:], -30, 30)))


def off(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def ahead(t, name, y, i, *layers):
    """% by which the layers cut the misfit on 100 km blocks not learnt from, against rain, slope and tightness alone."""
    miss = []
    for x in (t.x(name), t.x(name, *layers)):
        p = np.zeros(len(y))
        for b in range(8):
            a = np.isin(t.wide, np.unique(t.wide)[np.random.default_rng(3).permutation(len(np.unique(t.wide))) % 8 == b])
            here, there = i[a[i]], i[~a[i]]
            if len(here):
                p[here] = fit(x[there], y[there])[1](x[here])
        miss.append(off(p[i], y[i]))
    return 100 * (1 - miss[1] / miss[0])


def ranged(t, name, y, i, layers, k):
    """The first `k` layers' log odds, with 5 to 95 % by blocks."""
    x = t.x(name, *layers)
    a, v = fit(x[i], y[i])[0][:k], np.array([fit(x[d], y[d])[0][:k] for d in t.draws(i)])
    return a, np.quantile(v, (0.05, 0.95), axis=0)


def height(out, kept, countries):
    t = Told(kept)
    print("log odds of deep peat, by share of ground, beside rain, its square, slope and tightness; July a degree, height 100 m; 5 to 95 % by 50 km blocks. Then % of misfit cut on other 100 km blocks")
    for name, on in t.sets.items():
        i = np.flatnonzero(on)
        told = [f"{len(i)} squares, {100 * t.deep[i].mean():.1f} % deep, July with height {np.corrcoef(t.v['July'][i], t.v['height'][i])[0, 1]:+.2f}"]
        for layers in (("July",), ("height",), ("July", "height"), ("July", "height", "north")):
            a, (p, q) = ranged(t, name, t.deep, i, layers, len(layers))
            told.append("+".join(layers) + " " + ", ".join(f"{b:+.2f} ({c:+.2f} to {d:+.2f})" for b, c, d in zip(a, p, q, strict=True)) + f" cuts {ahead(t, name, t.deep, i, *layers):+.1f} %")
        print(f"{name}: " + "; ".join(told), flush=True)
    s = lo.Squares(out, kept, countries)
    with np.load(Path(kept) / "law-plants.npz") as z:
        bog = s.share(z["bog"] * (z["tight"] & z["there"]))
    where = {tuple(a): n for n, a in enumerate(t.at)}
    own = np.array([where.get(tuple(a), -1) for a in s.at])
    for name, on in t.sets.items():
        j = np.flatnonzero((own >= 0) & (bog >= 0.2))
        i = own[j][on[own[j]]]
        a, (p, q) = ranged(t, name, t.deep, i, ("July", "height"), 2)
        print(f"where wold grows a fifth or more deep bog, {name}: {len(i)} squares, {100 * t.deep[i].mean():.0f} % deep; July {a[0]:+.2f} ({p[0]:+.2f} to {q[0]:+.2f}), height {a[1]:+.2f} ({p[1]:+.2f} to {q[1]:+.2f})", flush=True)


def stand(out, kept, countries):
    t = Told(kept)
    for name in ("Britain, nations apart", "England", "Wales", "Scotland"):
        i = np.flatnonzero(t.sets[name])
        july, tall = fit(t.x(name, "July")[i], t.deep[i])[0][0], fit(t.x(name, "height")[i], t.deep[i])[0][0]
        print(f"\n{name}: July alone {july:+.2f} a degree, cuts {ahead(t, name, t.deep, i, 'July'):+.1f} %; height alone {tall:+.2f} for 100 m, cuts {ahead(t, name, t.deep, i, 'height'):+.1f} %; both cut {ahead(t, name, t.deep, i, 'July', 'height'):+.1f} %")
        for kind, layers in (("climate", CLIMATE), ("shape", SHAPE), ("people", PEOPLE)):
            for k in layers:
                a, (p, q) = ranged(t, name, t.deep, i, ("July", k), 2)
                sd = t.v[k][i].std()
                h = fit(t.x(name, "height", k)[i], t.deep[i])[0][0]
                print(f"  {kind}, {k}: alone cuts {ahead(t, name, t.deep, i, k):+.1f} %, with July {ahead(t, name, t.deep, i, 'July', k):+.1f}; beside it July {a[0]:+.2f} ({p[0]:+.2f} to {q[0]:+.2f}), height {h:+.2f}; itself, for its own spread, {a[1] * sd:+.2f} ({p[1] * sd:+.2f} to {q[1] * sd:+.2f}); with July {np.corrcoef(t.v['July'][i], t.v[k][i])[0, 1]:+.2f}", flush=True)


def thin(out, kept, countries):
    t = Told(kept)
    for name in ("England", "Scotland"):
        i = np.flatnonzero(t.sets[name] & np.isfinite(t.any))
        whole = np.maximum(t.any, t.deep)
        thin_ = np.clip(whole - t.deep, 0, 1)
        some = i[whole[i] >= 0.2]
        print(f"{name}: {len(i)} squares; {len(some)} with a fifth or more peaty")
        for what, y, on in (("deep", t.deep, i), ("thin", thin_, i), ("any", np.clip(whole, 0, 1), i), ("deep part of what is peaty", t.deep / np.maximum(whole, 1e-6), some)):
            for layers in (("July",), ("July", "height"), ("July", "names in 15 km")):
                a, (p, q) = ranged(t, name, y, on, layers, len(layers))
                print(f"  {what}, {' + '.join(layers)}: " + ", ".join(f"{b:+.2f} ({c:+.2f} to {d:+.2f})" for b, c, d in zip(a, p, q, strict=True)), flush=True)
        for lo_, hi_ in ((0, 12.5), (12.5, 13.5), (13.5, 14.5), (14.5, 15.5), (15.5, 30)):
            j = i[(t.v["July"][i] >= lo_) & (t.v["July"][i] < hi_) & (t.v["rain"][i] > 1100)]
            print(f"  July {lo_} to {hi_}, over 1,100 mm of rain: {len(j)} squares, " + (f"deep {100 * t.deep[j].mean():.0f} %, thin {100 * thin_[j].mean():.0f} %" if len(j) else ""))


def lie(out, kept, countries):
    """What peat follows must fall with height, northward and eastward in peat's own proportions. Added after `height` and `stand` were read."""
    t = Told(kept)
    t.v["east"] = t.at[:, 1] / 100.0
    three, steep = ("height", "north", "east"), t.v["slope"] ** 2
    sets = {k: t.sets[k] for k in ("England and Wales", "England", "Wales", "Scotland")}
    sets |= {f"{k}, over 350 m": on & (t.v["height"] > 3.5) for k, on in sets.items()} | {f"{k}, under 350 m, so steep": on & (t.v["height"] <= 3.5) for k, on in sets.items()}
    for name, on in sets.items():
        i, nation = np.flatnonzero(on), name.split(",")[0]
        told = []
        for layers in (("July",), ("July", "height")):
            a, (p, q) = ranged(t, nation, t.deep, i, layers, len(layers))
            told.append("+".join(layers) + " " + ", ".join(f"{b:+.2f} ({c:+.2f} to {d:+.2f})" for b, c, d in zip(a, p, q, strict=True)))
        lo_, hi_ = np.quantile(t.v["July"][i], (0.05, 0.95))
        print(f"{name}: {len(i)} squares, {100 * t.deep[i].mean():.0f} % deep, July {lo_:.1f} to {hi_:.1f}, slope in the middle {np.median(steep[i]):.0f} degrees; " + "; ".join(told), flush=True)
    for name in ("England", "Wales", "Scotland", "England and Wales"):
        i = np.flatnonzero(t.sets[name])
        x = t.x(name, *three)
        draws = t.draws(i)
        peat = np.array([fit(x[d], t.deep[d])[0][:3] for d in [i, *draws]])
        print(f"{name}: peat's log odds for 100 m, 100 km north, 100 km east {peat[0].round(2).tolist()}, 5 to 95 % {np.quantile(peat[1:], (0.05, 0.95), axis=0).round(2).tolist()}")
        for k in ("July", "day's highest, July", "coldest month", "yearly swing", "summer evaporation", "sun hours, May to September", "height over the cloud base, summer", "height over the cloud base, year", "damp of the air, summer", "wind", "rain falling as snow"):
            y = t.v[k]
            own = np.array([np.linalg.lstsq(np.c_[np.ones(len(d)), x[d]], y[d], rcond=None)[0][1:4] for d in [i, *draws]])
            step = x[i][:, :3].std(0)
            cos = [float((a * step) @ (b * step) / np.linalg.norm(a * step) / np.linalg.norm(b * step)) for a, b in zip(peat, own, strict=True)]
            sign = np.sign(cos[0])
            gone = np.linalg.lstsq(np.c_[np.ones(len(i)), x[i]], y[i], rcond=None)[0]
            left = 1 - np.var(y[i] - np.c_[np.ones(len(i)), x[i]] @ gone) / np.var(y[i])
            print(f"  {k}: {own[0].round(2).tolist()}, likeness {sign * cos[0]:.2f} ({np.quantile(sign * np.array(cos[1:]), 0.05):.2f} to {np.quantile(sign * np.array(cos[1:]), 0.95):.2f}), {100 * left:.0f} % of it told by place, height and rain", flush=True)


def bend(out, kept, countries):
    """One curve of July for the nations: nothing to a warmth, then a steady fall. Added after `lie` was read."""
    t = Told(kept)
    july = t.v["July"]
    bends = np.arange(11, 15.1, 0.5)
    every = np.flatnonzero(t.nation >= 0)
    for k in bends:
        t.v["over"], t.v["under"] = np.maximum(july - k, 0), np.minimum(july - k, 0)
        cut = {n: ahead(t, n, t.deep, np.flatnonzero(t.sets[n]), "over") for n in ("Britain, nations apart", *NATIONS)}
        print(f"bend at {k}: misfit cut " + ", ".join(f"{n} {v:+.1f} %" for n, v in cut.items()))
    for k in (12.5, 13.0, 13.5):
        t.v["over"], t.v["under"] = np.maximum(july - k, 0), np.minimum(july - k, 0)
        for name in ("Britain, nations apart", "England and Wales", *NATIONS):
            i = np.flatnonzero(t.sets[name])
            for layers in (("under", "over"), ("under", "over", "height")):
                a, (p, q) = ranged(t, name, t.deep, i, layers, len(layers))
                print(f"bend at {k}, {name}, {int((july[i] > k).sum())} squares over: " + ", ".join(f"{n} {b:+.2f} ({c:+.2f} to {d:+.2f})" for n, b, c, d in zip(layers, a, p, q, strict=True)), flush=True)
    for name in ("England and Wales", "Scotland"):
        t.v["over"] = np.maximum(july - 13.0, 0)
        i, j = np.flatnonzero(t.sets[name]), np.setdiff1d(every, np.flatnonzero(t.sets[name]))
        g = fit(np.c_[t.v["over"], t.base][j], t.deep[j])[0][0]
        y, x = t.deep[i], t.base[i]
        best = min(np.arange(-6, 3, 0.02), key=lambda a, x=x, y=y, i=i, g=g: off(1 / (1 + np.exp(-(a + g * t.v["over"][i] + shared(t, j)(x)))), y))
        told = off(1 / (1 + np.exp(-(best + g * t.v["over"][i] + shared(t, j)(x)))), y)
        print(f"{name} foretold from the rest, its level alone fitted: fall over 13 there {g:+.2f}; misfit {told:.4f}, for {off(np.full(len(i), y.mean()), y):.4f} by its mean", flush=True)


def shared(t, j):
    c = fit(np.c_[np.maximum(t.v["July"] - 13.0, 0), t.base][j], t.deep[j])[0][1:]
    return lambda x: (x - t.base[j].mean(0)) @ c


if __name__ == "__main__":
    {"gather": gather, "height": height, "stand": stand, "thin": thin, "lie": lie, "bend": bend}[sys.argv[1]](*sys.argv[2:])
