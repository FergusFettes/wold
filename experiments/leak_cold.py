"""What keeps cold, wet ground free of deep peat, where the growth law of cores abroad would fill it (leak_outsider.yaml, sixth round). Building squares alone; nothing is grown.

RANGE is the out folder of exp/leak-range (20cd0e1), read only; TENTHS the mean slope, degrees, of each tenth of a square's ground, gentlest first, from Ordnance Survey's 50 m heights.
uv run --with scikit-learn python experiments/leak_cold.py soils OUT KEPT COUNTRIES                      what the soil map of Scotland has on each building square, into KEPT/cold-soils.npz
uv run --with scikit-learn python experiments/leak_cold.py account OUT KEPT COUNTRIES RANGE             what stands where the law would have deep peat, by warmth
uv run --with scikit-learn python experiments/leak_cold.py slope OUT KEPT COUNTRIES RANGE TENTHS        deep peat by slope inside the square, and the law cut by each rival
uv run --with scikit-learn python experiments/leak_cold.py controls OUT KEPT COUNTRIES RANGE TENTHS     the same cut made evenly, or learnt outside Scotland; what warmth, wind and rain add to slope
uv run --with openpyxl --with scikit-learn python experiments/leak_cold.py tops OUT KEPT COUNTRIES RANGE SSKIB.xlsx     how thick the peaty tops are, and wold's peat on them"""

import sys
from pathlib import Path

import leak_july as lj
import leak_outsider as lo
import numpy as np
import pan_nation
import peat_sample

KINDS = ("deep peat", "wet, thin peaty top", "peat on rock, thin", "mountain soil", "rock and thin soil", "free draining", "wet mineral", "other")
OF = {"Peaty gleys": 1, "Peaty gleyed podzols": 1, "Peaty alluvial soils": 1, "Humic gleys": 1, "Peaty rankers": 2, "Subalpine podzols": 3, "Alpine podzols": 3, "Lithosols": 4, "Rock": 4, "Scree": 4, "Regosols": 4, "Calcareous regosols": 4,
      "Rankers": 4, "Podzolic rankers": 4, "Podzolic ranker": 4, "Brown rankers": 4, "Brown rendzinas": 4, "Humus-iron podzols": 5, "Brown earths": 5, "Brown magnesian soils": 5, "Brown calcareous soils": 5, "Noncalcareous gleys": 6, "Calcareous gleys": 6, "Magnesian gleys": 6}  # fmt: skip
ERODED, WARMTH, SLOPES = (603, 605, 606), (-9, 6, 7, 8, 99), (0, 3, 7, 11, 15, 25, 90)  # units of eroded peat; yearly mean, degC; degrees
LAWS = {"the cores' law": "reading-R2-0.7-cores.npz", "wold's own": "reading-R2-0.7.npz"}


def shapes():
    import geopandas as gpd

    from wold.sources import Raw

    p = Raw.default(download=False).find("hutton/soils250k_v1_4.zip")
    return gpd.read_file(f"/vsizip/{p.resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp", columns=["QMUNIT", *(f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_", "SERCDE"))])


def soils(out, kept, countries):
    from rasterio.features import rasterize

    from wold.grid import Grid
    from wold.history.guard import BRITAIN

    g, of = shapes(), Grid("EPSG:27700", 200, *BRITAIN)
    share = np.zeros((len(g), len(KINDS) + 1))
    for i in range(1, 9):
        part, group, kind = g[f"PCENT{i}"].astype(float).fillna(0).to_numpy() / 100, g[f"MSG13_{i}"].fillna(""), g[f"MSSG13_{i}"].fillna("")
        k = np.where(group.str.endswith("peats"), 0, kind.map(OF).fillna(7)).astype(int)
        np.add.at(share, (np.arange(len(g)), k), part)
    share[:, -1] = share[:, 0] * np.isin(g["QMUNIT"], ERODED)
    m = np.load(pan_nation.PEAT)
    r, c = np.nonzero(m["part"] == 1)
    got = []
    for k in range(share.shape[1]):
        fine = rasterize(zip(g.geometry, share[:, k], strict=True), of.shape, fill=np.nan, transform=of.transform, dtype="float32").reshape(1230, 5, 660, 5).swapaxes(1, 2)[r, c].reshape(-1, 25)
        n = np.isfinite(fine).sum(1)
        got.append(np.where(n > 12, np.nansum(fine, 1) / np.maximum(n, 1), np.nan))
    got = np.column_stack(got)
    ok = np.isfinite(got).all(1)
    np.savez_compressed(Path(kept) / "cold-soils.npz", at=np.column_stack([r, c])[ok], share=got[ok])
    print(ok.sum(), "squares; shares add to", np.round(np.quantile(got[ok][:, :-1].sum(1), (0.05, 0.5, 0.95)), 2))


class Cold:
    """The sample with both laws' deep bog, and Scotland's building squares whole."""

    def __init__(self, out, kept, countries, folder, tenths=None):
        s = self.s = lo.Squares(out, kept, countries)
        with np.load(Path(folder) / "prepared.npz") as z:
            where = {tuple(v): n for n, v in enumerate(z["at"])}
            n = np.array([where[tuple(v)] for v in s.at])
            self.fifth = np.degrees(np.arctan(z["slope"][n]))
        cut = np.where(s.scots, 0.5, 0.4)[:, None]
        self.depth = {k: np.load(Path(folder) / v)["deep"][n] for k, v in LAWS.items()}
        self.law = {k: (v >= cut).mean(1) * s.free for k, v in self.depth.items()}
        with np.load(Path(kept) / "cold-soils.npz") as z:
            self.at, self.share = z["at"], z["share"]
        with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
            here = {tuple(v): j for j, v in enumerate(z["at"])}
            j = np.array([here.get(tuple(v), -1) for v in self.at])
            self.at, self.share, j = self.at[j >= 0], self.share[j >= 0], j[j >= 0]
            self.warm, self.rain = z["k_tas"][j].mean(1).astype(float), z["k_pr"][j].sum(1).astype(float)
        row = {tuple(v): j for j, v in enumerate(self.at)}
        self.row = np.array([row.get(tuple(v), -1) for v in s.at])
        self.year = s.tas.mean(1)
        self.block, rng = peat_sample.block(self.at, 50), np.random.default_rng(1)
        of = [np.flatnonzero(self.block == b) for b in np.unique(self.block)]
        self.draws = [np.concatenate([of[v] for v in rng.integers(len(of), size=len(of))]) for _ in range(200)]
        if tenths:
            t = np.load(tenths)["slope"].astype(float)
            self.t_all, self.t = t[self.at[:, 0], self.at[:, 1]], t[s.at[:, 0], s.at[:, 1]]


def ends(v):
    return f"({np.nanquantile(v, 0.05):.0f} to {np.nanquantile(v, 0.95):.0f})"


def account(out, kept, countries, folder):
    d = Cold(out, kept, countries, folder)
    s, band, sample = d.s, np.digitize(d.warm, WARMTH[1:-1]), np.digitize(d.year, WARMTH[1:-1])
    print("sample, by yearly warmth under 6, 6 to 7, 7 to 8, over 8: squares; % deep mapped, by the cores' law, by wold's own; height, m")
    for name, on in {"Britain": s.known, "Scotland": s.known & s.scots, "England and Wales": s.known & ~s.scots}.items():
        print(f"  {name}: " + "; ".join(f"{q.sum()}: {100 * s.deep[q].mean():.0f}, " + ", ".join(f"{100 * v[q].mean():.0f}" for v in d.law.values()) + f"; {np.median(s.high[q]):.0f}" for b in range(4) for q in [on & (sample == b)] if q.sum() > 5))
    print("\nsoil map of Scotland, every building square, % of ground:", ", ".join(KINDS), "| eroded peat")
    for b in range(4):
        q = band == b
        print(f"  {WARMTH[b]} to {WARMTH[b + 1]} degC, {q.sum()} squares: " + ", ".join(f"{100 * d.share[q, k].mean():.0f} {ends([100 * d.share[i[q[i]], k].mean() for i in d.draws])}" for k in range(len(KINDS) + 1)))
    print("\nwhere the cores' law has deep peat and the map none: points of ground by kind, sample, Scotland")
    bog = d.law["the cores' law"]
    for b in range(4):
        q = s.known & s.scots & (d.row >= 0) & (sample == b)
        k = bog[:, None] * d.share[d.row][:, :-1]
        print(f"  {WARMTH[b]} to {WARMTH[b + 1]} degC, {q.sum()}: " + ", ".join(f"{n} {100 * k[q, j].mean():.0f} {ends([100 * k[i[q[i]], j].mean() for i in s.draws])}" for j, n in enumerate(KINDS)))
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz"):
        high = pan_nation.fetch(pan_nation.BRITAIN, "open", str(Path(out) / "gb-a1ade48-coast/natural")).fields["elevation"][d.at[:, 0], d.at[:, 1]]
    wind = lj.raw_climate(d.at)["sfcWind"].mean(1)
    print("\nby height, every building square of Scotland: squares, warmth, wind at 10 m | deep, wet thin, thin on rock, mountain, rock, free draining | eroded part of the peat")
    for a, b in ((0, 200), (200, 400), (400, 500), (500, 600), (600, 700), (700, 800), (800, 900), (900, 1400)):
        q = (high >= a) & (high < b)
        print(f"  {a} to {b} m: {q.sum()}, {d.warm[q].mean():.1f}, {np.nanmean(wind[q]):.1f} | " + ", ".join(f"{100 * d.share[q, k].mean():.0f}" for k in range(6)) + f" | {100 * d.share[q, -1].sum() / d.share[q, 0].sum():.0f}")
    for a, b in ((0, 6), (6, 7), (7, 8), (8, 99)):
        q = (high >= 500) & (high < 800) & (wind >= a) & (wind < b)
        if q.sum() > 30:
            print(f"  500 to 800 m, wind {a} to {b} m/s: {q.sum()}, height {high[q].mean():.0f} | " + ", ".join(f"{100 * d.share[q, k].mean():.0f}" for k in range(6)))


def classes(t):
    return np.stack([((t >= a) & (t < b)).mean(1) for a, b in zip(SLOPES[:-1], SLOPES[1:], strict=True)], 1)


def unmix(f, y):
    from scipy.optimize import lsq_linear

    return lsq_linear(f, y, (0, 1)).x


def slope(out, kept, countries, folder, tenths):
    d = Cold(out, kept, countries, folder, tenths)
    s, band, sample = d.s, np.digitize(d.warm, WARMTH[1:-1]), np.digitize(d.year, WARMTH[1:-1])
    every, f = classes(d.t_all), classes(d.t)
    print("slope classes, degrees", SLOPES, "\nScotland, every building square: % of ground in each; % of it under deep peat; % under thin peaty tops; % mountain soil, unmixed")
    p = {}
    for b in range(4):
        q = band == b
        p[b] = unmix(every[q], d.share[q, 0])
        told = []
        for k in (0, 1, 3):
            x, many = unmix(every[q], d.share[q, k]), np.array([unmix(every[i[q[i]]], d.share[i[q[i]], k]) for i in d.draws[:100]])
            told.append(", ".join(f"{100 * a:.0f} {ends(100 * m)}" for a, m in zip(x, many.T, strict=True)))
        print(f"  {WARMTH[b]} to {WARMTH[b + 1]} degC, {q.sum()}: {(100 * every[q].mean(0)).round().astype(int).tolist()} | " + " | ".join(told))
    with np.load(Path(kept) / "july.npz") as z:
        on = z["nation"] < 2
        at, deep = z["at"][on], z["deep"][on]
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        where = {tuple(v): j for j, v in enumerate(z["at"])}
        j = np.array([where[tuple(v)] for v in at])
        warm, rain = z["k_tas"][j].mean(1), z["k_pr"][j].sum(1)
    t = np.load(tenths)["slope"][at[:, 0], at[:, 1]].astype(float)
    for name, q in {"under 7.5 degC": warm < 7.5, "7.5 to 8.5 degC, over 1,100 mm": (warm >= 7.5) & (warm < 8.5) & (rain > 1100)}.items():
        x, blocks = classes(t[q]), peat_sample.block(at[q], 50)
        of, rng = [np.flatnonzero(blocks == v) for v in np.unique(blocks)], np.random.default_rng(1)
        many = np.array([unmix(x[i], deep[q][i]) for _ in range(100) for i in [np.concatenate([of[v] for v in rng.integers(len(of), size=len(of))])]])
        print(f"  England and Wales, never ploughed, {name}, {q.sum()}: {(100 * x.mean(0)).round().astype(int).tolist()} | " + ", ".join(f"{100 * a:.0f} {ends(100 * m)}" for a, m in zip(unmix(x, deep[q]), many.T, strict=True)))

    cold, bog = s.known & s.scots & (d.row >= 0), d.law["the cores' law"]
    share, wide = d.share[d.row], peat_sample.block(s.at, 100)
    wide_all = peat_sample.block(d.at, 100)
    for b in range(3):
        on = cold & (sample == b)
        keep = np.ones(len(s.at))
        for w in np.unique(wide[on]):  # learnt on other 100 km blocks
            x = unmix(every[(band == b) & (wide_all != w)], d.share[(band == b) & (wide_all != w), 0])
            x = np.minimum.accumulate(x / max(x[:2].max(), 1e-9)).clip(0, 1)
            keep[on & (wide == w)] = f[on & (wide == w)] @ x
        rivals = {"uncut": 1.0, "slope inside the square": keep, "mountain soil": 1 - share[:, 3], "rock and thin soil": 1 - share[:, 4] - share[:, 2], "free draining": 1 - share[:, 5], "mountain, rock and free draining": 1 - share[:, [2, 3, 4, 5]].sum(1), "ground over 15 degrees": 1 - f[:, 4:].sum(1), "ground over 25 degrees": 1 - f[:, 5]}
        rivals |= {"slope, and mountain soil": keep * (1 - share[:, 3]), "wold's own law": None}
        print(f"\nsample, Scotland, {WARMTH[b]} to {WARMTH[b + 1]} degC, {on.sum()} squares, {100 * s.deep[on].mean():.0f} % mapped. The cores' law cut: % grown; points carried; mapped and grown in one, %; likeness across squares, less the law uncut")

        def worth(y, i):
            i = i[on[i]]
            return 200 * np.minimum(y[i], s.deep[i]).sum() / (y[i].sum() + s.deep[i].sum()), np.corrcoef(y[i], s.deep[i])[0, 1]

        everyone = np.arange(len(s.at))
        for name, k in rivals.items():
            y = d.law["wold's own"] if k is None else bog * k
            a, base = worth(y, everyone), worth(bog, everyone)
            m = np.array([(*(100 * (bog[i[on[i]]] - y[i[on[i]]]).mean(keepdims=True)), *np.subtract(worth(y, i), worth(bog, i))) for i in s.draws])
            lo_, hi = np.nanquantile(m, (0.05, 0.95), axis=0)
            print(f"  {name}: {100 * y[on].mean():.0f}; {100 * (bog - y)[on].mean():.0f} ({lo_[0]:.0f} to {hi[0]:.0f}); {a[0]:.0f}, {a[0] - base[0]:+.0f} ({lo_[1]:+.0f} to {hi[1]:+.0f}); {a[1]:+.2f}, {a[1] - base[1]:+.2f} ({lo_[2]:+.2f} to {hi[2]:+.2f})")


def tops(out, kept, countries, folder, book):
    import pandas as pd

    d = Cold(out, kept, countries, folder)
    s, sample = d.s, np.digitize(d.year, WARMTH[1:-1])
    print("wold's peat by the cores' law in Scotland, m, 5, 25, 50, 75 % of ground, on fifths of squares at least half of each kind; part of its deep bog under 0.7 m and under 1 m")
    for b in range(3):
        for k in (0, 1, 3):
            q = s.known & s.scots & (d.row >= 0) & (sample == b) & (d.share[d.row][:, k] >= 0.5)
            v = d.depth["the cores' law"][q].ravel()
            if q.sum() > 5:
                print(f"  {WARMTH[b]} to {WARMTH[b + 1]} degC, {KINDS[k]}, {q.sum()} squares: {np.quantile(v, (0.05, 0.25, 0.5, 0.75)).round(2).tolist()}; {100 * (v[v >= 0.5] < 0.7).mean():.0f} %, {100 * (v[v >= 0.5] < 1).mean():.0f} %")
    t = pd.read_excel(book, sheet_name=0)
    t = t[t["LAND_USE"] == "SEMI"]
    t = t[t["HORZ_SYMB_SSKIB"].astype(str).str.match(r"^(O|H)")]
    thick = (t["HORZ_BOTTOM"] - t["HORZ_TOP"]).groupby(t["SERIES_CODE"].astype(int)).sum()
    g = shapes()
    rows = []
    for i in range(1, 9):
        k = g[f"MSSG13_{i}"].map(OF)
        on = k.isin([1, 2, 3])
        rows.append(pd.DataFrame({"kind": k[on], "code": g[f"SERCDE{i}"][on].astype(float), "area": g.geometry.area[on] * g[f"PCENT{i}"][on].astype(float)}))
    rows = pd.concat(rows)
    rows["thick"] = rows["code"].map(thick)
    print("organic top of the survey's own profiles, not ploughed, cm, 5, 50, 95 % of Scotland's ground of each kind")
    for k, v in rows.dropna().groupby("kind"):
        v = v.sort_values("thick")
        e = v["area"].cumsum() / v["area"].sum()
        print(f"  {KINDS[int(k)]}: {[float(v['thick'].iloc[np.searchsorted(e, x)]) for x in (0.05, 0.5, 0.95)]}; profiles for {100 * v['area'].sum() / rows[rows['kind'] == k]['area'].sum():.0f} % of it")


def england_and_wales(out, kept, tenths, warmest=7.5):
    """Slope classes and deep peat of never-ploughed cold building squares outside Scotland."""
    with np.load(Path(kept) / "july.npz") as z:
        on = z["nation"] < 2
        at, deep = z["at"][on], z["deep"][on]
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        where = {tuple(v): j for j, v in enumerate(z["at"])}
        q = z["k_tas"][[where[tuple(v)] for v in at]].mean(1) < warmest
    return classes(np.load(tenths)["slope"][at[q, 0], at[q, 1]].astype(float)), deep[q]


def controls(out, kept, countries, folder, tenths):
    d = Cold(out, kept, countries, folder, tenths)
    s, band, sample, f, every = d.s, np.digitize(d.warm, WARMTH[1:-1]), np.digitize(d.year, WARMTH[1:-1]), classes(d.t), classes(d.t_all)
    bog, rows = d.law["the cores' law"], np.arange(len(s.at))
    south = unmix(*england_and_wales(out, kept, tenths))
    south = np.minimum.accumulate(south / south[:2].max()).clip(0, 1)
    print("kept by slope, learnt in England and Wales:", south.round(2).tolist())
    for b in range(3):
        on = s.known & s.scots & (d.row >= 0) & (sample == b)
        print(f"\n{WARMTH[b]} to {WARMTH[b + 1]} degC, {on.sum()} squares; the cores' law by slope class, unmixed, %: {(100 * unmix(f[on], bog[on])).round().astype(int).tolist()}")
        for name, y in {"uncut": bog, "cut evenly to the map's level": bog * s.deep[on].mean() / bog[on].mean(), "cut by slope as in England and Wales": bog * (f @ south), "wold's own": d.law["wold's own"]}.items():
            v = lambda i, y=y: (100 * y[i].mean(), 200 * np.minimum(y[i], s.deep[i]).sum() / (y[i] + s.deep[i]).sum(), 100 * np.abs(y[i] - s.deep[i]).mean(), np.corrcoef(y[i], s.deep[i])[0, 1])  # fmt: skip
            m, a = np.array([v(i[on[i]]) for i in s.draws]), v(rows[on])
            lo_, hi = np.nanquantile(m, (0.05, 0.95), axis=0)
            print(f"  {name}: grown {a[0]:.0f}; in one {a[1]:.0f} ({lo_[1]:.0f} to {hi[1]:.0f}); mean miss {a[2]:.0f} ({lo_[2]:.0f} to {hi[2]:.0f}) points; likeness {a[3]:.2f} ({lo_[3]:.2f} to {hi[3]:.2f})")
    wind, high = lj.raw_climate(d.at)["sfcWind"].mean(1), pan_nation.fetch(pan_nation.BRITAIN, "open", str(Path(out) / "gb-a1ade48-coast/natural")).fields["elevation"][d.at[:, 0], d.at[:, 1]]
    wide = peat_sample.block(d.at, 100)
    for b in range(3):
        q = (band == b) & np.isfinite(wind) & np.isfinite(high)
        print(f"\nScotland, {WARMTH[b]} to {WARMTH[b + 1]} degC, {q.sum()} building squares: mean miss of deep peat on 100 km blocks not fitted, points; then the same for mountain soil")
        for k in (0, 3) if b == 0 else (0,):
            y, sets = d.share[q, k], {"level alone": [], "slope": [every[q, 1:]]}
            for name, v in {"warmth": d.warm, "wind": wind, "rain": np.log(d.rain)}.items():
                sets[name + " alone"] = [v[q, None]]
                sets["slope and " + name] = [every[q, 1:], v[q, None]]
            miss = {}
            for name, x in sets.items():
                x = np.column_stack([np.ones(q.sum()), *x])
                x[:, 1:] = (x[:, 1:] - x[:, 1:].mean(0)) / x[:, 1:].std(0)
                e, sign = np.zeros(len(y)), []
                for w in np.unique(wide[q]):
                    out_ = wide[q] == w
                    c = newton(x[~out_], y[~out_])
                    sign.append(c[-1])
                    e[out_] = y[out_] - 1 / (1 + np.exp(-x[out_] @ c))
                miss[name] = np.sqrt(np.mean(e**2)), np.median(sign)
            print(f"  {KINDS[k]}: " + "; ".join(f"{n} {100 * a:.1f}" + (f" (last term {c:+.2f} a spread)" if n not in ("level alone", "slope") else "") for n, (a, c) in miss.items()))


def newton(x, y):
    c = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-(x @ c).clip(-30, 30)))
        c += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-3 * np.eye(len(c)), x.T @ (y - p) - 1e-3 * c)
    return c


if __name__ == "__main__":
    {"soils": soils, "account": account, "slope": slope, "controls": controls, "tops": tops}[sys.argv[1]](*sys.argv[2:])
