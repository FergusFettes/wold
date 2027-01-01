"""Why does wold's bog lean so hard on rain? (rain_lean.yaml). Nothing is grown; saved Britains are read. Building squares only; sums alone are printed.

By SCRIPT=rain_lean.py, as bases_mark.py, then WHAT LANDIS:
look     the curve of deep peat against water to spare, mapped, dug and grown; at like slope, height and July; by kind of peat; smeared
mark     how far deep peat leans to wet ground in each nation, by one yardstick. No Britain is scored
size     how large each cause must be, from saved Britains of one leak each, and from peat already grown
nations  Wales beside Scotland and England at like ground
Soil data (c) Cranfield University (LandIS), Open Licence; Scotland's soil map (c) James Hutton Institute, OGL v3."""

import sys
from pathlib import Path

import hill_peat
import numpy as np
import peat_part

ROOT = Path(__file__).parents[1]
BANDS = ((400, 700), (700, 1000), (1000, 1500), (1500, 2000), (2000, 9000))
DRAWS, LEAST, MANY = ("d0031", "d0083"), 400, 2000
LEAKS = (0.1, 0.2, 0.4, 0.7, 1.2, 2.4, 4.8, 9.6)
HILL = (2242, 262)  # Winter Hill and Crowdy, series of LandIS


def scottish(at):
    """Shares of each square that are blanket peat, and peat of basins or half shut in."""
    import geopandas as gpd
    from rasterio.features import rasterize

    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.sources import Raw

    p, of = Raw.default(download=False).find("hutton/soils250k_v1_4.zip"), Grid("EPSG:27700", 200, *BRITAIN)
    g = gpd.read_file(f"/vsizip/{p.resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp", columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_")])
    out = []
    for test in (lambda v: v == "Blanket peats", lambda v: v.isin(["Basin peats", "Semi-confined peats"]), lambda v: v == "Basin peats"):
        v = sum(g[f"PCENT{i}"].astype(float).fillna(0) * test(g[f"MSG13_{i}"].fillna("")) for i in range(1, 9)) / 100
        fine = rasterize(zip(g.geometry, v, strict=True), of.shape, fill=np.nan, transform=of.transform, dtype="float32")
        out.append(np.nan_to_num(np.nanmean(fine.reshape(1230, 5, 660, 5), (1, 3)))[at[:, 0], at[:, 1]])
    return out


def southern(landis, x, y):
    """Shares of each square that are the two hill peats, Winter Hill and Crowdy, and all other peat soils."""
    import shapely
    from wet_clay import mapped, table

    sub, part = {r["SERIES"]: float(r["SUBGROUP"] or 0) for r in table(landis, "SOILSERIES")}, {}
    for r in table(landis, "NATMAPassociations"):
        k, a = sub.get(r["SERIES"], 0), part.setdefault(r["MUSID"], np.zeros(3))
        a += r["SERIES_PC"] * np.array([r["SERIES"] in HILL, 10 <= k < 11 and r["SERIES"] not in HILL, 1])
    units = mapped(landis, shapely.box(x - 500, y - 500, x + 500, y + 500))
    return np.array([sum(v * part[u][:2] / max(part[u][2], 1) for u, v in q.items() if u in part) / max(sum(q.values()), 1e-9) if q else np.zeros(2) for q in units]).T


class Ground:
    def __init__(self, paths, landis):
        sys.path.insert(0, paths[0])
        import whole_sample as ws

        ranged, prepared, rivals, out, store, countries, tenths, _, _, self.last = paths
        _, s, self.g, self.n, self.block, _, self.slope = ws.setting(prepared, rivals, out, store, countries, tenths)
        g, n, r, c = self.g, self.n, *s.g.at.T
        self.s, self.spare = s, (g["pr"] - g["sun"])[n].sum(1)
        self.on = s.known & peat_part.building(r, c) & (self.spare >= LEAST) & np.isfinite(self.slope)
        self.nation = np.select([s.england, s.wales], ["England", "Wales"], "Scotland")
        kept = hill_peat.KEPT / "lean-2.npz"
        if not kept.exists():
            x, y, q = c * 1000.0 + 500, (1229 - r) * 1000.0 + 500, np.flatnonzero(self.on & ~s.scots)
            hill, other = np.zeros(len(r)), np.zeros(len(r))
            hill[q], other[q] = southern(landis, x[q], y[q])
            blanket, shut, basin = scottish(s.g.at)
            np.savez_compressed(kept, hill=np.where(s.scots, blanket, hill), other=np.where(s.scots, shut, other), basin=basin * s.scots)
        with np.load(kept) as z:
            self.hill, self.other, self.basin = z["hill"], z["other"], z["basin"]
        self.soil = np.where(s.scots, s.deep, self.hill + self.other)
        self.july, self.high = g["tas"][n].max(1), np.nan_to_num(s.high)
        self.cut = np.where(s.scots, 0.5, 0.4)[:, None]
        self.rng = np.random.default_rng(1501)

    def depth(self, name, seed):
        with np.load(ROOT / f"out/leak-rivals/clay/full-{name}.loam-{seed}.npz") as z:
            return z["deep"][self.n]

    def grown(self, name):
        return np.mean([(self.depth(name, k) >= self.cut).mean(1) * self.s.free for k in range(3)], 0)

    def again(self, q, of, many=MANY):
        u, w = np.unique(self.block[q], return_inverse=True)
        got = [of(np.repeat(q, np.bincount(self.rng.integers(0, len(u), len(u)), minlength=len(u))[w])) for _ in range(many)]
        return np.nanquantile(got, (0.05, 0.95))

    def told(self, q, v, times=100):
        a, b = self.again(q, lambda i: v[i].mean(), 500)
        return f"{times * v[q].mean():.0f} ({times * a:.0f} to {times * b:.0f})"


def look(a, landis, store, countries):
    grown = {k: a.grown(k) for k in DRAWS}
    p = np.load(hill_peat.KEPT / "build.npz")
    for nation in ("Scotland", "England", "Wales"):
        print(nation)
        for lo, hi in BANDS:
            q = np.flatnonzero(a.on & (a.nation == nation) & (a.spare >= lo) & (a.spare < hi))
            if len(q) < 10:
                continue
            warm, kinds = a.july[q] > 14.5, a.hill[q].sum() + a.other[q].sum()
            text = f"  {lo} to {hi} mm, {len(q)} squares: own map {a.told(q, a.s.deep)}; soil map {a.told(q, a.soil)}; " + ", ".join(f"{k} {a.told(q, v)}" for k, v in grown.items())
            text += f"; of hill kind {100 * a.hill[q].sum() / max(kinds, 1e-9):.0f} % of the soil map's"
            text += f"; over 14.5 degC {100 * warm.mean():.0f} % of ground, {100 * a.soil[q][warm].sum() / max(a.soil[q].sum(), 1e-9):.0f} % of its peat; slope {a.slope[q].mean():.1f}, height {a.high[q].mean():.0f}"
            i = np.flatnonzero((p["nation"] == nation) & (p["spare"] >= lo) & (p["spare"] < hi))
            if len(i):
                text += f"; pits {(p['peat'][i] >= 40).sum()} of {len(i)}"
            print(text)
        like(a, nation, grown)
    print("smeared: wold's own curve when each square takes the mean of its neighbours")
    for nation in ("Scotland", "England", "Wales"):
        q = np.flatnonzero(a.on & (a.nation == nation))
        for km in (0, 5, 10, 20):
            box = np.unique((a.s.g.at[q, 0] // max(km, 1)) * 2000 + a.s.g.at[q, 1] // max(km, 1), return_inverse=True)[1] if km else np.arange(len(q))
            v = (np.bincount(box, grown["d0031"][q]) / np.bincount(box))[box]
            print(f"  {nation}, {km} km: " + ", ".join(f"{100 * v[(a.spare[q] >= lo) & (a.spare[q] < hi)].mean():.0f}" for lo, hi in BANDS if ((a.spare[q] >= lo) & (a.spare[q] < hi)).sum() >= 10))


def cells(a, *more):
    """Ground alike in slope, height and July."""
    v = [np.digitize(a.slope, (4, 8, 12)), np.digitize(a.high, (150, 300, 450, 600)), np.digitize(a.july, (12.5, 13.5, 14.5)), *more]
    return np.unique(np.column_stack(v), axis=0, return_inverse=True)[1].ravel()


def like(a, nation, grown):
    """Wet less dry in cells alike, each cell weighted by the lesser of its two numbers of squares."""
    of = cells(a)
    for (lo, mid), (up, hi) in (((400, 1000), (1000, 1500)), ((400, 1000), (1500, 9000)), ((1000, 1500), (1500, 9000))):
        q = np.flatnonzero(a.on & (a.nation == nation) & (((a.spare >= lo) & (a.spare < mid)) | ((a.spare >= up) & (a.spare < hi))))

        def means(i, v):
            wet = a.spare[i] >= up
            n1, n0 = (np.bincount(of[i], w, minlength=of.max() + 1) for w in (wet, ~wet))
            s1, s0 = (np.bincount(of[i], w * v[i], minlength=of.max() + 1) for w in (wet, ~wet))
            w = np.minimum(n1, n0)
            k = w > 0
            return ((w[k] * s0[k] / n0[k]).sum() / w.sum(), (w[k] * s1[k] / n1[k]).sum() / w.sum(), w.sum()) if k.any() else (np.nan, np.nan, 0)

        text = []
        for name, v in {"soil map": a.soil, "hill kind alone": a.hill, **grown}.items():
            d, w, n = means(q, v)
            lean = a.again(q, lambda i, v=v: np.subtract(*means(i, v)[1::-1]), 500)
            text.append(f"{name} {100 * d:.0f} then {100 * w:.0f}, up {100 * (w - d):.0f} ({100 * lean[0]:.0f} to {100 * lean[1]:.0f})")
        print(f"    at like slope, height and July, {lo} to {mid} beside {up} to {hi} mm ({means(q, a.soil)[2]:.0f} squares alike): " + "; ".join(text))


def lean(a, q, v):
    """How much more water to spare the ground under deep peat has than all the ground, %, by means of logs."""
    w = np.log(a.spare[q])
    return 100 * np.expm1((w * v).sum() / v.sum() - w.mean())


def bare_lean(a, q, v):
    """The same with what slope, height and July foretell of the water taken out."""
    x = np.column_stack([a.slope[q], a.high[q] / 100, a.july[q]])
    x = np.column_stack([np.ones(len(q)), x, x**2])
    w = np.log(a.spare[q])
    w = w - x @ np.linalg.lstsq(x, w, rcond=None)[0]
    return 100 * np.expm1((w * v).sum() / v.sum())


def mark(a):
    p = np.load(hill_peat.KEPT / "build.npz")
    i = np.flatnonzero(np.isin(p["nation"], ("England", "Wales")) & (p["spare"] >= LEAST))
    b, rng = hill_peat.blocks(p), a.rng
    u, at = np.unique(b[i], return_inverse=True)

    def times(j):  # deep pits over the soil map, drier and wetter; half a pit to each side so that none is nought
        wet = p["spare"][j] >= 1000
        return [((p["peat"][j] >= 40)[k].sum() + 0.5) / (p["soil"][j][k].sum() + 0.5) for k in (~wet, wet)]

    t = times(i)
    many = np.array([times(np.repeat(i, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[at])) for _ in range(MANY)])
    print(f"pits over the soil map, England and Wales: 400 to 1,000 mm {t[0]:.2f} ({np.quantile(many[:, 0], 0.05):.2f} to {np.quantile(many[:, 0], 0.95):.2f}), over 1,000 mm {t[1]:.2f} ({np.quantile(many[:, 1], 0.05):.2f} to {np.quantile(many[:, 1], 0.95):.2f})")
    for nation in ("England", "Wales", "Scotland"):
        q, south = np.flatnonzero(a.on & (a.nation == nation)), nation != "Scotland"
        of = np.unique(a.block[q], return_inverse=True)[1]
        for name, how in (("THE MARK, lean", lean), ("told, at like slope, height and July", bare_lean)):
            plain, got = how(a, q, a.soil[q]), {"map": [], "pits": []}
            for k in range(MANY):
                j = np.repeat(q, np.bincount(rng.integers(0, of.max() + 1, of.max() + 1), minlength=of.max() + 1)[of])
                got["map"].append(how(a, j, a.soil[j]))
                f = np.where(a.spare[j] >= 1000, *many[k][::-1]) if south else 1.0
                got["pits"].append(how(a, j, a.soil[j] * f))
            c, d = np.quantile(got["map"], (0.05, 0.95)), np.quantile(got["pits"], (0.05, 0.95))
            mid = how(a, q, a.soil[q] * (np.where(a.spare[q] >= 1000, t[1], t[0]) if south else 1.0))
            print(f"  {nation}, {name}: soil map {plain:.0f} ({c[0]:.0f} to {c[1]:.0f}); by pits {mid:.0f} ({d[0]:.0f} to {d[1]:.0f}); own map {how(a, q, a.s.deep[q]):.0f}; {len(q)} squares, {of.max() + 1} blocks")


def size(a, folder):
    """Curves of Britains grown with one leak each (reading-R2-*): the leak each band asks for, and the spread of leaks within ground that would give the whole curve."""
    got = {}
    for k in LEAKS:
        with np.load(Path(folder) / f"reading-R2-{k}.npz") as z:
            got[k] = (z["deep"][a.n] >= a.cut).mean(1) * a.s.free
    logs, fine = np.log(LEAKS), np.linspace(np.log(0.02), np.log(30), 200)
    for nation in ("Scotland", "England", "Wales"):
        rows = [np.flatnonzero(a.on & (a.nation == nation) & (a.spare >= lo) & (a.spare < hi)) for lo, hi in BANDS]
        rows, use = [q for q in rows if len(q) >= 10], [b for b, q in zip(BANDS, rows, strict=True) if len(q) >= 10]
        curve, want = np.array([[100 * got[k][q].mean() for k in LEAKS] for q in rows]), np.array([100 * a.soil[q].mean() for q in rows])
        print(nation)
        for (lo, hi), c, w, q in zip(use, curve, want, rows, strict=True):
            k = np.interp(-w, -c, logs, left=np.nan, right=np.nan)
            print(f"  {lo} to {hi} mm: soil map {w:.0f}; grown at leaks {', '.join(f'{x:g}: {v:.0f}' for x, v in zip(LEAKS, c, strict=True))}; leak asked for {np.exp(k):.2f} mm a day, {100 * np.exp(k) * 365.25 / a.spare[q].mean():.0f} % of the water to spare")
        full = np.array([np.interp(fine, logs, c) for c in curve])
        best = []
        for sd in np.arange(0, 3.01, 0.25):
            for mid in np.log(np.geomspace(0.05, 10, 60)):
                w = np.exp(-(((fine - mid) / max(sd, 1e-3)) ** 2) / 2) if sd else (abs(fine - mid) == abs(fine - mid).min()) * 1.0
                v = full @ w / w.sum()
                best.append((sd, np.sqrt(((v - want) ** 2).mean()), np.exp(mid), v))
        for sd in (0, 0.5, 1, 1.5, 2, 3):
            b = min((v for v in best if v[0] == sd), key=lambda v: v[1])
            print(f"    leaks varied within ground by {np.exp(sd):.1f} times: off by {b[1]:.1f} points at best, middle leak {b[2]:.2f}; curve {', '.join(f'{v:.0f}' for v in b[3])}")
    print("peat to take off, or lacking, in the two grown Britains")
    for name in DRAWS:
        d = a.depth(name, 0)
        for nation in ("Scotland", "England", "Wales"):
            for lo, hi in BANDS:
                q = np.flatnonzero(a.on & (a.nation == nation) & (a.spare >= lo) & (a.spare < hi))
                if len(q) < 10:
                    continue
                v, w, cut = d[q], np.repeat(a.s.free[q], 5) / 5 / len(q), a.cut[q][0, 0]
                o = np.argsort(-v.ravel())
                deep, have, want = v.ravel()[o], np.cumsum(w[o]), a.soil[q].mean()
                far = np.interp(want, have, deep) - cut
                print(f"  {name}, {nation}, {lo} to {hi} mm: deep {100 * ((v >= cut).mean(1) * a.s.free[q]).mean():.0f}, any bog {100 * ((v >= 0.1).mean(1) * a.s.free[q]).mean():.0f}, map {100 * want:.0f}; " + (f"take {far:.2f} m off all, {far * 128 * 1000 / 8000:.1f} t a km2 a year over 8,000 years" if far > 0 else f"{-far:.2f} m lacking"))


def nations(a):
    grown = {k: a.grown(k) for k in DRAWS}
    dry = np.digitize(a.s.summer, (-100, 0, 100, 200))
    for text, of in {"slope, July and water to spare": np.unique(np.column_stack([np.digitize(a.slope, (4, 8, 12)), np.digitize(a.july, (12.5, 13.5, 14.5)), np.digitize(a.spare, (700, 1000, 1500, 2000))]), axis=0, return_inverse=True)[1].ravel(),
                     "the same and height": cells(a, np.digitize(a.spare, (700, 1000, 1500, 2000))), "the same as the first, and May to September's water": np.unique(np.column_stack([np.digitize(a.slope, (4, 8, 12)), np.digitize(a.july, (12.5, 13.5, 14.5)), np.digitize(a.spare, (700, 1000, 1500, 2000)), dry]), axis=0, return_inverse=True)[1].ravel()}.items():  # fmt: skip
        for one, two in (("Wales", "Scotland"), ("Wales", "England"), ("England", "Scotland")):
            q = np.flatnonzero(a.on & np.isin(a.nation, (one, two)))

            def means(i, v):
                w1 = a.nation[i] == one
                n1, n0 = (np.bincount(of[i], w, minlength=of.max() + 1) for w in (w1, ~w1))
                s1, s0 = (np.bincount(of[i], w * v[i], minlength=of.max() + 1) for w in (w1, ~w1))
                k = (n1 >= 3) & (n0 >= 3)
                w = np.minimum(n1, n0)[k]
                return np.array([(w * s1[k] / n1[k]).sum(), (w * s0[k] / n0[k]).sum(), w.sum()]) / max(w.sum(), 1) if k.any() else np.full(3, np.nan)

            out = []
            for name, v in {"soil map": a.soil, "hill kind alone": a.hill, **grown}.items():
                m = means(q, v)
                c = a.again(q, lambda i, v=v: np.divide(*means(i, v)[:2]), 500)
                out.append(f"{name} {100 * m[0]:.0f} and {100 * m[1]:.0f}, {m[0] / m[1]:.2f} times ({c[0]:.2f} to {c[1]:.2f})")
            print(f"{one} and {two} at like {text}: " + "; ".join(out))


def main(*args):
    paths, what, landis = args[:10], args[10], args[11]
    a = Ground(paths, landis)
    {"look": lambda: look(a, landis, paths[4], paths[5]), "mark": lambda: mark(a), "size": lambda: size(a, Path(paths[0]).parent / "out"), "nations": lambda: nations(a)}[what]()


if __name__ == "__main__":
    main(*sys.argv[1:])
