"""Which plains have sand or gravel under their silt, foretold from maps wold reads (gravel_map.yaml).

WOLD_RAW_PATH set; HOLES is the librarian's engineering-holes.csv, LINES a file of wold.rivers
uv run python experiments/gravel_map.py maps HOLES LINES     # what the maps say round each hole, into out/gravel; reads no answer
uv run python experiments/gravel_map.py power HOLES          # what gain could be seen; answers made up
uv run python experiments/gravel_map.py build HOLES          # the build blocks
uv run python experiments/gravel_map.py leads HOLES SURVEY LINES     # after: till and river size, there and in the survey's borings
uv run python experiments/gravel_map.py plains HOLES LINES    # after: how much of Britain's mapped alluvium lies by larger rivers, and the share that gives
uv run python experiments/gravel_map.py test HOLES           # the blocks kept back, once"""

import hashlib
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.special import expit, logit

from wold import rivers
from wold.sources import Raw
from wold.sources.ground import BEDROCK, ROCK_UNITS, SUPERFICIAL, _bgs, rock_unit
from wold.sources.records import haduk_rain

OUT = Path(__file__).parent.parent / "out" / "gravel"
BLOCK, KEPT = 50_000, 1 / 3  # m; share of the holes kept back, by whole blocks
LOW = 5  # m over the sea: a river this low may lie in estuary mud, which the map calls alluvium
NEAR = 1000  # m: about half the width of a large British plain, and the least the 1:625,000 map can place
CLAY = ("soft_clay", "tertiary_clay", "mercia_mudstone")
ICE = ("till", "glaciolacustrine", "lacustrine", "other_diamicton")
OPEN = ("chalk", "limestone", "sandstone", "permo_triassic_sandstone", "unconsolidated_tertiary", "conglomerate_breccia")
RULES = {"rock alone": ["clay", "open"], "terrace alone": ["terrace"], "maps": ["terrace", "clay", "ice", "flow", "slope"], "maps and rain": ["terrace", "clay", "ice", "flow", "slope", "rain"]}
DRAWS = 4000


def holes(path):
    """Holes with half a metre of fine cover and an answer, their block, and whether it is kept back."""
    d = pd.read_csv(path)
    d = d[(d.fine_cover_m >= 0.5) & d.next_below.isin(["gravel", "sand", "hard"])].reset_index(drop=True)
    d["block"] = [f"{int(e // BLOCK)}-{int(n // BLOCK)}" for e, n in zip(d.e, d.n, strict=True)]
    size, kept, n = d.groupby("block").size(), [], 0
    for b in sorted(size.index, key=lambda b: hashlib.sha256(f"gravel-map {b}".encode()).hexdigest()):
        if n + size[b] <= KEPT * len(d) + 1:  # a block too big for what is left is passed over
            kept.append(b)
            n += size[b]
    return d.assign(kept=d.block.isin(kept))


def maps(path, lines):
    d, raw = holes(path), Raw.default(download=False)
    at = shapely.points(d.e, d.n)
    out = {}
    drift = _bgs(str(raw.get("bgs625k", "bgs/superficial625k.geojson")), "EPSG:27700", "superficial")
    for name, kinds in (("terrace", ("river_terrace", "glaciofluvial_sand_gravel")), ("ice", ICE)):
        tree = shapely.STRtree(drift.geometry[drift["cls"].isin([SUPERFICIAL.index(k) for k in kinds])].values)
        i, far = tree.query_nearest(at, return_distance=True, all_matches=False)
        out[name + "_m"] = np.full(len(d), np.inf)
        out[name + "_m"][i[0]] = far
    p = str(raw.get("bgs625k", "bgs/bedrock625k.geojson"))
    rock, text = _bgs(p, "EPSG:27700", "bedrock"), gpd.read_file(p, ignore_geometry=True)
    i, k = shapely.STRtree(rock.geometry.values).query(at, predicate="intersects")
    unit = np.full(len(d), "unknown", object)
    for a, b in zip(i, k, strict=True):
        t = text.iloc[b]
        unit[a] = ROCK_UNITS[rock_unit(t.get("lex_d") or "", t.get("min_period") or "", rock["cls"].iloc[b])]
    out["rock"] = unit
    net = rivers.Network.load(lines)
    x, y, mean = net.x, net.y, net.mean
    big, fall, low = np.zeros(len(d)), np.zeros(len(d)), np.full(len(d), np.nan)
    for j, (e, n) in enumerate(zip(d.e, d.n, strict=True)):
        q = np.flatnonzero((abs(x - e) < NEAR) & (abs(y - n) < NEAR))
        q = q[np.hypot(x[q] - e, y[q] - n) < NEAR]
        if len(q):
            r = q[mean[q].argmax()]
            big[j], fall[j], low[j] = mean[r], net.slope[r], net.z[r]
    out |= {"flow_m3s": big, "slope": fall, "river_z": low}
    rain = [haduk_rain(raw, e, n) for e, n in zip(d.e, d.n, strict=True)]
    out["rain_mm"] = [float(r["pr"][(r["years"] >= 1991) & (r["years"] <= 2020)].sum(1).mean()) for r in rain]
    t = pd.DataFrame({"hole": d.hole, "e": d.e, "n": d.n} | out)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "maps.csv", index=False)
    print(len(d), "holes in", d.block.nunique(), "blocks; kept back", d.kept.sum(), "in", d.block[d.kept].nunique(), ":", " ".join(sorted(d.block[d.kept].unique())))
    print(t.rock.value_counts().to_string())
    print(t.drop(columns=["hole", "e", "n", "rock"]).describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_string())
    print("no river near", (big == 0).sum(), "; rainless", t.rain_mm.isna().sum())
    f = table(d)
    print("share with the mark: ", {k: round(float(f[k].mean()), 2) for k in ("terrace", "clay", "open", "ice", "low")})
    print(f[RULES["maps and rain"]].corr("spearman").round(2).to_string())


def table(d):
    """The predictors: marks as 0 or 1, the rest as logs over their spread."""
    m = pd.read_csv(OUT / "maps.csv")
    assert (m.e.to_numpy() == d.e.to_numpy()).all() and (m.n.to_numpy() == d.n.to_numpy()).all() and set(m.rock) <= {*ROCK_UNITS, *BEDROCK}
    t = pd.DataFrame({k: (m[k + "_m"] <= NEAR) * 1.0 for k in ("terrace", "ice")} | {"low": (m.river_z < LOW) * 1.0} | {"clay": m.rock.isin(CLAY) * 1.0, "open": m.rock.isin(OPEN) * 1.0})
    for k, v in (("flow", m.flow_m3s.clip(0.01)), ("slope", m.slope.clip(1e-4)), ("rain", m.rain_mm)):  # floors: a ditch; 5 cm in 500 m, the least 50 m terrain can tell
        v = np.log(v)
        t[k] = (v - v.mean()) / v.std() / 2  # two spreads wide, to weigh as a mark does
    return t


def fit(x, y):
    """Logistic, each weight held near none with a spread of 1; the middle share is free."""
    x, w = np.c_[np.ones(len(x)), x], np.zeros(x.shape[1] + 1)
    hold = np.diag(np.r_[1e-3, np.ones(x.shape[1] - 1)])
    w[0] = logit(np.clip(y.mean(), 0.02, 0.98))
    for _ in range(12):
        p = expit(x @ w)
        w += np.linalg.solve((x.T * (p * (1 - p))) @ x + hold, x.T @ (y - p) - hold @ w)
    return w


def foretell(w, x):
    return expit(w[0] + x @ w[1:])


def out_of_block(t, y, block):
    """What each rule says of a block, learned on the others."""
    say = {k: np.empty(len(y)) for k in ("always", *RULES)}
    for b in np.unique(block):
        q = block == b
        say["always"][q] = y[~q].mean()
        for k, use in RULES.items():
            x = t[use].to_numpy()
            say[k][q] = foretell(fit(x[~q], y[~q]), x[q])
    return say


def rank(p, y, w=None):
    """Chance that a hole with gravel is ranked over one without; ties count half."""
    a, b, w = p[y == 1], p[y == 0], np.ones(len(y)) if w is None else w
    u = np.outer(w[y == 1], w[y == 0])
    return float((((a[:, None] > b) + 0.5 * (a[:, None] == b)) * u).sum() / max(u.sum(), 1e-9))


def weights(block, seed=0, n=DRAWS):
    """How often each hole comes up when blocks are drawn again."""
    u, of = np.unique(block, return_inverse=True)
    return np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), n)[:, of].astype(float)


def gain(a, b, y, w):
    """Fall in the mean squared miss from a to b, and nine in ten of blocks drawn again."""
    g = (a - y) ** 2 - (b - y) ** 2
    return g.mean(), *np.quantile(w @ g / w.sum(1), [0.05, 0.95])


def show(say, y, block):
    w, few = weights(block), weights(block)[:500]
    for k, p in say.items():
        g = gain(say["always"], p, y, w)
        r = np.quantile([rank(p, y, v) for v in few], [0.05, 0.95])
        print(f"{k:15s} squared miss {((p - y) ** 2).mean():.3f}, less than always by {g[0]:+.3f} ({g[1]:+.3f} to {g[2]:+.3f}); rank {rank(p, y):.2f} ({r[0]:.2f} to {r[1]:.2f}); says {p.min():.2f} to {p.max():.2f}")
    g = gain(say["rock alone"], say["maps"], y, w)
    print(f"maps over rock alone {g[0]:+.3f} ({g[1]:+.3f} to {g[2]:+.3f})")


def power(path):
    d = holes(path)
    q = ~d.kept.to_numpy()
    t, block, rng = table(d)[q].reset_index(drop=True), d.block[q].to_numpy(), np.random.default_rng(1)
    u, of = np.unique(block, return_inverse=True)
    print(q.sum(), "holes in", len(u), "blocks; no answer read")
    for clump in (0.0, 0.7):
        for gap in (0.0, 0.2, 0.3, 0.4, 0.5):
            won, seen = [], []
            for s in range(60):
                # terrace carries the whole gap; the mean share stays near 0.68
                lift = logit(0.68 + gap * (1 - t.terrace.mean())) - logit(0.68 - gap * t.terrace.mean()) if gap else 0.0
                p = expit(logit(0.68 - gap * t.terrace.mean()) + lift * t.terrace.to_numpy() + clump * rng.normal(size=len(u))[of])
                y = (rng.random(len(p)) < p) * 1.0
                say = out_of_block(t, y, block)
                w = weights(block, s, 500)
                g = {k: gain(say["always"], say[k], y, w) for k in ("maps", "terrace alone")}
                won.append([g[k][0] >= 0.01 and g[k][1] > 0 for k in g])
                seen.append([g[k][0] for k in g])
            print(f"blocks differ by {clump} logits, gap of {gap:.1f} in the share: seen by maps {np.mean(won, 0)[0]:.0%}, terrace alone {np.mean(won, 0)[1]:.0%}; mean gain {np.mean(seen, 0)[0]:+.3f}, {np.mean(seen, 0)[1]:+.3f}", flush=True)


def share(y, block):
    lo, hi = np.quantile((w := weights(block)) @ y / np.maximum(w.sum(1), 1), [0.05, 0.95])
    return f"{y.mean():.2f} ({lo:.2f} to {hi:.2f}) of {len(y)} in {len(np.unique(block))} blocks"


def spread(v):
    return "/".join(f"{x:.1f}" for x in np.quantile(v, [0.1, 0.5, 0.9]))


def build(path):
    d = holes(path)
    q = ~d.kept.to_numpy()
    t, d = table(d)[q].reset_index(drop=True), d[q].reset_index(drop=True)
    block = d.block.to_numpy()
    for title, y in (("SAND OR GRAVEL NEXT BELOW", d.next_below.isin(["sand", "gravel"])), ("1 m OR MORE OF IT PROVED", d.next_below.isin(["sand", "gravel"]) & (d.sand_gravel_m >= 1)), ("GRAVEL, NOT SAND", d.next_below == "gravel")):
        y = y.to_numpy(float)
        print(f"\n{title}: {share(y, block)}")
        for k in ("terrace", "clay", "open", "ice", "low"):
            print(f"  {k:8s} yes {share(y[t[k] == 1], block[t[k] == 1])}; no {share(y[t[k] == 0], block[t[k] == 0])}")
        for k in ("flow", "slope", "rain"):
            on = t[k] > t[k].median()
            print(f"  {k:8s} upper half {share(y[on], block[on])}; lower {share(y[~on], block[~on])}")
        show(out_of_block(t, y, block), y, block)
        print("  weights of `maps`:", dict(zip(["middle", *RULES["maps"]], fit(t[RULES["maps"]].to_numpy(), y).round(2).tolist(), strict=True)))
    on = d.next_below.isin(["sand", "gravel"])
    print("\nwhere there is sand or gravel, 10/50/90 %: fine cover, m; sand and gravel proved, m")
    for k in ("terrace", "clay", "open", "ice", "low"):
        for v in (1, 0):
            w = on & (t[k] == v)
            print(f"  {k} {'yes' if v else 'no':3s} {w.sum():3d}: {spread(d.fine_cover_m[w])}; {spread(d.sand_gravel_m[w])}")
    print(f"  all {on.sum()}: {spread(d.fine_cover_m[on])}; {spread(d.sand_gravel_m[on])}")


def apart(name, on, y, block):
    """The share with a mark less the share without, blocks drawn again."""
    w = weights(block)
    a, b = (np.divide(w @ (y * q), w @ q, out=np.full(len(w), np.nan), where=w @ q > 0) for q in (on * 1.0, 1.0 - on))
    lo, hi = np.nanquantile(a - b, [0.05, 0.95])
    print(f"  {name}: {y[on].mean():.2f} of {on.sum()} and {y[~on].mean():.2f} of {(~on).sum()}, apart {y[on].mean() - y[~on].mean():+.2f} ({lo:+.2f} to {hi:+.2f}), {len(np.unique(block))} blocks")


def leads(path, survey, lines):
    d = holes(path)
    q, m = ~d.kept.to_numpy(), pd.read_csv(OUT / "maps.csv")
    y, block = d.next_below.isin(["sand", "gravel"]).to_numpy(float)[q], d.block[q].to_numpy()
    cut = float(m.flow_m3s[q].median())
    print(f"holes; rivers parted at {cut:.1f} m3/s")
    apart("till or lake clay within 1 km", (m.ice_m[q] <= NEAR).to_numpy(), y, block)
    apart("larger river", (m.flow_m3s[q] > cut).to_numpy(), y, block)
    v, raw = pd.read_csv(survey), Raw.default(download=False)
    print("survey, all:", v.result.value_counts(dropna=False).to_dict(), "; no place", v.e.isna().sum())
    v = v[v.e.notna() & (v.cover_m.fillna(0) >= 0.5) | (v.e.notna() & v.gravel_m.isna())].reset_index(drop=True)
    y, block = (v.gravel_m > 0).to_numpy(float), v.report.to_numpy()
    at = shapely.points(v.e, v.n)
    drift = _bgs(str(raw.get("bgs625k", "bgs/superficial625k.geojson")), "EPSG:27700", "superficial")
    tree = shapely.STRtree(drift.geometry[drift["cls"].isin([SUPERFICIAL.index(k) for k in ICE])].values)
    ice = np.zeros(len(v), bool)
    ice[tree.query(at, predicate="dwithin", distance=NEAR)[0]] = True
    net = rivers.Network.load(lines)
    x, n, mean, flow = net.x, net.y, net.mean, np.zeros(len(v))
    for j, (a, b) in enumerate(zip(v.e, v.n, strict=True)):
        k = np.flatnonzero((abs(x - a) < NEAR) & (abs(n - b) < NEAR))
        k = k[np.hypot(x[k] - a, n[k] - b) < NEAR]
        flow[j] = mean[k].max() if len(k) else 0
    print("survey, drawn again by report;", f"{y.mean():.2f} of {len(y)}")
    apart("till or lake clay within 1 km", ice, y, block)
    apart("larger river", flow > cut, y, block)


def plains(path, lines):
    d, raw = holes(path), Raw.default(download=False)
    q, m = ~d.kept.to_numpy(), pd.read_csv(OUT / "maps.csv")
    y, block, cut = d.next_below.isin(["sand", "gravel"]).to_numpy(float)[q], d.block[q].to_numpy(), float(m.flow_m3s[q].median())
    drift = _bgs(str(raw.get("bgs625k", "bgs/superficial625k.geojson")), "EPSG:27700", "superficial")
    g = drift.geometry[drift["cls"] == SUPERFICIAL.index("alluvium")].values
    rng, parts = np.random.default_rng(0), shapely.get_parts(shapely.make_valid(np.asarray(g)))
    pick, at = rng.choice(len(parts), 3000, p=shapely.area(parts) / shapely.area(parts).sum()), []
    for k in pick:  # a point at random in a patch picked by its area
        x0, y0, x1, y1 = shapely.bounds(parts[k])
        shapely.prepare(parts[k])
        while True:
            xy = rng.uniform((x0, y0), (x1, y1), (400, 2))
            on = shapely.contains_xy(parts[k], xy[:, 0], xy[:, 1])
            if on.any():
                at.append(xy[on][0])
                break
    at = np.array(at)
    at = at[at[:, 1] < 1_220_000]
    net = rivers.Network.load(lines)
    row = np.argsort(net.x, kind="stable")
    x, n, mean, flow = net.x[row], net.y[row], net.mean[row], np.zeros(len(at))
    for j, (a, b) in enumerate(at):
        k = slice(*np.searchsorted(x, (a - NEAR, a + NEAR)))
        near = np.hypot(x[k] - a, n[k] - b) < NEAR
        flow[j] = mean[k][near].max() if near.any() else 0
    big, w, on = (flow > cut).mean(), weights(block), (m.flow_m3s[q] > cut).to_numpy() * 1.0
    a, b = (w @ (y * v) / np.maximum(w @ v, 1) for v in (on, 1 - on))
    whole = big * y[on == 1].mean() + (1 - big) * y[on == 0].mean()
    print(f"{len(at)} places on alluvium: {big:.0%} within 1 km of a river over {cut:.1f} m3/s; no river {(flow == 0).mean():.0%}")
    print("share by river, weighed so:", f"{whole:.2f}", np.quantile(big * a + (1 - big) * b, [0.05, 0.95]).round(2))


def test(path):
    d = holes(path)
    t, y, k = table(d), d.next_below.isin(["sand", "gravel"]).to_numpy(float), d.kept.to_numpy()
    say = {"always": np.full(k.sum(), y[~k].mean())} | {r: foretell(fit(t[u].to_numpy()[~k], y[~k]), t[u].to_numpy()[k]) for r, u in RULES.items()}
    print("kept back:", share(y[k], d.block[k].to_numpy()))
    show(say, y[k], d.block[k].to_numpy())


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
