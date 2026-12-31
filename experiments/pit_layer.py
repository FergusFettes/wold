"""Hill soil held up as often as pits find it held, and rock that carries less than pumped holes say, on bogs already grown (pit_layer.yaml).

uv run python experiments/pit_layer.py check IN.npz STORE WAYS.npz COUNTRIES.geojson                      what ground each arm holds up; no bog and no peat map read
uv run python experiments/pit_layer.py score IN.npz STORE WAYS.npz COUNTRIES.geojson OUT.npz ...          OUT of pan_nation.py `grow`, by the sun, one a seed
uv run python experiments/pit_layer.py nations IN.npz STORE WAYS.npz COUNTRIES.geojson OUT.npz ...        looked at after: England and Wales apart, for their maps count different peat

pan_nation.py grew every fifth of every square on five soils: shut at 0.50 m, free, and a layer at 0.35 m leaking 0.2, 1 and 5 mm a day. What lies where is laid on afterwards, so nothing is grown here."""

import sys

import numpy as np
import pan_nation
import peat_sample
import tight_leak
from finer_peat import right

from wold.engine.held import perch_shares
from wold.history import peat
from wold.history.guard import LAID, before
from wold.sources.ground import DRIFT_UNITS, flows

ROCK = (1, 3, 10)  # rock carries its pumped holes' middle over this; a trial of how much hangs on it, from no source
HELD = (0.380, -4.084)  # hill_share.yaml: log-odds of held ground on the flat, and with the tangent of the slope. Pits over 200 m without drift, peat left out
SHUT, FREE, TIGHTEST, MIDDLE = range(4)  # pan_nation.SOILS


class Ground:
    def __init__(self, path, store, ways, countries, *, till="stored"):
        q, w, f = np.load(peat_sample.PICKED), np.load(ways), tight_leak.ground(store, till=till)
        self.at, s = q["at"], q["square"]
        r, c = self.at.T
        assert (w["at"] == self.at).all()
        _, _, slope, self.there = f["parts"]
        with np.load(path) as z:
            self.wet, self.tan = (z["k_pr"][s] - z["k_pet"][s]).sum(1).astype(float), z["p_slope"][s, 0]
            sun = (z["k_pr"][s] - z["k_sun"][s]).sum(1).astype(float)
        self.drained = sun - 365_250 * 2.1 * self.tan / (2 * 140)  # peat_quarter.py's year high
        rock, drift = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit"))
        own, below, down = (v[:, None] for v in flows(rock, np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)))
        fall = slope / (2 * w[tight_leak.ROAD][:, None])
        self.tight = {k: 1000 * (own * fall + np.minimum(below / k * fall, down)) < sun[:, None] / 365.25 for k in ROCK}
        scots, high = pan_nation.scotland(countries, self.at), f["elevation"][r, c] >= peat_sample.HILL_M
        self.high, self.bare = high[:, None], (np.nan_to_num(before(store)["superficial_class"][r, c]) == 0)[:, None]
        self.held = 1 / (1 + np.exp(-(HELD[0] + HELD[1] * slope)))
        self.share = perch_shares(self.tan)[..., None]
        self.free = np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
        self.regions = {"all": scots | ~scots, "England and Wales": ~scots, "its hills": ~scots & high, "its low ground": ~scots & ~high, "Scotland": scots}


def welsh(countries, at, south):
    """Which of the squares `south` of Scotland's border lie in Wales, whose peat map counts deep peat alone."""
    import geopandas as gpd

    r, c = at.T
    land = gpd.read_file(countries).set_index("CTRY23NM").to_crs(27700).geometry
    points = gpd.GeoSeries(gpd.points_from_xy(c * 1000 + 500, (1229 - r) * 1000 + 500), crs=27700)
    return south & (points.distance(land["Wales"]) < points.distance(land["England"])).to_numpy()


def check(*where):
    g = Ground(*where)
    for name, here in g.regions.items():
        of = g.there[here].sum()
        part = lambda v, here=here, of=of: round(100 * float((v * g.there)[here].sum() / of))  # noqa: E731
        print(f"{name}, {here.sum()} squares, % of fifths: tight with rock as pumped, a third, a tenth {[part(g.tight[k]) for k in ROCK]}; over 200 m with no drift and not tight {part(g.high & g.bare & ~g.tight[1])}, held there by the pits' curve {part((g.high & g.bare & ~g.tight[1]) * g.held)}")


def arms(g, on):
    """Share of each square that is bog, by arm. `on`, (soils, squares, fifths): bog today."""
    layer = (1 - g.share.sum(0)) * on[FREE] + (g.share * on[2:]).sum(0)
    pits = lambda soil, where: np.where(where, g.held * on[soil] + (1 - g.held) * on[FREE], on[FREE])  # noqa: E731
    rests = {"free": on[FREE], "layer": layer, "pits 0.2, bare hills": pits(TIGHTEST, g.high & g.bare), "pits 1, bare hills": pits(MIDDLE, g.high & g.bare), "pits 0.2, all hills": pits(TIGHTEST, g.high)}
    out = {f"tight {how}, rest {k}": np.where(g.tight[1], on[i], v) for how, i in (("shut", SHUT), ("leaks 0.2", TIGHTEST)) for k, v in rests.items()}
    out |= {f"tight {how} with rock over {k}, rest free": np.where(g.tight[k], on[i], on[FREE]) for how, i in (("shut", SHUT), ("leaks 0.2", TIGHTEST)) for k in ROCK[1:]}
    out |= {"all ground shut": on[SHUT], "all ground leaks 0.2": on[TIGHTEST]}
    return {k: (v * g.there).mean(1) * g.free for k, v in out.items()}


def score(path, store, ways, countries, *files):
    g, m = Ground(path, store, ways, countries), np.load(pan_nation.PEAT)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all()
    mapped = (m["percent"][r, c] >= 50).astype(float)
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(tight_leak.DRAWS)]
    lead = lambda b, i, by: float(np.subtract(*right(b[i], mapped[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    print("mapped, %:", {k: round(100 * float(mapped[on].mean()), 1) for k, on in g.regions.items()})
    for file in files:
        with np.load(file) as z:
            assert (z["at"] == g.at).all()
            on = (z["bog"][:, -1] >= peat.BOG_M).astype(float)
        got = arms(g, on)
        base = got["tight shut, rest free"]
        for name, b in got.items():
            text = []
            for region, here in g.regions.items():
                i = np.flatnonzero(here)
                text.append(f"{region} {100 * b[i].mean():.1f} %, right {right(b[i], mapped[i], g.wet[i])[0]:.1f}, lead {lead(b, i, g.wet):+.1f}, over rain drained by slope {lead(b, i, g.drained):+.1f}")
                if region in ("all", "England and Wales", "its hills"):
                    two = np.array([(lead(b, j, g.wet), lead(base, j, g.wet)) for d in draws for j in [d[here[d]]]])
                    text[-1] += f" (lead {np.nanpercentile(two[:, 0], [5, 95]).round(1).tolist()}, less today's {np.nanpercentile(two[:, 0] - two[:, 1], [5, 95]).round(1).tolist()})"
            print(f"{file.split('/')[-1]}, {name}: " + "; ".join(text), flush=True)


def nations(path, store, ways, countries, *files):
    """England's map counts peaty soil of any depth, Wales's deep peat alone (peat_map.yaml), so the two together are no one judge."""
    g, m = Ground(path, store, ways, countries), np.load(pan_nation.PEAT)
    r, c = g.at.T
    assert (m["part"][r, c] == 1).all()
    mapped = (m["percent"][r, c] >= 50).astype(float)
    south, high = g.regions["England and Wales"], g.high[:, 0]
    wales = welsh(countries, g.at, south)
    england = south & ~wales
    regions = {"England": england, "England's hills": england & high, "England's low ground": england & ~high, "Wales": wales, "Wales's hills": wales & high, "Scotland": g.regions["Scotland"], "all but Wales": ~wales}
    print("squares and % mapped:", {k: (int(on.sum()), round(100 * float(mapped[on].mean()), 1)) for k, on in regions.items()})
    with np.load(path) as z, np.load(files[0]) as y:
        rain, on = z["k_pr"][np.load(peat_sample.PICKED)["square"]].sum(1), (y["bog"][:, -1] >= peat.BOG_M).astype(float)
    b = arms(g, on)["all ground leaks 0.2"]
    for region in ("Scotland", "England's hills", "England's low ground", "Wales"):
        told = [(low, on) for low, high_mm in ((500, 700), (700, 900), (900, 1100), (1100, 1300), (1300, 1600), (1600, 9999)) for on in [regions[region] & (rain >= low) & (rain < high_mm)] if on.sum() >= 20]
        print(f"all ground leaks 0.2, {region}, rain from, mm: squares, % grown, % mapped:", "; ".join(f"{low}: {on.sum()}, {100 * b[on].mean():.0f}, {100 * mapped[on].mean():.0f}" for low, on in told))
    blocks, rng = peat_sample.block(g.at, 50), np.random.default_rng(1)
    of = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(tight_leak.DRAWS)]
    lead = lambda b, i, by: float(np.subtract(*right(b[i], mapped[i], by[i])[:2])) if b[i].sum() > 1 else np.nan  # noqa: E731
    keep = ("tight shut, rest free", "tight shut, rest layer", "tight leaks 0.2, rest free", "tight leaks 0.2, rest pits 0.2, all hills", "tight leaks 0.2 with rock over 10, rest free", "all ground shut", "all ground leaks 0.2")
    for file in files:
        with np.load(file) as z:
            assert (z["at"] == g.at).all()
            peat_m = z["bog"][:, -1]
        for deep in (peat.BOG_M, 0.5):
            got = arms(g, (peat_m >= deep).astype(float))
            for name in keep:
                b, text = got[name], []
                for region, here in regions.items():
                    i = np.flatnonzero(here)
                    text.append(f"{region} {100 * b[i].mean():.1f} %, right {right(b[i], mapped[i], g.wet[i])[0]:.1f}, lead {lead(b, i, g.wet):+.1f}, over rain drained by slope {lead(b, i, g.drained):+.1f}")
                    if region in ("England", "all but Wales") and deep == peat.BOG_M:
                        two = np.array([(lead(b, j, g.wet), lead(b, j, g.drained), lead(got[keep[0]], j, g.wet)) for d in draws for j in [d[here[d]]]])
                        text[-1] += f" (lead {np.nanpercentile(two[:, 0], [5, 95]).round(1).tolist()}, over drained {np.nanpercentile(two[:, 1], [5, 95]).round(1).tolist()}, less today's {np.nanpercentile(two[:, 0] - two[:, 2], [5, 95]).round(1).tolist()})"
                print(f"{file.split('/')[-1]}, peat of {deep} m, {name}: " + "; ".join(text), flush=True)


if __name__ == "__main__":
    {"check": check, "score": score, "nations": nations}[sys.argv[1]](*sys.argv[2:])
