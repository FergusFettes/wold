"""A bog grown from bare ground on wold's own water, today's climate (bog_growth.yaml).

uv run python experiments/bog_growth.py STORE LINES [slowing [slope]]     about a minute"""

import sys

import numpy as np
from peat_depth_build import ground
from peat_probes import OUT, middle, weights
from wet_ground import to_channel

from wold.engine import Engine, Places
from wold.store import fetch

DENSITY, TIGHT_M, WATER_YEARS, LAST = 128.0, 0.3, 3, 11_700  # kg/m3, m, years of water before the ground moves, years
OXIC, ROTS = 0.0215, {"dee": 0.0024, "clymo": 1e-4}  # a year at 10 degC, above and below the water
LITTER_K, FRESH = 0.22, 50.0  # a year; kg/m3
BRITAIN = [0, 0, 660_000, 1_230_000]


def made(tas):
    """Peat plants add, m a year, from the year's mean warmth."""
    return 0.06006 * np.maximum(tas, 0) ** 1.134 / DENSITY


def warmth(tas):
    """Rot over that at 10 degC."""
    return np.where(tas < -4, 0, np.where(tas > 5, 2.2 ** ((tas - 10) / 10), 2.2**-0.5 * 3.7 ** ((tas - 5) / 10)))


def grown(depth, water, tas, rot, years):
    """Peat depth after `years` with the water `water` m down: gain less rot, the slow part solved exactly."""
    q = warmth(tas)
    dry = np.minimum(water, depth)
    gain, k = made(tas) - (OXIC - rot) * q * dry, rot * q
    return np.maximum(depth * np.exp(-k * years) + gain * -np.expm1(-k * years) / k, 0.0)


def passed(water, tas):
    """Litter that reaches the water, kg/m2 a year, where rot slows as it goes on: dm/dt = -k m^2 / m0."""
    p = made(tas) * DENSITY
    return p * np.exp(-LITTER_K * FRESH * water / np.maximum(p, 1e-9))


def slowing(depth, water, tas, rot, years):
    """As `grown`, with litter that rots slower the more it has rotted. `water` has years first: the litter is averaged, not the water,
    for it falls off so fast with depth that the wet years bring most of it."""
    k = rot * warmth(tas)
    gain = passed(water, tas).mean(0) / DENSITY
    return np.maximum(depth * np.exp(-k * years) + gain * -np.expm1(-k * years) / k, 0.0)


def places(store, x, y, lines, sloping=False):
    """Flat tight ground in the climate of the cells at x, y, and nothing said of its peat or soil."""
    f = fetch(BRITAIN, "open", store).fields
    r, c = 1229 - (y // 1000).astype(int), (x // 1000).astype(int)
    k, one = {v: f[v][r, c].astype(float) for v in ("tas", "pr", "pet")}, np.ones((len(r), 1))
    far = to_channel(lines, np.c_[r, c])
    p = Places([f"{a}_{b}" for a, b in zip(r, c, strict=True)], ["lower_slope"], one, one * TIGHT_M, one * 5.0, one * 0, np.full((len(r), 1), "silt_loam"),
               bog=np.ones(len(r), bool), to_channel=far, slope=np.tan(np.radians(f["slope"][r, c].astype(float)))[:, None] if sloping else None)
    return p, k


def grow(p, k, rots, every, last=LAST, seed=0, keep=100, spread=0.12, rule=grown):
    """Peat depth, (kept times, runs, places), and the mean depth of the water. The ground moves every `every` years, after up to WATER_YEARS of water."""
    n, water_years = len(rots), min(every, WATER_YEARS)
    e = Engine(p, ["detailed"] * n, ["simple"] * n, ["off"] * n, cover="grass")
    tas, peat, rng = k["tas"].mean(-1), np.zeros((n, len(p.names))), np.random.default_rng(seed)
    rot, out, down = np.array(rots)[:, None], [], []
    for t in range(0, last, every):
        z = []
        for _ in range(water_years):
            wet = np.exp(rng.normal(0, spread, 12) - spread**2 / 2)  # the same swing for every place and run
            c = {v: np.broadcast_to(k[v] * (wet if v == "pr" else 1), (n, *k[v].shape)) for v in k}
            z.append(e.year(c)["water_depth"][:, :, 0].mean(-1))
        peat = rule(peat, np.stack(z) if rule is slowing else np.mean(z, 0), tas, rot, every)
        e.reshape(soil_depth=np.maximum(peat, TIGHT_M)[..., None])
        if (t // every) % max(keep // every, 1) == 0:
            out.append(peat)
            down.append(np.mean(z, 0))
    return np.stack(out), np.stack(down), e


def main(store: str, lines: str, rule: str = "grown", *causes: str) -> None:
    d = np.load(OUT)
    on = (d["part"] == 1) & np.isfinite(d["depth"])
    x, y, z, w = d["x"][on], d["y"][on], d["depth"][on], weights(d, on)
    km = np.unique(np.c_[x // 1000, y // 1000], axis=0)
    p, k = places(store, km[:, 0] * 1000 + 500, km[:, 1] * 1000 + 500, lines, "slope" in causes)
    spare = k["pr"].sum(-1) - k["pet"].sum(-1)
    m = np.isfinite(spare) & (spare > 0) & np.isfinite(p.to_channel)
    print(f"{m.sum()} of {len(m)} squares of 1 km have more rain than evaporation and a channel")
    p = Places([n for n, a in zip(p.names, m, strict=True) if a], p.habitats, *(getattr(p, v)[m] for v in ("area", "soil_depth", "height", "wetness", "texture")), bog=p.bog[m], to_channel=p.to_channel[m], slope=None if p.slope is None else p.slope[m])
    k = {v: a[m] for v, a in k.items()}
    peat, down, e = grow(p, k, list(ROTS.values()), 10, rule={"grown": grown, "slowing": slowing}[rule])
    print("water lost:", float(np.abs(e.residual()).max()))
    g = ground(store, km[m, 0] * 1000 + 500, km[m, 1] * 1000 + 500)
    low, tan = g["elevation"] < 10, g["slope"]
    kinds = {"low ground": low, "hills, peat mapped": ~low & g["mapped"], "hills, none mapped, under 3 degrees": ~low & ~g["mapped"] & (tan < 3), "hills, none mapped, steeper": ~low & ~g["mapped"] & (tan >= 3)}
    for i, name in enumerate(ROTS):
        print(f"\n{name}: depth, m, at 500, 1000, 2000, 5000 and {LAST} years, by quarter of the places")
        for t in (500, 1000, 2000, 5000, LAST):
            v = peat[min(t // 100, len(peat)) - 1, i]
            print(f"{t:7d}", np.round(np.percentile(v, [0, 25, 50, 75, 100]), 2), "water", np.round(np.percentile(down[min(t // 100, len(peat)) - 1, i], [0, 25, 50, 75, 100]), 2))
        rate = [1000 * float(np.median(peat[b, i] - peat[a, i])) / (100 * (b - a)) for a, b in ((0, 5), (-6, -1))]
        print("mm a year at first and last:", np.round(rate, 2), "| litter reaching the water, g/m2 a year:", np.round(1000 * np.percentile(passed(down[-1, i], k["tas"].mean(-1)), [25, 50, 75])))
        print("still growing, mm a year:", round(float(np.median(peat[-1, i] - peat[-6, i]) / 0.5), 3))
        for kind, sel in kinds.items():
            own = np.isin(x // 1000 * 10_000 + y // 1000, km[m][sel][:, 0] * 10_000 + km[m][sel][:, 1]) & (z >= 0.1)
            if sel.any():
                print(f"  {kind}: {sel.sum()} squares; quarters grown", np.round(np.percentile(peat[-1, i][sel], [25, 50, 75]), 2), "water", np.round(np.median(down[-1, i][sel]), 2),
                      f"| {own.sum()} probes, middle {middle(z[own], w[own]):.2f}, quarters {np.round(np.percentile(z[own], [25, 75]), 2)}" if own.any() else "")


if __name__ == "__main__":
    main(*sys.argv[1:])
