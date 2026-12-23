"""Bogs that begin only where the ground's own water makes them, from bare mineral soil, today's climate (bog_growth.yaml, cause b).

uv run python experiments/bog_start.py STORE LINES [places]     about two minutes; `places` random build squares of the peat maps, 400"""

import sys

import numpy as np
from bog_growth import BRITAIN, DENSITY, LAST, OXIC, ROTS, WATER_YEARS, passed, warmth
from peat_depth_build import ground
from peat_probes import OUT, middle, weights
from wet_ground import ROOT, to_channel

from wold.engine import Engine, Places
from wold.engine.params import COVER_TEXTURE, ROCK_TEXTURE
from wold.sources.ground import BEDROCK, SUPERFICIAL, transmissivity
from wold.store import fetch

SOIL_M, LITTER_M, BOG_M = 0.5, 0.3, 0.1  # Swinnen et al. 2019: soil at the start, the depth litter gathers in, and the peat that makes a bog
LAID = ("peat", "alluvium")  # laid since the ice: history may not know them


def places(store, r, c, lines):
    f = fetch(BRITAIN, "open", store).fields
    k = {v: f[v][r, c].astype(float) for v in ("tas", "pr", "pet")}
    bed, sup = (np.nan_to_num(f[v][r, c]).astype(int) for v in ("bedrock_class", "superficial_class"))
    sup = np.where(np.isin(sup, [SUPERFICIAL.index(v) for v in LAID]), 0, sup)
    tex = np.array([COVER_TEXTURE.get(SUPERFICIAL[s]) or ROCK_TEXTURE[BEDROCK[b]] for s, b in zip(sup, bed, strict=True)])[:, None]
    far, tan, one = to_channel(lines, np.c_[r, c]), np.tan(np.radians(f["slope"][r, c].astype(float))), np.ones((len(r), 1))
    spare = (k["pr"].sum(-1) - k["pet"].sum(-1)) / 365.25 / 1000
    tight = transmissivity({"bedrock_class": bed, "superficial_class": sup}) * tan / (2 * far) < spare
    return Places([f"{a}_{b}" for a, b in zip(r, c, strict=True)], ["lower_slope"], one, one * SOIL_M, one * 5.0, one * 0, tex,
                  bog=np.zeros(len(r), bool), to_channel=far, slope=tan[:, None], tight=tight[:, None]), k


def grow(p, k, rot=ROTS["clymo"], every=10, last=LAST, seed=0, spread=0.3, keep=100):
    """Peat, m, and depth to water, m, at the kept times: (times, places)."""
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    tas, peat, rng, out, down = k["tas"].mean(-1), np.zeros(len(p.names)), np.random.default_rng(seed), [], []
    q = warmth(tas)
    for t in range(0, last, every):
        z = []
        for _ in range(min(every, WATER_YEARS)):
            wet = np.exp(rng.normal(0, spread, 12) - spread**2 / 2)
            z.append(e.year({v: (k[v] * (wet if v == "pr" else 1))[None] for v in k})["water_depth"][0, :, 0].mean(-1))
        z = np.stack(z)
        rots = np.where(z > np.maximum(peat, LITTER_M), OXIC, rot).mean(0) * q
        gain = passed(z, tas).mean(0) / DENSITY
        peat = np.maximum(peat * np.exp(-rots * every) + gain * -np.expm1(-rots * every) / rots, 0)
        bog = peat >= BOG_M
        e.reshape(soil_depth=np.where(bog, np.maximum(peat, LITTER_M), SOIL_M)[:, None], bog=bog, texture=np.where(bog[:, None], COVER_TEXTURE["peat"], p.texture))
        if (t // every) % max(keep // every, 1) == 0:
            out.append(peat)
            down.append(z.mean(0))
    return np.stack(out), np.stack(down), float(np.abs(e.residual()).max())


def started(peat):
    """Hundreds of years until each place first holds a bog's worth of peat; nan for never."""
    on = peat >= BOG_M
    return np.where(on.any(0), on.argmax(0) * 100.0, np.nan)


def main(store: str, lines: str, many: str = "400") -> None:
    d = np.load(OUT)
    on = (d["part"] == 1) & np.isfinite(d["depth"])
    x, y, z, w = d["x"][on], d["y"][on], d["depth"][on], weights(d, on)
    km = np.unique(np.c_[x // 1000, y // 1000], axis=0).astype(int)
    p, k = places(store, 1229 - km[:, 1], km[:, 0], lines)
    peat, down, lost = grow(p, k)
    g, first = ground(store, km[:, 0] * 1000 + 500, km[:, 1] * 1000 + 500), started(peat)
    bog, low = peat[-1] >= BOG_M, g["elevation"] < 10
    print(f"probed squares: {bog.sum()} of {len(bog)} end as bogs, {p.tight.sum()} on full ground; water lost {lost:.1e} mm")
    for name, sel in (("low ground", low), ("hills, peat mapped", ~low & g["mapped"]), ("hills, none mapped", ~low & ~g["mapped"])):
        own = np.isin(x // 1000 * 10_000 + y // 1000, km[sel][:, 0] * 10_000 + km[sel][:, 1]) & (z >= 0.1)
        v = peat[-1][sel & bog]
        print(f"  {name}: {(sel & bog).sum()} of {sel.sum()} bogs; quarters grown {np.round(np.percentile(v, [25, 50, 75]), 2) if len(v) else '-'}, begun after {np.nanmedian(first[sel]) if len(v) else np.nan:.0f} years"
              f" | {own.sum()} probes, middle {middle(z[own], w[own]):.2f}, quarters {np.round(np.percentile(z[own], [25, 75]), 2)}")
    m = np.load(ROOT / "checks/data/peat_map.npz")
    f = fetch(BRITAIN, "open", store).fields
    ok = np.argwhere((m["part"] == 1) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (f["site_fraction[class]"][..., 1:].sum(-1) > 0.5))
    at = ok[np.random.default_rng(1).permutation(len(ok))[: int(many)]]
    p, k = places(store, at[:, 0], at[:, 1], lines)
    peat, down, _ = grow(p, k)
    mapped, bog, first = m["percent"][at[:, 0], at[:, 1]] >= 50, peat[-1] >= BOG_M, started(peat)
    print(f"\nBritain, {len(at)} build squares: peat mapped on {mapped.mean():.0%}, full ground {p.tight.mean():.0%}, bogs {bog.mean():.0%}")
    for name, a in (("any bog", bog), ("over 0.5 m", peat[-1] > 0.5), ("over 1 m", peat[-1] > 1), ("over 2 m", peat[-1] > 2)):
        print(f"  {name}: finds {(a & mapped).sum() / mapped.sum():.0%}, right {(a & mapped).sum() / max(a.sum(), 1):.0%}, on {a.mean():.0%} of squares")
    spare = k["pr"].sum(-1) - k["pet"].sum(-1)
    wettest = spare >= np.sort(spare)[-bog.sum()] if bog.any() else bog
    print(f"  as many of the wettest squares: finds {(wettest & mapped).sum() / mapped.sum():.0%}, right {(wettest & mapped).sum() / max(wettest.sum(), 1):.0%}")
    print("  begun after, years, by tenths of the bogs:", np.nanpercentile(first, [10, 25, 50, 75, 90]).round())
    print("  depth of bogs, quarters: on mapped peat", np.percentile(peat[-1][bog & mapped], [25, 50, 75]).round(2), "elsewhere", np.percentile(peat[-1][bog & ~mapped], [25, 50, 75]).round(2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
