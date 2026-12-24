"""Bogs through 11,700 years, from bare mineral soil, on open ground and under closed wood until a square is a bog (bog_history.yaml).

uv run python experiments/bog_history.py STORE LINES BASES.csv [trees | soil] [today | 1900s]     two minutes. trees: open ground
against closed wood. soil: soil that ages before moss can grow. The last word holds one climate throughout.
Scores the build part only: of the peat maps, the probes and the dated bases."""

import csv
import sys
from dataclasses import replace

import numpy as np
from acidity import CARBONATE
from bog_growth import BRITAIN, DENSITY, FRESH, LITTER_K, OXIC, ROTS, WATER_YEARS, made, warmth
from bog_start import BOG_M, LITTER_M, SOIL_M, places
from past_climate import Past
from past_ground import before
from peat_depth_build import ground
from peat_probes import OUT, middle, weights
from scipy.stats import spearmanr
from wet_ground import ROOT

from wold.engine import Engine
from wold.engine.chemistry import Chemistry
from wold.engine.params import CANOPY, CHEM, COVER_TEXTURE
from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch

START, EVERY = 11_700, 10
# What each run is: crowns until a square is bog, and what the rock gives a soil that ages (None: moss from the first year)
TREES = {"open ground": (0.0, None), "closed wood": (1.0, None)}
SOIL = {"moss from the first year": (0.0, None), "soil that ages, wold's rock": (0.0, "wold"), "soil that ages, Scottish rates": (0.0, "scottish")}
SOUR_PH, SEDGE_K, SCOTTISH = 5.0, 0.57, 0.018  # Gorham 1966; Frolking et al. 2010, a year; Bain and Langan 1995, eq/m2 a year


def soils(store, at, p, tas):
    """The chemistry of each square's mineral soil, full of bases, with lime by drift and rock."""
    f = before(store)
    rock, drift = ([names[int(v)] for v in np.nan_to_num(f[k][at[:, 0], at[:, 1]])] for names, k in ((BEDROCK, "bedrock_class"), (SUPERFICIAL, "superficial_class")))
    lime = np.array([CARBONATE.get(d, CARBONATE.get(r, 0.0)) for r, d in zip(rock, drift, strict=True)]) / 100
    def one(rates):
        c = Chemistry(p, rock, drift, tas, np.array([0.08]), np.repeat(lime[:, None], 2, 1))
        if rates == "scottish":
            limy = np.array(["lime" in r or "chalk" in r for r in rock])
            c.weather = np.where(limy[:, None, None], c.weather, c.weather / c.weather.sum(-1, keepdims=True) * SCOTTISH)
        return c
    return one


def grow(p, climate, runs, soil=None, top_m=0.3, rot=ROTS["clymo"], seed=0, spread=0.3, every=EVERY, water_years=WATER_YEARS, **engine):
    """Peat, m, at every hundred years from the start: (times, covers, places). `climate(age)` gives the averages of a time, for all runs or by run. The ground moves every `every` years, by `water_years` years of water."""
    n, wood, aged = len(runs), np.array([v[0] for v in runs.values()])[:, None], {i: soil(v[1]) for i, v in enumerate(runs.values()) if v[1]}
    e = Engine(p, ["detailed"] * n, ["simple"] * n, ["off"] * n, cover="grass", top_m=CHEM["top_m"][0] if aged else top_m, **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])  # grass where no crowns stand, as cover given from outside takes bare ground
    peat, rng, out = np.zeros((n, len(p.names))), np.random.default_rng(seed), []
    shape = (n, len(p.names), 1)
    for age in range(START, 0, -every):
        k = climate(age)
        tas = k["tas"].mean(-1)
        e.supply["cover"] = np.broadcast_to(np.where(peat >= BOG_M, 0.0, wood)[..., None], shape)
        z, left, sedge = [], [], np.zeros(peat.shape, bool)
        for _ in range(water_years):
            wet = np.exp(rng.normal(0, spread, 12) - spread**2 / 2)
            year = {v: np.broadcast_to(k[v] * (wet if v == "pr" else 1), (n, *k[v].shape[-2:])) for v in k}
            y = e.year(year, keep=bool(aged))
            z.append(y["water_depth"][:, :, 0].mean(-1))
            if aged:
                left.append(np.stack([y["months"][q].sum(-1) for q in ("passed", "recharge")], -1) / 1000)
        z = np.stack(z)
        rots = np.where(z > np.maximum(peat, LITTER_M), OXIC, rot).mean(0) * warmth(tas)
        for i, c in aged.items():
            raw = peat[i] < LITTER_M  # deeper peat has cut the roots off from the soil
            for _ in range(every):
                c.year(k["pr"].sum(-1)[None] / 1000, np.mean(left, 0)[i][None])
            sedge[i] = raw & ~(c.ph[0, :, 0, 0] < SOUR_PH)
        litter = made(tas) * DENSITY
        gain = (litter * np.exp(-np.where(sedge, SEDGE_K, LITTER_K) * FRESH * z / np.maximum(litter, 1e-9))).mean(0) / DENSITY
        peat = np.maximum(peat * np.exp(-rots * every) + gain * -np.expm1(-rots * every) / rots, 0)
        bog = peat >= BOG_M
        e.reshape(soil_depth=np.where(bog, np.maximum(peat, LITTER_M), SOIL_M)[..., None], bog=bog[..., None],
                  texture=np.where(bog[..., None], COVER_TEXTURE["peat"], p.texture))
        if (age - every) % 100 == 0:
            out.append(peat)
    return np.stack(out), float(np.abs(e.residual()).max())


def begun(peat):
    """The age, years before 1950, at which each square became the bog it still is; nan where it is none now. Times come first."""
    off = peat < BOG_M
    last = np.where(off.any(0), len(peat) - 1 - off[::-1].argmax(0), -1)  # the last hundred years without a bog
    return np.where(off[-1], np.nan, START - 100.0 * (last + 1))


def found(a, mapped):
    return f"finds {(a & mapped).sum() / mapped.sum():.0%}, right {(a & mapped).sum() / max(a.sum(), 1):.0%}"


def main(store: str, lines: str, bases: str, what: str = "trees", fixed: str = "") -> None:
    f = fetch(BRITAIN, "open", store).fields
    m = np.load(ROOT / "checks/data/peat_map.npz")
    ok = np.argwhere((m["part"] == 1) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (f["site_fraction[class]"][..., 1:].sum(-1) > 0.5))
    britain = ok[np.random.default_rng(1).permutation(len(ok))[:400]]
    d = np.load(OUT)
    on = (d["part"] == 1) & np.isfinite(d["depth"])
    x, y, z, w = d["x"][on], d["y"][on], d["depth"][on], weights(d, on)
    km = np.unique(np.c_[x // 1000, y // 1000], axis=0).astype(int)
    part = {(r["lon"], r["lat"]): r for r in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv"))}
    dated = [(part[k], r) for r in csv.DictReader(open(bases)) if (k := (r["lon"], r["lat"])) in part and part[k]["part"] == "build"]
    spot = np.array([[1229 - int(float(q["y"])) // 1000, int(float(q["x"])) // 1000] for q, _ in dated])
    age = np.array([float(r["age_cal_bp"]) for _, r in dated])
    good = np.isfinite(f["pr"][spot[:, 0], spot[:, 1]].sum(-1)) & np.isfinite(age)
    spot, age, name = spot[good], age[good], [r["site"] for (_, r), g in zip(dated, good, strict=True) if g]
    where = np.array([q["place"] for q, _ in dated])[good]

    at = np.r_[britain, np.c_[1229 - km[:, 1], km[:, 0]], spot]
    cut = np.cumsum([len(britain), len(km)])
    p, k = places(store, at[:, 0], at[:, 1], lines)
    runs = {"trees": TREES, "soil": SOIL}[what]
    past = Past(k, at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0)
    peat, lost = grow(p, {"": past.at, "today": lambda _: k, "1900s": lambda _: past.at(0)}[fixed], runs, soils(store, at, replace(p, bog=None, tight=None), k["tas"].mean(-1)))
    np.savez_compressed(ROOT / f"out/bog-history-{what}{'-' * bool(fixed) + fixed}.npz", peat=peat.astype("f4"), at=at, cut=cut)
    print("climate of", f"{fixed} throughout" if fixed else "each age", f"| water lost {lost:.0e} mm")
    g = ground(store, km[:, 0] * 1000 + 500, km[:, 1] * 1000 + 500)
    mapped, spare = m["percent"][britain[:, 0], britain[:, 1]] >= 50, k["pr"].sum(-1) - k["pet"].sum(-1)
    for c, cover in enumerate(runs):
        a, b, s = np.split(peat[:, c], cut, axis=1)
        first, bog = begun(a), a[-1] >= BOG_M
        wettest = spare[: cut[0]] >= np.sort(spare[: cut[0]])[-max(bog.sum(), 1)]
        print(f"\n{cover}\n  Britain, {len(britain)} squares: bogs {bog.mean():.0%}, {found(bog, mapped)} | as many of the rainiest: {found(wettest, mapped)}")
        print("    begun, years ago, tenths:", np.nanpercentile(first, [90, 75, 50, 25, 10]).round(-2), "| share in the first 500 years", f"{np.nanmean(np.where(np.isnan(first), np.nan, first >= START - 500)):.0%}")
        low = g["elevation"] < 10
        for title, sel in (("low ground", low), ("hills, peat mapped", ~low & g["mapped"]), ("hills, none mapped", ~low & ~g["mapped"])):
            own = np.isin(x // 1000 * 10_000 + y // 1000, km[sel][:, 0] * 10_000 + km[sel][:, 1]) & (z >= 0.1)
            v = b[-1][sel & (b[-1] >= BOG_M)]
            print(f"  {title}: {len(v)} of {sel.sum()} bogs, quarters {np.percentile(v, [25, 50, 75]).round(2) if len(v) else '-'} m | probed {middle(z[own], w[own]):.2f}, {np.percentile(z[own], [25, 75]).round(2)}")
        first, is_bog = begun(s), s[-1] >= BOG_M
        lead = (first - age)[is_bog]
        per = [np.median(lead[where[is_bog] == q]) for q in np.unique(where[is_bog])]
        print(f"  dated bases: {is_bog.sum()} of {len(age)} squares are bogs; model leads by {np.percentile(lead, [25, 50, 75]).round(-2)} years, by place {np.median(per):.0f} ({len(per)});"
              f" over 1,000 early {np.mean(lead > 1000):.0%}, late {np.mean(lead < -1000):.0%}; miss {np.mean(np.abs(lead)):.0f}, with one age for all {np.mean(np.abs(age - np.median(age))[is_bog]):.0f}")
        ok = is_bog & np.isfinite(first)
        old = [np.nanmax(first[where == q]) - age[where == q].max() for q in np.unique(where[is_bog])]
        print(f"    the first bog of a place against its oldest date: leads by {np.percentile(old, [25, 50, 75]).round(-2)}")
        rank = spearmanr([np.nanmax(first[where == q]) for q in np.unique(where[is_bog])], [age[where == q].max() for q in np.unique(where[is_bog])])
        print(f"    order among {len(old)} places: rank likeness {rank.statistic:.2f}, chance of as much by luck {rank.pvalue:.2f}")
        r = np.corrcoef(first[ok], age[ok])[0, 1] if ok.sum() > 2 and first[ok].std() else np.nan
        since = np.array([s[-1, i] - s[min(max(int((START - age[i]) // 100), 0), len(s) - 1), i] for i in np.flatnonzero(is_bog)]) / age[is_bog] * 1000
        print(f"    follows the dates {r:.2f} | m per thousand years: whole life {np.median(s[-1][is_bog] / first[is_bog] * 1000):.2f}, since the date {np.median(since):.2f}")
        if c == 0:
            print("    dates, years ago, quarters", np.percentile(age, [0, 25, 50, 75, 100]).round(), "| not bogs:", [n for n, q in zip(name, is_bog, strict=True) if not q])


if __name__ == "__main__":
    main(*sys.argv[1:6])
