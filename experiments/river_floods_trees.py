"""Woods on the same floodplains with one number of flood days and with each river's own (river_floods_ground.yaml). Only flood_days differs.

uv run --no-sync --with WEALD_FOLDER python experiments/river_floods_trees.py LINES STORE [YEARS]

Squares are drawn by lot within bands of told days. weald's stands in size classes from bare ground, seeds 1 to 3, no storm nor scour."""

import sys

import numpy as np

from wold import MapGround
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.rivernet import square_floods
from wold.sources.ground import bare_chalk
from wold.store import fetch

BOX = (0, 0, 660_000, 1_230_000)
BANDS = ((0, 3.5), (3.5, 10), (10, 30), (30, 100))
EACH = 12


def draw(store, lines):
    f = fetch(BOX, "open", store).fields
    share = np.nan_to_num(f["site_fraction[class]"])
    at = np.argwhere((share[..., 2] > 0.05) & np.isfinite(f["pr"]).all(-1))
    chalk = np.where(np.isfinite(f["bedrock_class"]), bare_chalk({k: np.nan_to_num(f[k]).astype(int) for k in ("bedrock_class", "superficial_class")}), np.nan)
    with np.load(lines) as z:
        d = square_floods({k: z[k] for k in ("cell", "down", "area_km2", "flow")}, *at.T, chalk, f["site_fraction[class]"][..., 2])
    rng = np.random.default_rng(11)
    return np.stack([at[rng.choice(np.flatnonzero((d >= a) & (d < b)), EACH, replace=False)] for a, b in BANDS])


def main(lines, store, years=100):
    from weald.bench.common import runner
    from weald.run.boxes import BOG
    from weald.run.runner import per_ha
    from weald.taxa.library import load

    g = MapGround(store, BOX, rivers=lines, squares=draw(store, lines), square_m=1000.0, river_floods=True, evaporation="warmth", block=years)
    r = runner("bins", g, lib=load("british15+riparian"), seed_rain=1.0, disturbance="none", chunk=years, **BOG["thin"])
    own = dict(r.forcing(range(years)))
    own["scour"] = np.zeros_like(own["scour"])
    names, kinds = list(r.model.lib.names) if hasattr(r.model, "lib") else load("british15+riparian").names, [c.name for c in g.classes]
    one = np.array(own["flood_days"])
    for k, v in (("riverbank", 2.0), ("floodplain", GAUGED_FLOOD_DAYS)):
        one[:, :, :, kinds.index(k)] = v


    def wood(seed, days):
        """Trunk area at the end by kind, m2/ha."""
        _, raw, area = r.run(range(years), seed=seed, fields=own | {"flood_days": days})
        return per_ha(np.asarray(raw)[-1], np.asarray(area)[-1])[..., 1]

    got = {arm: np.stack([wood(s, days) for s in (1, 2, 3)]) for arm, days in (("one", one), ("own", own["flood_days"]))}
    depth = np.asarray(own["water_depth"])[-1]
    for k in ("floodplain", "riverbank"):
        j = kinds.index(k)
        print(f"\n## {k}, year {years}: m2/ha, mean of seeds; points of trunk share moved, seed by seed, and seed beside seed")
        for i, (a, b) in enumerate(BANDS):
            dry = (depth[i, :, j, 3:9] > 0.3).all(-1)  # no month of April to September within 0.3 m
            for name, on in (("all", np.ones(EACH, bool)), ("dry-soiled", dry)):
                if not on.any():
                    continue
                w = {arm: v[:, i, on, j].mean(1) for arm, v in got.items()}  # (seeds, kinds)
                sh = {arm: 100 * v / np.maximum(v.sum(-1, keepdims=True), 1e-9) for arm, v in w.items()}
                moved = np.abs(sh["own"] - sh["one"]).sum(-1) / 2
                luck = np.mean([np.abs(sh["one"][p] - sh["one"][q]).sum() / 2 for p, q in ((0, 1), (0, 2), (1, 2))])
                change = (sh["own"] - sh["one"]).mean(0)
                most = np.argsort(-np.abs(change))[:6]
                print(f"{a}-{b} days, {name} ({on.sum()}): told {np.mean(own['flood_days'][0, i, on, j]):.1f}; {w['one'].sum(-1).mean():.1f} -> {w['own'].sum(-1).mean():.1f}; moved {np.round(moved, 1).tolist()} (luck {luck:.1f}); "
                      + ", ".join(f"{names[t]} {sh['one'].mean(0)[t]:.0f}->{sh['own'].mean(0)[t]:.0f}" for t in most if abs(change[t]) >= 0.5))


if __name__ == "__main__":
    main(*sys.argv[1:3], *map(int, sys.argv[3:]))
