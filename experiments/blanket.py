"""British building squares under the blanket bog rule judged in Norway."""
import sys
from dataclasses import replace

import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import thin_floor
import tight_leak
from finer_peat import right

from wold.engine.held import PERCH_DEPTH_M
from wold.history import nation, peat
from wold.history.guard import before
from wold.settings import Profile
from wold.sources.ground import SUPERFICIAL

# The profile describes the growth on held ground. Weight its fifths only afterwards.
INTEGRATION_BLANKET = Profile(evaporation="sun", peat_rules="cool", perched=.2, label="building: blanket bogs, tight and pits")
ARM = "0:0.2:0:14.5"


def replay(path, store, *files):
    """Regrow the first full batch with native conductivity, preserving the rain draws."""
    profile = INTEGRATION_BLANKET
    rules = dict(peat.RULES[profile.peat_rules])
    del rules["sea"]  # fens only
    air = nation.ARMS.index(profile.evaporation)
    q = np.load(peat_sample.PICKED)
    f = tight_leak.ground(store)
    way, tan, _, there = f["parts"]
    r, c = q["at"].T
    high = f["elevation"][r, c] >= peat_sample.HILL_M
    clay = np.isin(before(store)["superficial_class"][r, c], [SUPERFICIAL.index(k) for k in thin_floor.CLAYEY])
    i, j = np.nonzero(there)
    b = np.array_split(np.random.default_rng(0).permutation(len(i)), len(i) // 250)[0]
    i, j = i[b], j[b]
    with np.load(path) as z:
        p, at = nation.take(z, q["square"][i])
    p = replace(p, to_channel=way[i, j], slope=tan[i, j, None], tight=np.zeros_like(p.area, bool),
                perch=np.full_like(p.area, PERCH_DEPTH_M), perch_leak=np.full_like(p.area, profile.perched))

    def sun(age):
        return {k: v[air:air + 1] if k == "pet" else v for k, v in at(age).items()}

    for file in files:
        with np.load(file) as z:
            for seed, depths in zip(z["seeds"], z["bog"], strict=True):
                bog, loss = peat.bogs(p, sun, seed=int(seed), washes=peat.WASHED, **rules,
                                      side_k=np.where(high[i], thin_floor.HILL_SIDE, peat.HILL_K)[:, None], clogs=peat.CLOG_YR,
                                      clayey=clay[i], **nation.month(20))
                old = depths[z["arms"].tolist().index(ARM), i, j]
                assert loss < 1e-7
                np.testing.assert_array_equal(old, bog[-1, 0].astype("f4"))
                print(seed, len(i), loss, flush=True)


def weights(g, pits_first):
    """On hills without mapped drift, let the pits overrule the rock if requested."""
    tight = g.tight[1]
    if pits_first:
        tight = tight & ~(g.high & g.bare)
    share = np.where(tight, 1., np.where(g.high, g.held, 0.))
    assert np.isfinite(share[g.there]).all()
    return np.where(g.there, share, 0.) * g.free[:, None] / g.there.shape[1]


def score(path, store, ways, countries, named, till, *files):
    g = pit_layer.Ground(path, store, ways, countries, till=till)
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        mapped = m["percent"][r, c] >= 50
    eng, wal = (v & ~peat_deep.shut(g.at) for v in peat_deep.england(g.at, countries))
    scot = g.regions["Scotland"]
    with np.load(peat_deep.OUT) as d:
        where = {tuple(v): n for n, v in enumerate(d["at"])}
        row = np.array([where.get(tuple(v), -1) for v in g.at])
        deep = np.where(eng, (row >= 0) & (d["share"][row, peat_deep.CUTS.index(peat_deep.DEEP)] >= .5), mapped)
    regions = {"all": g.regions["all"], "Scotland": scot, "Scottish hills": scot & g.high[:, 0],
               "Scottish lowlands": scot & ~g.high[:, 0], "England": eng, "Wales": wal, "south": eng | wal}
    with np.load(named) as z:
        np.testing.assert_array_equal(z["at"], g.at)
        np.testing.assert_array_equal(z["seeds"], [0, 1, 2])
        standard = z["bog"][:, z["arms"].tolist().index("standard by sun"), :, 0]
    weight, pits = weights(g, False), weights(g, True)
    seen = []
    print("seed region n mapped mapped% standard% blanket% change hit lead change_in_lead lead_over_slope",
          "tight pits tight_off_map pits_off_map missed pits_first% change change_in_lead")
    for file in files:
        with np.load(file) as z:
            seen.extend(z["seeds"])
            np.testing.assert_array_equal(z["at"], g.at)
            for seed, depths in zip(z["seeds"], z["bog"], strict=True):
                layer = depths[z["arms"].tolist().index(ARM)]
                assert np.isfinite(layer[g.there]).all()
                for name, on in regions.items():
                    target, cut = (deep, peat_deep.DEEP) if name in ("England", "Wales", "south") else (mapped, peat.BOG_M)
                    t = target[on]
                    parts = weight[on] * (layer[on] >= cut)
                    b = parts.sum(1)
                    a = (standard[seed, on] >= cut) * g.free[on]
                    hit, wet = right(b, t, g.wet[on])
                    old, rival = right(a, t, g.wet[on])
                    tight = (parts * g.tight[1][on]).sum(1)
                    trial = (pits[on] * (layer[on] >= cut)).sum(1)
                    trial_hit, trial_wet = right(trial, t, g.wet[on])
                    values = [100*t.mean(), 100*a.mean(), 100*b.mean(), 100*(b-a).mean(),
                          hit, hit-wet, hit-wet-(old-rival), hit-right(b, t, g.drained[on])[1],
                          tight.sum(), b.sum()-tight.sum(), tight[~t].sum(), (b-tight)[~t].sum(), (1-b)[t].sum(),
                          100*trial.mean(), 100*(trial-b).mean(), (trial_hit-trial_wet)-(hit-wet)]
                    print(seed, name, len(t), t.sum(), *(f"{x:.2f}" for x in values))
                    if name == "Scottish hills":
                        intervals(g.at[on], b, t, g.wet[on])
    assert sorted(seen) == [0, 1, 2]


def intervals(at, bog, target, wet):
    """Resample occupied 50 km hill blocks together, reselecting the rival each time."""
    blocks = peat_sample.block(at, 50)
    rows = [np.flatnonzero(blocks == k) for k in np.unique(blocks)]
    rng = np.random.default_rng(18)
    draws = []
    for _ in range(1000):
        i = np.concatenate([rows[k] for k in rng.integers(len(rows), size=len(rows))])
        hit, rival = right(bog[i], target[i], wet[i])
        draws.append((100 * (bog[i] - target[i]).mean(), hit - rival))
    print("hill blocks, cover error and lead, 5th and 95th percentiles", len(rows), np.percentile(draws, [5, 95], axis=0).round(2))


if __name__ == "__main__":
    {"replay": replay, "score": score}[sys.argv[1]](*sys.argv[2:])
