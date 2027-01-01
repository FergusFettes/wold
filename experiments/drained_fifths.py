"""Building #18. Allocate a fixed bog area among the fifths that grew peat."""
import sys

import blanket
import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
from finer_peat import right

from wold.history import peat


def allocate(capacity, spare, area):
    """Fill the wettest fifths first, splitting the last tied group in proportion."""
    assert 0 <= area <= capacity.sum() + 1e-8
    assert np.isfinite(spare[capacity > 0]).all()
    values, group = np.unique(-spare.ravel(), return_inverse=True)
    sizes = np.bincount(group, weights=capacity.ravel(), minlength=len(values))
    take = np.clip(area - np.r_[0., sizes.cumsum()[:-1]], 0., sizes)
    fraction = np.divide(take, sizes, out=np.zeros_like(take), where=sizes > 0)
    chosen = capacity * fraction[group].reshape(capacity.shape)
    np.testing.assert_allclose(chosen.sum(), area, atol=1e-8)
    return chosen.sum(1)


def by_block(at, cap, trial, spare):
    """Move area within 50 km blocks, without using nation, height or map labels."""
    blocks = peat_sample.block(at, 50)
    ranked = np.zeros(len(at))
    for b in np.unique(blocks):
        on = blocks == b
        ranked[on] = allocate(cap[on], spare[on], trial[on].sum())
    return ranked


def compare(capacity, trial, spare, target, wet, drained):
    ranked = allocate(capacity, spare, trial.sum())
    hit, rain = right(ranked, target, wet)
    old = right(trial, target, wet)[0]
    return np.array([100 * trial.mean(), old, hit, hit-old, hit-rain, hit-right(ranked, target, drained)[1]])


def intervals(at, arrays):
    blocks = peat_sample.block(at, 50)
    rows = [np.flatnonzero(blocks == k) for k in np.unique(blocks)]
    rng = np.random.default_rng(18)
    draws = []
    for draw in rng.integers(len(rows), size=(1000, len(rows))):
        i = np.concatenate([rows[k] for k in draw])
        draws.append(compare(*(a[i] for a in arrays))[3:])
    print("blocks", len(rows), np.percentile(draws, [5, 95], axis=0).round(2))


def score(path, store, ways, countries, *files):
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    _, _, slope, there = pan_nation.parts(store, g.at)
    assert np.isfinite(slope).all()
    with np.load(path) as z, np.load(peat_sample.PICKED) as q:
        s = q["square"]
        np.testing.assert_array_equal(z["at"][s], g.at)
        monthly = z["k_pr"][s] - z["k_sun"][s]
        sun = monthly.sum(1).astype(float)
        dry = sum(np.roll(monthly, i, axis=1) for i in range(3)).min(1)
    # Same annual loss as pit_layer.Ground.drained, using each fifth's tangent.
    loss = 365250 * 2.1 * slope / (2 * 140)
    spare = sun[:, None] - loss
    quarter = dry[:, None] - loss / 4
    base = blanket.weights(g, False)
    # Fixed-distance fit printed in rock_share.yaml, evaluated with undug streams.
    held = 1 / (1 + np.exp(-(.28438 - 3.83566 * slope + .18929 * g.tight[1])))
    trial = np.where(g.high & g.bare & there, held * g.free[:, None] / there.shape[1], base)
    assert np.isfinite(trial).all() and (trial >= 0).all()
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        mapped = m["percent"][r, c] >= 50
    eng, wal = (v & ~peat_deep.shut(g.at) for v in peat_deep.england(g.at, countries))
    with np.load(peat_deep.OUT) as z:
        rows = dict(zip(map(tuple, z["at"]), z["share"][:, peat_deep.CUTS.index(peat_deep.DEEP)], strict=True))
        deep = mapped.copy()
        deep[eng] = [rows.get(tuple(v), 0.) >= .5 for v in g.at[eng]]
    scot = g.regions["Scotland"]
    regions = dict(GB=g.regions["all"], Scotland=scot, hills=scot & g.high[:, 0],
                   England=eng, Wales=wal, south=eng | wal)
    seen = []
    print("seed region n mapped% trial% hit ranked_hit gain over_wet over_drained | positive% over_wet over_drained")
    for file in files:
        with np.load(file) as z:
            np.testing.assert_array_equal(z["at"], g.at)
            for seed, depths in zip(z["seeds"], z["bog"], strict=True):
                seen.append(seed)
                layer = depths[z["arms"].tolist().index(blanket.ARM)]
                assert np.isfinite(layer[there]).all()
                local_rank = {}
                for cut in (peat.BOG_M, peat_deep.DEEP):
                    grown = layer >= cut
                    local_rank[cut] = by_block(g.at, base * grown, trial * grown, spare)
                for name, on in regions.items():
                    target, cut = (deep, peat_deep.DEEP) if name in ("England", "Wales", "south") else (mapped, peat.BOG_M)
                    grown = layer[on] >= cut
                    cap = base[on] * grown
                    old = (trial[on] * grown).sum(1)
                    t, wet, drained = target[on], g.wet[on], g.drained[on]
                    arrays = cap, old, spare[on], t, wet, drained
                    local = (cap * (spare[on] > 0)).sum(1)
                    hit, rain = right(local, t, wet)
                    print(seed, name, on.sum(), np.round([100*t.mean(), *compare(*arrays),
                          100*local.mean(), hit-rain, hit-right(local, t, drained)[1]], 2))
                    summer = (cap * (quarter[on] > 0)).sum(1)
                    if summer.sum():
                        precision, rival = right(summer, t, wet)
                        print("  quarter cover change leads", np.round([100*summer.mean(), 100*(summer-local).mean(),
                              precision-rival, precision-right(summer, t, drained)[1]], 2))
                    else:
                        print("  quarter no bog")
                    block = local_rank[cut][on]
                    hit, rain = right(block, t, wet)
                    old, rival = right(cap.sum(1), t, wet)
                    print("  block cover hit leads, blanket leads", np.round([100*block.mean(), hit, hit-rain,
                          hit-right(block, t, drained)[1], old-rival, old-right(cap.sum(1), t, drained)[1]], 2))
                    if name == "hills":
                        intervals(g.at[on], arrays)
    assert sorted(seen) == [0, 1, 2]


if __name__ == "__main__":
    score(*sys.argv[1:])
