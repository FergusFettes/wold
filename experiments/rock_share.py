"""Building #18. Does tight rock justify a larger held share at a given slope?"""
import sys
from pathlib import Path

import blanket
import numpy as np
import pan_nation
import peat_deep
import pit_layer
from finer_peat import right
from hill_held import HILL_M, kind, steep
from hill_share import BANDS, fit
from pits_gley import table

from wold.history import peat
from wold.history.guard import BRITAIN, Before
from wold.sources.ground import flows
from wold.store import fetch


def sites(folder, source, fields, index, spare, lines, undug):
    rows = []
    for q in table(Path(folder) / f"{source}.build.jsonl"):
        soil, angle = kind(str(q["SUBGROUP"])), steep(q)
        if not q["EASTING"] or angle is None or soil in ("", "peat"):
            continue
        r, c = 1229 - int(q["NORTHING"] // 1000), int(q["EASTING"] // 1000)
        if 0 <= r < index.shape[0] and 0 <= c < index.shape[1]:
            rows.append((soil != "free", angle, r, c))
    held, deg, r, c = map(np.array, zip(*rows, strict=True))
    bare = Before(fields)["superficial_class"][r, c] == 0
    keep = bare & (fields["elevation"][r, c] >= HILL_M) & (index[r, c] >= 0)
    held, deg, r, c = (a[keep] for a in (held, deg, r, c))
    i = index[r, c]
    rock = fields["rock_unit"][r, c]
    assert np.isfinite(rock + lines[i] + spare[i]).all() and (lines[i] > 0).all()
    tan = np.tan(np.radians(deg))
    _, flow, _ = flows(rock.astype(int), np.zeros_like(i))
    # Without drift the only path is through rock. Compare in mm per day.
    def tight(distance):
        return 1000 * flow * tan / (2 * distance) < spare[i]

    overlap = np.isfinite(undug[i])
    actual = tight(undug[i])
    flags = [tight(140.), tight(lines[i])]
    for low, high in BANDS:
        for flag in (False, True):
            on = overlap & (deg >= low) & (deg < high) & (actual == flag)
            if on.any():
                print("undug", low, flag, on.sum(), held[on].sum(), len(set(zip(r[on], c[on], strict=True))))
    print(source, len(i), "overlap", overlap.sum(), "disagreements",
          [int(((t != actual) & overlap).sum()) for t in flags])
    return held, deg, r // 100 * 100 + c // 100, np.column_stack((np.ones(len(i)), tan, *flags))


def predict(x, beta):
    return 1 / (1 + np.exp(-(x @ beta)))


def compare(pits, bores, column):
    y, _, blocks, x = pits
    held, deg, region, z = bores
    x, z = (a[:, [0, 1, column]] for a in (x, z))
    tight = z[:, 2].astype(bool)
    ids, group = np.unique(region, return_inverse=True)
    predictions = np.empty((len(z), 4))
    for j, b in enumerate(ids):
        train, test = blocks != b, region == b
        for n in range(1, 4):
            predictions[test, n-1] = predict(z[test, :n], fit(x[train, :n], y[train]))
    predictions[:, 3] = np.where(tight, 1., predictions[:, 1])
    for low, high in BANDS:
        for flag in (False, True):
            on = (deg >= low) & (deg < high) & (tight == flag)
            if on.any():
                print(low, flag, on.sum(), len(np.unique(region[on])), round(held[on].mean(), 3),
                      predictions[on].mean(0).round(3))
    loss = (predictions - held[:, None]) ** 2
    gain = loss[:, 1] - loss[:, 2]
    sums, counts = np.bincount(group, weights=gain), np.bincount(group)
    draws = np.random.default_rng(18).integers(len(ids), size=(1000, len(ids)))
    delta = sums[draws].sum(1) / counts[draws].sum(1)
    beta = fit(x, y)
    print("Brier constant slope joint override", loss.mean(0).round(5), "blocks won", (sums > 0).sum(),
          len(ids), "gain", np.percentile(delta, [5, 95]), "wins", (delta > 0).mean(), "fit", beta)
    return beta


def slopes(path, store, ways, folder):
    f = fetch(BRITAIN, "open", store).fields
    index = np.full(f["elevation"].shape, -1)
    with np.load(path) as z:
        index[tuple(z["at"].T)] = np.arange(len(z["at"]))
        spare = (z["k_pr"] - z["k_sun"]).sum(1) / 365.25
        lines = z["p_to_channel"]
    undug = np.full(len(lines), np.nan)
    with np.load(ways) as w:
        i = index[tuple(w["at"].T)]
        assert (i >= 0).all()
        undug[i] = w["undug"]
    pit, bore = (sites(folder, k, f, index, spare, lines, undug) for k in ("NSIsite", "AUGERsite"))
    return [compare(pit, bore, col) for col in (2, 3)]


def score(path, store, ways, countries, folder, *files):
    fits = slopes(path, store, ways, folder)
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    _, _, slope, there = pan_nation.parts(store, g.at)
    old = blanket.weights(g, False)
    weights = [old]
    for a, b, d in fits:
        share = 1 / (1 + np.exp(-(a + b * slope + d * g.tight[1])))
        trial = np.where(g.high & g.bare & there, share * g.free[:, None] / there.shape[1], old)
        assert np.isfinite(trial).all()
        weights.append(trial)
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        mapped = m["percent"][r, c] >= 50
    eng, wal = (v & ~peat_deep.shut(g.at) for v in peat_deep.england(g.at, countries))
    with np.load(peat_deep.OUT) as z:
        rows = {tuple(v): n for n, v in enumerate(z["at"])}
        deep = mapped.copy()
        deep[eng] = [tuple(v) in rows and z["share"][rows[tuple(v)], peat_deep.CUTS.index(peat_deep.DEEP)] >= .5
                     for v in g.at[eng]]
    scot = g.regions["Scotland"]
    regions = dict(GB=g.regions["all"], Scotland=scot, hills=scot & g.high[:, 0],
                   low=scot & ~g.high[:, 0], England=eng, Wales=wal, south=eng | wal)
    seen = []
    for file in files:
        with np.load(file) as z:
            np.testing.assert_array_equal(z["at"], g.at)
            for seed, depths in zip(z["seeds"], z["bog"], strict=True):
                seen.append(seed)
                layer = depths[z["arms"].tolist().index(blanket.ARM)]
                assert np.isfinite(layer[there]).all()
                for name, on in regions.items():
                    target, cut = (deep, peat_deep.DEEP) if name in ("England", "Wales", "south") else (mapped, peat.BOG_M)
                    scores, hits = [], []
                    for w in weights:
                        bog = (w[on] * (layer[on] >= cut)).sum(1)
                        hit, rival = right(bog, target[on], g.wet[on])
                        hits.append((hit, rival))
                        scores.append([100 * bog.mean(), hit-rival, hit-right(bog, target[on], g.drained[on])[1]])
                    if name == "hills":
                        print("hill hit and rival", np.round(hits, 3).tolist())
                    print(seed, name, np.round(scores, 2).tolist(), "change", np.round(np.subtract(*scores[1::-1]), 2))
    assert sorted(seen) == [0, 1, 2]


if __name__ == "__main__":
    score(*sys.argv[1:])
