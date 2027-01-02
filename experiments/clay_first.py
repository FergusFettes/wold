"""Compare parent material rules on exactly the same build borings as auger_texture."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from auger_texture import group, sample

from storage_panel import PROFILE, ground, run
from storage_panel import sample as basins

from wold.engine.site import _places


def compact(store, keys):
    """Release each strip of the map once its selected cells have been copied."""
    return [(s, key, m, {k: np.copy(v) for k, v in fields.items()})
            for s, key, m, fields in ground(store, keys, evaporation="warmth")]


def predictions(store, cells):
    keys = sorted(r * 660 + c for (r, c), obs in cells.items() if any(ok for _, ok in obs))
    for batch in np.array_split(keys, 5):
        rows = compact(store, batch)
        if not rows:
            continue
        land = [divmod(int(row[1]), 660) for row in rows]
        guesses = []
        for rule in ("named", "clay_first"):
            p, _ = _places(rows, rule, "mapped")
            guesses.append(p.texture[np.arange(len(rows)), p.area.argmax(1)])
        yield from zip(land, *guesses, strict=True)


def score(store, cells):
    blocks = defaultdict(list)
    for (r, c), old, new in predictions(store, cells):
        for obs, clear in cells[r, c]:
            if clear:
                blocks[(1229 - r) // 20, c // 20].append((obs, group(old), group(new)))
    for label in ("all", "coarse", "medium", "fine"):
        counts = []
        for pairs in blocks.values():
            hits = [(a == b, a == c) for a, b, c in pairs if label in ("all", a)]
            if hits:
                counts.append([len(hits), *np.sum(hits, axis=0)])
        n, old, new = np.array(counts).T
        print(label, "sites, old, new", n.sum(), old.sum(), new.sum(),
              "blocks up/tied/down", sum(new > old), sum(new == old), sum(new < old),
              "mean block change", np.mean((new - old) / n))


def rivers(store, folder, lines):
    _, seen, sampled = zip(*basins(folder, 32, rivers=lines), strict=True)
    rows = compact(store, np.unique(sampled))
    lookup = np.full(1230 * 660, -1)
    lookup[[int(row[1]) for row in rows]] = np.arange(len(rows))
    idx = lookup[np.array(sampled)]
    assert ((idx >= 0).mean(-1) >= 0.9).all()
    print("basins, squares", len(seen), len(rows))
    seen = np.array(seen)[:, None]
    print("constant error", np.median(abs(seen - np.median(seen))))
    for structure in (None, PROFILE.awc_structure):
        for rule in ("named", "clay_first"):
            p, f = _places(rows, rule, "mapped")
            result = run(p, f, structure, "forest")
            assert np.isfinite(result).all()
            means = np.nanmean(np.where(idx[..., None] >= 0, result[idx], np.nan), axis=2)
            stats = np.dstack((means, abs(means[:, :, 1] - seen)))
            if rule == "named":
                base = stats
            print(structure, rule, "medians", np.median(stats, axis=0))
            if rule == "clay_first":
                print("median paired changes", np.median(stats - base, axis=0))
                print("smaller error", (stats[..., -1] < base[..., -1]).sum(0))


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    score(sys.argv[1], sample(Path(sys.argv[2])))
    rivers(sys.argv[1], Path(sys.argv[3]), sys.argv[4])
