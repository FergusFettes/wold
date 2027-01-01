"""Building only. Count and score LandIS borings without writing points or profiles."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from texture_support import TOP_CM, group

from wold.engine.site import _places
from wold.store import fetch, load_manifest


def rows(folder, name):
    with (folder / f"AUGER{name}.build.jsonl").open() as stream:
        next(stream)
        yield from map(json.loads, stream)


def mineral(name):
    """Match British names to card groups by name, retaining the field description separately."""
    base = name.removeprefix("humose ")
    for size in ("fine ", "medium ", "coarse "):
        base = base.replace(size, "")
    if base in ("sand", "loamy sand", "sandy loam", "sandy silt loam", "silt loam",
                "sandy clay loam", "clay loam", "silty clay loam", "sandy clay", "clay", "silty clay"):
        return group(base.replace(" ", "_"))
    return None


def top(layers):
    """One group throughout the first 30 cm. Reject gaps, overlaps and unknown textures."""
    end, groups = 0, set()
    for a, b, name in sorted(layers):
        if a >= TOP_CM:
            break
        if a != end or b <= a:
            return None
        groups.add(mineral(name))
        end = b
    return groups.pop() if end >= TOP_CM and len(groups) == 1 else None


def sample(folder):
    sites = {q["AUGERID"]: (q["EASTING"], q["NORTHING"]) for q in rows(folder, "site")}
    layers, bad, bottoms = defaultdict(list), set(), {}
    for q in rows(folder, "profile"):
        key, a, b = q["AUGERID"], q["UPPER_DEPTH"], q["LOWER_DEPTH"]
        if b is not None and 0 < b < 999:
            bottoms[key] = max(b, bottoms.get(key, 0))
        if sites.get(key) != (q["EASTING"], q["NORTHING"]) or a is None or b is None or b >= 999:
            bad.add(key)
        else:
            layers[key].append((a, b, (q["TEXTURE"] or "").strip()))
    depths = np.array([bottoms[k] for k in sites if k in bottoms])
    print("sites, finite bottoms, quartiles cm, reaching 30/60/90/100 cm", len(sites), len(depths),
          np.percentile(depths, [25, 50, 75]), [int(sum(depths >= d)) for d in (30, 60, 90, 100)])
    cells = defaultdict(list)
    for key, (x, y) in sites.items():
        if key in bad or not (0 < x < 660000 and 0 < y < 1230000):
            continue
        if label := top(layers[key]):
            cells[1229 - y // 1000, x // 1000].append((label, all(100 < v % 1000 < 900 for v in (x, y))))
    for inside in (False, True):
        print("clear" if inside else "all", Counter(t for obs in cells.values() for t, ok in obs if ok or not inside))
    return cells


def score(store, cells):
    m = load_manifest(store, "open")
    dry = [not c["treeless"] for c in m["classes"]]
    pairs = []
    for north in range(0, 1230, 100):
        south = min(north + 100, 1230)
        keys = [(r, c) for r, c in cells if north <= r < south and any(ok for _, ok in cells[r, c])]
        if not keys:
            continue
        fields = fetch((0, (1230 - south)*1000, 660000, (1230 - north)*1000), "open", store).fields
        land = [(r, c) for r, c in keys if fields["site_fraction[class]"][r - north, c, dry].sum() > 0]
        if not land:
            continue
        p, _ = _places(((store, str(i), m, {k: v[r - north, c] for k, v in fields.items()}) for i, (r, c) in enumerate(land)), "named", "mapped")
        for i, key in enumerate(land):
            pred = group(p.texture[i, p.area[i].argmax()])
            pairs.extend((obs, pred, key) for obs, ok in cells[key] if ok)
    for label in ("all", "coarse", "medium", "fine"):
        use = [(a, b, k) for a, b, k in pairs if label in ("all", a)]
        print(label, "sites, cells, right now, always coarse", len(use), len({k for _, _, k in use}),
              sum(a == b for a, b, _ in use), sum(a == "coarse" for a, _, _ in use))


if __name__ == "__main__":
    score(sys.argv[1], sample(Path(sys.argv[2])))
