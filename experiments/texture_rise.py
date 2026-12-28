"""How far does topsoil change the model's maximum rise? WoSIS build only."""

from collections import Counter
from statistics import mean, median

from pyproj import Transformer

from texture_below import TOP_CM, band, build_profiles, pairs
from texture_support import group
from wold.engine.params import TEXTURES
from wold.engine.water import rise_max


def rate(name, gap):
    bubbling, lam, ks, _ = TEXTURES[name]
    return rise_max(gap, ks, bubbling, lam)


def panel(profiles, start, *, keep_missing=False):
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    by_id = {p["profile_id"]: (p, rows) for p, rows in profiles}
    missing = Counter()
    for site, (survey, _, _, shared, pid) in pairs(profiles, start).items():
        if shared:
            continue
        p, rows = by_id[pid]
        top, below = (band(pid, rows, d, detailed=True)[0] for d in (0, start))
        if top not in TEXTURES or below not in TEXTURES:
            missing[top, below] += 1
            if not keep_missing:
                continue
        xy = to.transform(float(p["longitude"]), float(p["latitude"]))
        yield site, tuple(int(v // 100000) for v in xy), survey, top, below
    print("unsupported", missing)


def errors(rows, gap, verbose=False):
    for site, block, survey, top, below in rows:
        other = [(s, rate(b, gap)) for _, k, s, _, b in rows if k != block]
        pooled = median(r for _, r in other)
        same = [r for s, r in other if s == survey]
        usual = median(same) if same else pooled
        target = rate(below, gap)
        misses = [abs(r - target) for r in (pooled, usual, rate(top, gap))]
        if verbose:
            print(site, block, survey, top, below, misses, misses[1] - misses[2])
        yield misses


def gain(rows, gap, index):
    return mean(m[index] - m[2] for m in errors(rows, gap))


def main():
    profiles = list(build_profiles())
    for start in (TOP_CM, 2 * TOP_CM):
        rows = list(panel(profiles, start))
        blocks = {r[1] for r in rows}
        print(start, len(rows), len(blocks))
        for gap in (0.5, 1, 1.5, 2):
            scores = list(errors(rows, gap, True))
            print("summary", gap, *map(mean, zip(*scores, strict=True)))
            for i in (0, 1):
                drops = [gain([r for r in rows if r[1] != k], gap, i) for k in blocks]
                print("gain", i, gain(rows, gap, i), min(drops), max(drops))
            for match in (True, False):
                misses = [
                    t
                    for (*_, a, b), (_, _, t) in zip(rows, scores, strict=True)
                    if (group(a) == group(b)) == match
                ]
                print("match", match, len(misses), sum(misses), max(misses, default=0))


if __name__ == "__main__":
    main()
