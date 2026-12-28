"""Does knowing the topsoil help beyond knowing the survey? Build only."""

from collections import Counter, defaultdict

from pyproj import Transformer

from texture_below import TOP_CM, build_profiles, pairs


def majority(labels, fallback):
    counts = Counter(labels)
    if not counts:
        return fallback
    tied = [
        x for x in ("coarse", "medium", "fine") if counts[x] == max(counts.values())
    ]
    return fallback if fallback in tied else tied[0]


def predict(train, survey, top):
    pooled = majority([b for _, _, b in train], "coarse")
    same = [(t, b) for s, t, b in train if s == survey]
    usual = majority([b for _, b in same], pooled)
    conditional = majority([b for t, b in same if t == top], usual)
    return usual, top, conditional


def score(panel):
    gains = defaultdict(Counter)
    totals = defaultdict(Counter)
    for site, (block, survey, top, below) in panel.items():
        train = [(s, t, b) for k, s, t, b in panel.values() if k != block]
        guesses = predict(train, survey, top)
        hits = Counter(
            dict(
                zip(
                    ("survey", "top", "both"),
                    (int(g == below) for g in guesses),
                    strict=True,
                )
            )
        )
        delta = {k: hits[k] - hits["survey"] for k in ("top", "both")}
        print(site, block, survey, top, below, guesses, delta)
        gains[block].update(delta)
        for group in ("all", survey, below):
            totals[group].update(hits)
            totals[group]["sites"] += 1
            totals[group]["coarse"] += int(below == "coarse")
    for group, counts in sorted(totals.items()):
        print(group, counts)
    for key in ("top", "both"):
        print(key, "block gains", Counter(g[key] for g in gains.values()))
    return gains


def main():
    profiles = list(build_profiles())
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    blocks = {}
    for p, _ in profiles:
        xy = to.transform(float(p["longitude"]), float(p["latitude"]))
        blocks[p["profile_id"]] = tuple(int(v // 100000) for v in xy)
    for depth in (TOP_CM, 2 * TOP_CM):
        print(depth)
        score(
            {
                site: (blocks[pid], survey, top, below)
                for site, (survey, top, below, shared, pid) in pairs(
                    profiles, depth
                ).items()
                if not shared
            }
        )


if __name__ == "__main__":
    main()
