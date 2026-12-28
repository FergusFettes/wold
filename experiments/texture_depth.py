"""Does the texture class depend on how deep we sample? Public build profiles only."""

from collections import Counter, defaultdict

from texture_support import (
    FRACTIONS,
    TOP_CM,
    build_profiles,
    complete,
    group,
    topsoil,
    usda,
)


def texture(pid, rows, depth, *, detailed=False):
    if depth < TOP_CM:
        rows = [
            dict(r, lower_depth=str(min(depth, float(r["lower_depth"]))))
            for r in rows
            if r["property"] in FRACTIONS and r["value_avg"]
        ]
    t = topsoil(rows, {pid}).get(pid, {})
    if all(k in t for k in FRACTIONS):
        total = sum(t[k] for k in FRACTIONS)
        name = usda(*(100 * t[k] / total for k in FRACTIONS))
        return name if detailed else group(name)


def whole_minutes(p):
    # Allow rounding to four decimal places in degrees.
    return all(
        abs(v - round(v * 60) / 60) <= 0.00005
        for v in map(float, (p["longitude"], p["latitude"]))
    )


def main():
    sites = defaultdict(list)
    fine = set()
    located = Counter()
    support = defaultdict(set)
    for p, rows in build_profiles():
        pid = p["profile_id"]
        kind = texture(pid, rows, TOP_CM)
        if not kind:
            continue
        site = p["site_id"]
        records = sites[site]
        if kind == "fine":
            fine.add(site)
        if p["positional_uncertainty"] == "Circa 100 m":
            for depth in (10, 20, TOP_CM):
                if complete(rows, depth):
                    support[depth, texture(pid, rows, depth)].add(site)
        if complete(rows):
            if p["positional_uncertainty"] == "Circa 100 m":
                located[kind, whole_minutes(p)] += 1
            layered = any(
                r["property"] in FRACTIONS
                and r["value_avg"]
                and 0 < float(r["upper_depth"]) < TOP_CM
                for r in rows
            )
            records.append(
                (
                    p["dataset_code"],
                    texture(pid, rows, 10),
                    texture(pid, rows, 20),
                    kind,
                    layered,
                )
            )
    for depth in (10, 20, TOP_CM):
        groups = [v for (d, _), v in support.items() if d == depth]
        print(depth, "extra class memberships", sum(map(len, groups)) - len(set().union(*groups)))
    print({k: len(v) for k, v in sorted(support.items())})
    print(len(sites), len(fine), located)
    print(Counter(map(len, sites.values())))
    pairs = [s[0] for s in sites.values() if len(s) == 1]
    print("layered", Counter(p[3] for p in pairs if p[4]))
    for site, records in sites.items():
        if len(records) == 1:
            survey, ten, twenty, kind, layered = records[0]
            print(site, survey, ten, twenty, kind, layered)
    for survey in ["all", *sorted({p[0] for p in pairs})]:
        panel = [p for p in pairs if survey in ("all", p[0])]
        for i in (1, 2):
            print(
                survey,
                i * 10,
                len(panel),
                sum(p[3] == "coarse" for p in panel),
                Counter((p[3], p[i]) for p in panel),
            )


if __name__ == "__main__":
    main()
