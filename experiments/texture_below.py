"""Can the measured topsoil stand for the next two 30 cm bands? Build only."""

from collections import Counter, defaultdict

from pyproj import Transformer

from texture_depth import FRACTIONS, TOP_CM, build_profiles, complete, texture


def band(pid, rows, start, *, detailed=False):
    """Move the band to zero so card 4.2 can weight and classify it."""
    cut = []
    shared = False
    for r in rows:
        if r["property"] not in FRACTIONS or not r["value_avg"]:
            continue
        if not r["upper_depth"] or not r["lower_depth"]:
            return None
        lo, hi = float(r["upper_depth"]), float(r["lower_depth"])
        if hi <= start or lo >= start + TOP_CM:
            continue
        shared |= start > 0 and lo < TOP_CM
        cut.append(
            dict(r, upper_depth=str(max(0, lo - start)), lower_depth=str(hi - start))
        )
    if complete(cut):
        return texture(pid, cut, TOP_CM, detailed=detailed), shared


def pairs(profiles, start):
    sites = defaultdict(list)
    for p, rows in profiles:
        pid = p["profile_id"]
        top = band(pid, rows, 0)
        below = band(pid, rows, start)
        if top and below:
            sites[p["site_id"]].append((p["dataset_code"], top[0], *below, pid))
    return {site: records[0] for site, records in sites.items() if len(records) == 1}


def main():
    profiles = list(build_profiles())
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    blocks = {}
    for p, _ in profiles:
        xy = to.transform(float(p["longitude"]), float(p["latitude"]))
        blocks[p["profile_id"]] = tuple(int(v // 100000) for v in xy)
    for start in (TOP_CM, 2 * TOP_CM):
        panel = pairs(profiles, start)
        for site, (survey, top, below, shared, pid) in panel.items():
            print(
                start,
                site,
                survey,
                top,
                below,
                shared,
                int(top == below) - int(below == "coarse"),
            )
        for separate in (False, True):
            rows = [r for r in panel.values() if not separate or not r[3]]
            gains = Counter()
            for _, t, b, _, pid in rows:
                gains[blocks[pid]] += int(t == b) - int(b == "coarse")
            print("blocks", start, separate, sorted(gains.values()))
            for survey in ["all", *sorted({r[0] for r in rows})]:
                counts = Counter(
                    (t, b) for s, t, b, _, _ in rows if survey in ("all", s)
                )
                hits = sum(n for (t, b), n in counts.items() if t == b)
                coarse = sum(n for (_, b), n in counts.items() if b == "coarse")
                print(
                    "summary",
                    start,
                    separate,
                    survey,
                    counts.total(),
                    hits,
                    coarse,
                    hits - coarse,
                    counts,
                )


if __name__ == "__main__":
    main()
