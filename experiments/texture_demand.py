"""Does copying topsoil help after demand limits rise? WoSIS build only."""

from statistics import mean, median

from texture_rise import build_profiles, panel, rate


def scores(rows, gap, demand, verbose=False):
    # Apply the limit before taking medians, including for even samples.
    def supply(name):
        return min(demand, rate(name, gap))

    for site, block, survey, top, below in rows:
        train = [(s, supply(b)) for _, k, s, _, b in rows if k != block]
        pooled = median(r for _, r in train)
        local = [r for s, r in train if s == survey]
        usual = median(local) if local else pooled
        target = supply(below)
        errors = [abs(x - target) for x in (pooled, usual, supply(top))]
        if verbose:
            print(site, block, survey, "survey" if local else "fallback", errors,
                  errors[0] - errors[2], errors[1] - errors[2])
        yield errors


def summary(rows, gap, demand, verbose=False):
    return list(map(mean, zip(*scores(rows, gap, demand, verbose), strict=True)))


def main():
    rows = list(panel(list(build_profiles()), 60))
    blocks = sorted({r[1] for r in rows})
    for gap in (0.5, 1, 1.5, 2):
        for demand in (0.5, 1, 2, 4):
            full = summary(rows, gap, demand, True)
            drops = [summary([r for r in rows if r[1] != k], gap, demand) for k in blocks]
            print("summary", gap, demand, *full)
            for i in (0, 1):
                gains = [x[i] - x[2] for x in drops]
                print("gain", i, full[i] - full[2], min(gains), max(gains))


if __name__ == "__main__":
    main()
