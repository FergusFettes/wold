"""Birch's own drought slope on evaporation by the sun, and whose slope it might borrow (drought_birch.yaml).

uv run --with-editable WEALD python experiments/drought_birch.py enough RINGS.csv     how many places tell one kind's slope from another's; reads oak, beech and pine of the fit and judge halves, and no birch
uv run --with-editable WEALD python experiments/drought_birch.py count RINGS.csv      birch's fresh places, beside each slope it might borrow"""

import sys

import numpy as np
import yaml
from drought_line import COUNTED, ENDS, ours, places

from wold.sources import records

records.AGENT = {"User-Agent": "python"}
KINDS = ("oak", "pine", "beech")
YEARS = 16  # counted years at the middle birch place, after the five before and the last left out


def slopes(p):
    """(kind end, hard end) of one place, by drought_line.fit's formula."""
    s, s0 = p["short"][p["dry"]].mean(), p["shorts"][p["dry"]].mean()
    return [lost / (s - s0 + lost * s0) for lost in (p["lost"][p["dry"]].mean(), p["lost"][p["worst"]].mean())]


def cut(p, first, n):
    """The place as if only n counted years were held, from `first`."""
    k = np.arange(first, first + n)
    out = p | {a: p[a][k] for a in ("years", "lost", "short", "shorts", "graded")}
    m = max(1, round(0.1 * n))
    out["dry"], out["worst"] = np.argsort(-out["short"], kind="stable")[:m], np.argsort(-out["lost"], kind="stable")[:m]
    return out


def enough(path):
    ends = yaml.safe_load(ENDS["sun"].read_text())["slopes"]
    got = [p for p in places(path, ("fit", "judge"), "sun") if p["is_dry"] and p["kind"] in COUNTED]
    rng = np.random.default_rng(0)
    for years in ("all", YEARS):
        for kind in KINDS:
            own = [p for p in got if p["kind"] == kind and (years == "all" or len(p["years"]) >= years)]
            print(f"\n{kind}, {len(own)} dry places, {years} counted years each; hard end recorded {ends[kind]['hard']}")
            for n in (4, 6, 9, 12, 20, 40):
                mid = []
                for _ in range(1000):
                    each = [own[i] for i in rng.integers(0, len(own), n)]
                    if years != "all":
                        each = [cut(p, rng.integers(0, len(p["years"]) - years + 1), years) for p in each]
                        each = [p for p in each if p["short"][p["dry"]].mean() >= 0.1]
                    if each:
                        mid.append(np.median([slopes(p) for p in each], 0))
                mid = np.array(mid)
                nearest = np.abs(mid[:, 1:] - np.array([ends[k]["hard"] for k in KINDS])).argmin(1)
                lo, m, hi = np.quantile(mid, [0.05, 0.5, 0.95], axis=0).T.reshape(2, 3)[1]
                kl, km, kh = np.quantile(mid[:, 0], [0.05, 0.5, 0.95])
                print(f"  {n:2d} places: hard end {m:.2f} ({lo:.2f} to {hi:.2f}), kind end {km:.2f} ({kl:.2f} to {kh:.2f}); nearest is " + ", ".join(f"{k} {np.mean(nearest == i):.0%}" for i, k in enumerate(KINDS)))


def count(path):
    e = yaml.safe_load(ENDS["sun"].read_text())
    borrow = {k: e["slopes"][k] for k in KINDS}
    got = [p for p in places(path, ("fresh",), "sun") if p["kind"] == "birch"]
    each = []
    for p in got:
        k, h = slopes(p)
        r = np.corrcoef(p["short"], p["lost"])[0, 1]
        print(f"{p['place']}: {len(p['years'])} counted years {p['years'].min()}-{p['years'].max()}, dry {p['years'][p['dry']].tolist()} short by {p['short'][p['dry']].mean():.2f}{'' if p['is_dry'] else ' NOT DRY by the index'};"
              f" lost {p['lost'][p['dry']].mean():.2f}, worst {p['years'][p['worst']].tolist()} lost {p['lost'][p['worst']].mean():.2f}; slope {k:.2f}, {h:.2f}; loss goes with shortage at r {r:.2f}")
        if p["is_dry"]:
            each.append((k, h))
    if not each:
        print("no place is dry by the index: no slope")
        return
    each = np.array(each)
    print(f"birch, {len(each)} dry places: middle {np.median(each, 0).round(2).tolist()}, least {each.min(0).round(2).tolist()}, most {each.max(0).round(2).tolist()}")
    dry = [p for p in got if p["is_dry"]]
    worst = np.median([p["lost"][p["worst"]].mean() for p in dry])
    lost = np.concatenate([p["lost"][p["dry"]] for p in dry])
    print(f"counted, middle place: dry years {np.median([p['lost'][p['dry']].mean() for p in dry]):.2f}, worst tenth {worst:.2f}; mean miss of no loss at all {np.abs(lost).mean():.3f}")
    for kind, b in borrow.items():
        for end in ("kind", "hard"):
            by = [ours(p, b[end], p["dry"]) for p in dry]
            m = np.median([x.mean() for x in by])
            print(f"  {kind}'s {end} end {b[end]}: loss {m:.2f} in the dry years, by place {', '.join(f'{x.mean():.2f}' for x in by)}; mean miss {np.abs(np.concatenate(by) - lost).mean():.3f}" + (f"; {m / worst:.2f} of the worst tenth counted" if end == "hard" else ""))


if __name__ == "__main__":
    {"enough": enough, "count": count}[sys.argv[1]](sys.argv[2])
