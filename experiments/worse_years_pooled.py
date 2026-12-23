"""Worse years from the tail of all the build years, with what those years leave unknown (worse_years.yaml, second try).

uv run python experiments/worse_years_pooled.py [build|test]"""

import sys

import numpy as np
from worse_years import SPANS, span, worst

from wold.engine import Record, draw
from wold.engine.weather import TAIL_SHAPES, TAIL_SHARE, _curve, severity

DEALS, NAMES = 1000, ("dry summer half", "dry 18 months", "cold winter", "hot summer")


def part_of(r: Record, on) -> Record:
    tas, pr = r.tas[on], r.pr[on]
    return Record(r.years[on], tas - tas.mean(0), pr / pr.mean(0), r.pet[on])


def factors(seen: Record, picks: np.ndarray, shapes, unsure: bool) -> np.ndarray:
    bad, n = severity(seen), len(seen.years)
    rank = {k: np.argsort(np.argsort(v)) for k, v in bad.items()}
    kind = np.array(list(rank)).take(np.argmax(np.stack(list(rank.values())), 0))
    out = np.ones(picks.shape)
    for s, deal in enumerate(picks):
        rng = np.random.default_rng([11, s])
        again = rng.integers(0, n, n) if unsure else np.arange(n)
        u = rng.random(len(deal))
        for year in range(n):
            k = kind[year]
            if rank[k][year] < n - round(TAIL_SHARE * n):
                continue
            at = deal == year
            q = _curve(bad[k][again], shapes[k in ("hot summer", "cold winter")])
            out[s, at] = np.maximum(q((rank[k][year] + u[at]) / n), 0) / bad[k][year]
    return out


def foretell(seen: Record, unseen: Record, tally: dict, misses: dict) -> None:
    real, n = worst(unseen.tas[:, 0], unseen.pr[:, 0]), len(seen.years)
    picks = np.stack([draw(s + 1, n, len(unseen.years), 1) for s in range(DEALS)])
    print(f"\n{unseen.years[0]}-{unseen.years[-1]} from {n} years")
    rules = {"none": None} | {f"{k}, sure": (v, False) for k, v in TAIL_SHAPES.items() if k == "working"} | {k: (v, True) for k, v in TAIL_SHAPES.items()}
    for rule, how in rules.items():
        f = np.ones(picks.shape) if how is None else factors(seen, picks, *how)
        made = worst(seen.tas[picks, 0] * f[..., None], np.maximum(1 + (seen.pr[picks, 0] - 1) * f[..., None], 0))
        low, mid, high = np.quantile(made, [0.05, 0.5, 0.95], axis=0)
        inside = (real >= low) & (real <= high)
        tally.setdefault(rule, []).append(inside)
        s = np.sort(made, 0)  # continuous ranked probability score: how far off and how loose, lower is better
        weigh = (2 * np.arange(1, DEALS + 1) - DEALS - 1)[:, None]
        misses.setdefault(rule, []).append(np.abs(made - real).mean(0) - (weigh * s).sum(0) / DEALS**2)
        print(f"  {rule:14s}" + "  ".join(f"{k}: {real[i]:.2f} in {low[i]:.2f}..{high[i]:.2f} {'yes' if inside[i] else 'NO'}" for i, k in enumerate(NAMES)))


def main(part: str) -> None:
    a, b = (span(y) for y in SPANS["build"])
    whole = Record(np.r_[a.years, b.years], np.r_[a.tas, b.tas], np.r_[a.pr, b.pr], np.r_[a.pet, b.pet])
    tally, misses = {}, {}
    if part == "build":
        for block in np.array_split(np.arange(len(whole.years)), 5):
            on = np.zeros(len(whole.years), bool)
            on[block] = True
            foretell(part_of(whole, ~on), part_of(whole, on), tally, misses)
    else:
        for y in SPANS["test"]:
            foretell(whole, span(y), tally, misses)
    for k, v in misses.items():
        print(f"  miss {k:14s}" + "  ".join(f"{n} {x:.3f}" for n, x in zip(NAMES, np.mean(v, 0), strict=True)))
    print({k: f"{int(np.sum(v))} of {np.size(v)}" for k, v in tally.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build")
