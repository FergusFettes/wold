"""Does stretching the worst recorded years foretell the worst of years not seen? (worse_years.yaml)

uv run python experiments/worse_years.py [build|test]"""

import sys
from pathlib import Path

import numpy as np

from wold.engine import Record, draw
from wold.engine.weather import TAIL_SHAPES, stretch

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from c5_2_runs import ROUND, SPAN, SPANS, monthly  # noqa: E402

DEALS = 1000


def span(first: int) -> Record:
    """The months of a span against the 31 years round each: England and Wales rain, central England warmth. At one place."""
    data = Path(__file__).parents[1] / "checks/data"
    out = {}
    for k, name in (("tas", "hadcet_monthly.txt"), ("pr", "hadewp_monthly.txt")):
        m = monthly(data / name)
        ys = [y for y in range(first, first + SPAN) if y in m]
        near = {y: np.mean([m[q] for q in range(y - ROUND, y + ROUND + 1) if q in m], 0) for y in ys}
        out[k] = {y: m[y] - near[y] if k == "tas" else m[y] / near[y] for y in ys}
    ys = sorted(out["tas"].keys() & out["pr"].keys())
    tas, pr = (np.stack([out[k][y] for y in ys])[:, None] for k in ("tas", "pr"))
    return Record(np.array(ys), tas - tas.mean(0), pr / pr.mean(0), np.ones_like(pr))


def worst(tas, pr) -> np.ndarray:
    """Driest April to September, driest 18 months, coldest December to February (of a calendar year), hottest June to August; (..., years, 12)."""
    long = pr.reshape(*pr.shape[:-2], -1)
    total = np.cumsum(long, -1)
    dry18 = ((total[..., 18:] - total[..., :-18]) / 18).min(-1)
    return np.stack([pr[..., 3:9].mean(-1).min(-1), dry18, tas[..., [0, 1, 11]].mean(-1).min(-1), tas[..., 5:8].mean(-1).max(-1)], -1)


def main(part: str) -> None:
    names = ("dry summer half", "dry 18 months", "cold winter", "hot summer")
    a, b = (span(y) for y in SPANS[part])
    tally = {}
    for seen, unseen in ((a, b), (b, a)):
        real = worst(unseen.tas[:, 0], unseen.pr[:, 0])
        n, years = len(seen.years), len(unseen.years)
        picks = np.stack([draw(s + 1, n, years, 1) for s in range(DEALS)])
        print(f"\nfrom {seen.years[0]}-{seen.years[-1]}, the worst of {unseen.years[0]}-{unseen.years[-1]}")
        for rule in ("none", *TAIL_SHAPES):
            f = np.ones(picks.shape) if rule == "none" else stretch(seen, picks, TAIL_SHAPES[rule])
            made = worst(seen.tas[picks, 0] * f[..., None], np.maximum(1 + (seen.pr[picks, 0] - 1) * f[..., None], 0))
            low, mid, high = np.quantile(made, [0.05, 0.5, 0.95], axis=0)
            inside = (real >= low) & (real <= high)
            tally.setdefault(rule, []).append(inside)
            print(f"  {rule:8s}" + "  ".join(f"{k}: {real[i]:.2f} in {low[i]:.2f}..{high[i]:.2f} {'yes' if inside[i] else 'NO'}" for i, k in enumerate(names)))
    print({k: f"{int(np.sum(v))} of 8 inside" for k, v in tally.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build")
