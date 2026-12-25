"""The share of sweet ground foretold at buried soils, and its marks when their soils are opened (acid_ground.yaml).

uv run python experiments/sweet_buried.py foretell STORE PLACES.csv      writes sweet_buried.csv, before anything of the soils is known
uv run python experiments/sweet_buried.py score SEEN.csv                 SEEN: id, sweet (0 to 1). Rows that share a place count as one"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TOLD, WITHIN, LEAST = Path(__file__).with_suffix(".csv"), 0.15, 15


def foretell(store: str, path: str) -> None:
    from sweet_ground import through_time

    rows = list(csv.DictReader(open(path)))
    ages = [(float(q["age_young"]) + float(q["age_old"])) / 2 for q in rows]
    got = through_time(store, [*ages, 0.0])
    with open(TOLD, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["id", "place", "age", "age_sure", "frozen", "today"])
        for i, (q, a) in enumerate(zip(rows, ages, strict=True)):
            at = 1229 - int(float(q["y"]) // 1000), int(float(q["x"]) // 1000)
            out.writerow([q["id"], q["one_place"] or q["id"], f"{a:.0f}", q["age_sure"], *(f"{got[k][at]:.3f}" for k in (i, -1))])


def places(rows: list[dict], *names: str) -> np.ndarray:
    """The mean of each column over the rows of each place, (places, names)."""
    at = defaultdict(list)
    for q in rows:
        at[q["place"]].append([float(q[n]) for n in names])
    return np.array([np.mean(v, 0) for v in at.values()])


def score(path: str) -> None:
    seen = {q["id"]: q["sweet"] for q in csv.DictReader(open(path))}
    told = [q | {"seen": seen[q["id"]]} for q in csv.DictReader(open(TOLD)) if seen.get(q["id"], "") != ""]
    assert set(seen) <= {q["id"] for q in csv.DictReader(open(TOLD))}
    for name, rows in {"all": told, "age sure": [q for q in told if q["age_sure"] == "yes"]}.items():
        if not rows:
            continue
        s, old, now = places(rows, "seen", "frozen", "today").T
        gain, rng = (now - s) ** 2 - (old - s) ** 2, np.random.default_rng(0)
        better = np.mean([gain[rng.integers(len(s), size=len(s))].mean() > 0 for _ in range(5000)])
        near, sharper = abs(s.mean() - old.mean()) <= WITHIN, gain.mean() > 0
        print(f"{name}, {len(rows)} rows in {len(s)} places: sweet {s.mean():.2f}, foretold {old.mean():.2f} by the frozen curve, {now.mean():.2f} by today's")
        print(f"  within {WITHIN}: {'yes' if near else 'no'}; Brier {np.mean((old - s) ** 2):.3f} for {np.mean((now - s) ** 2):.3f} by today's: {'better' if sharper else 'no better'}, in {better:.0%} of draws of places")
        print("  " + ("PASS" if near and sharper else "FAIL") + ("" if len(s) >= LEAST else f", but under {LEAST} places: a look, no verdict"))


if __name__ == "__main__":
    {"foretell": foretell, "score": score}[sys.argv[1]](*sys.argv[2:])
