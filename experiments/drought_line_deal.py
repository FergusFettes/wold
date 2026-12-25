"""Deals the ring places in two, one half to fit the line and one to judge it (drought_line.yaml), by the hash of their names. GenTree's stands came later, unseen, and all judge.

uv run python experiments/drought_line_deal.py RINGS.csv"""

import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

LATER = re.compile(r"[A-Z]{4}\d{2}")


def main(path):
    kinds, half, n = defaultdict(set), {}, defaultdict(lambda: [0, 0, 0])
    for r in csv.DictReader(open(path)):
        kinds[r["place"]].add(r["kind"])
    for p in sorted(kinds, key=lambda p: hashlib.sha256(f"line:{p}".encode()).hexdigest()):
        side = 2 if LATER.fullmatch(p) else int(sum(n[k][0] - n[k][1] for k in kinds[p]) > 0)
        half[p] = ("fit", "judge", "fresh")[side]
        for k in kinds[p]:
            n[k][side] += 1
    with open(Path(__file__).with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["place", "half"])
        w.writerows(sorted(half.items()))
    print("fit, judge, fresh:", dict(n))


if __name__ == "__main__":
    main(sys.argv[1])
