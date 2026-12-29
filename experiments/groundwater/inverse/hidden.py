"""Makes the hidden hills and writes what is seen of them apart from what is not.
uv run python experiments/groundwater/inverse/hidden.py SEEN.npz ANSWERS.npz

Five named hills, then 120 drawn between the grid's points. Finer mesh than the fit's. No error is added to the readings."""
import sys

import numpy as np
from family import DAYS, LATE, POINT, WELLS, at, seen
from section import Section, Tight, ground

# name: layers, K / Sy, Sy
NAMED = {
    "gap, off the grid": ([Tight(1.25, .375, 400, ((63, 76),))], 71., .13),
    "whole, off the grid": ([Tight(1.625, .5, 200)], 33., .085),
    "two gaps, dipping": ([Tight(.75, .5, 500, ((22, 29), (81, 88)), dip=.02)], 47., .12),
    "layer uphill of 35 m only": ([Tight(1.25, .5, 1000, starts=35)], 24., .095),
    "tight wall top to base, 40-50 m": ([Tight(0, 5, 30, ((0, 40), (50, 100)))], 90., .15),
}


def main(seen_to, answers_to):
    rng = np.random.default_rng(2026)
    cases = list(NAMED.values())
    for i in range(120):
        w, c = rng.uniform(4, 20), rng.uniform(10, 90)
        gaps = ((c - w / 2, c + w / 2),) if i % 6 else ()
        cases.append(([Tight(rng.uniform(1, 3), .5, np.exp(rng.uniform(np.log(30), np.log(1000))), gaps)], np.exp(rng.uniform(np.log(12), np.log(170))), rng.uniform(.06, .24)))
    flow, top, deep, late, sy = [], [], [], [], []
    for n, (layers, speed, y) in enumerate(cases):
        s = Section(ground(layers, *((400, 40) if n < len(NAMED) else (200, 40))))
        q, h, d = seen(s, speed)
        flow.append(q[:-1])
        top.append(at(s, h[:-1], WELLS) / y)
        deep.append(at(s, d[:-1], WELLS) / y)
        late.append(at(s, h[-1:], POINT)[0] / y)
        sy.append(y)
    np.savez(seen_to, days=DAYS, flow=flow, top=top, deep=deep, sy=sy)
    np.savez(answers_to, late=late, day=LATE, point=POINT, names=[*NAMED, *(["whole" if i % 6 == 0 else "gap" for i in range(120)])])


if __name__ == "__main__":
    main(*sys.argv[1:])
