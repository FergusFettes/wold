"""Hidden hills with hidden recharge; the seen and the unseen go to two files.
uv run python experiments/groundwater/inverse/recharge_hidden.py SEEN.npz ANSWERS.npz

Eight named, then 120 drawn between the grid's points, each twice: all on time, and part of it late. Readings are off by up to half
their tolerance, the same errors in both. The second rain comes with the first one's share, and again with another."""
import sys

import numpy as np
from hidden import NAMED
from recharge import AT, RAIN_1, RAIN_2, SECOND, heads, respond
from section import LONG, Section, Tight, ground

PLAIN = [Tight(1.25, .375, 400, ((63, 76),))], 71., .13


def main(seen_to, answers_to):
    rng = np.random.default_rng(909)
    cases = [(n, *c, rng.uniform(.4, .9), rng.uniform(.4, .9), .2, 8., None) for n, c in NAMED.items()]
    cases += [("arrives above 50 m only", *PLAIN, .6, .8, .2, 8., "up"), ("60 % late, over 25 days", *PLAIN, .6, .8, .6, 25., None), ("whole layer, slow, share .4 then .9", [Tight(1.625, .5, 200)], 33., .085, .4, .9, .2, 8., None)]
    for i in range(120):
        w, c = rng.uniform(4, 20), rng.uniform(10, 90)
        layer = Tight(rng.uniform(1, 3), .5, np.exp(rng.uniform(np.log(30), np.log(1000))), ((c - w / 2, c + w / 2),) if i % 6 else ())
        cases.append(("drawn", [layer], np.exp(rng.uniform(np.log(12), np.log(170))), rng.uniform(.06, .24), *rng.uniform(.35, .95, 2), rng.uniform(.05, .3), rng.uniform(5, 15), None))
    seen, unseen = {k: [] for k in ("flow", "head", "after")}, {k: [] for k in ("first", "second")}
    times = np.array([2, 5, 10, 20, 30, 32, 35])
    for n, (_, layers, speed, y, f, f2, d, lag, where) in enumerate(cases):
        s = Section(ground(layers, *((400, 40) if n < 8 else (200, 40))))
        where = None if where is None else np.where(s.x > LONG / 2, 2., 0.)
        fast, slow = (respond(s, speed, *when, times, where) for when in ((0, 1), (1, lag)))
        eq, eh, ea = rng.uniform(-.125, .125, 4), rng.uniform(-.5, .5, (4, len(AT) - 1)), rng.uniform(-.5, .5)
        for name, part in (("flow", []), ("head", []), ("after", []), ("first", []), ("second", [])):
            for late in (0, d):
                q = (1 - late) * fast[0] + late * slow[0]
                h = heads(s, (1 - late) * fast[1] + late * slow[1]) / y
                both = [[RAIN_1 * f * h[5 + i, w] + RAIN_2 * g * h[i, w] for g in (f, f2)] for i, w in ((0, 1), (1, 2))]
                part.append({"flow": RAIN_1 * f * q[:4] + eq, "head": RAIN_1 * f * h[:4, :2] + eh, "after": np.array(both[0]) + ea,
                             "first": RAIN_1 * f * h[4, 2], "second": both[1]}[name])
            (seen if name in seen else unseen)[name].append(part)
    assert times[4] == SECOND
    np.savez(seen_to, **seen, sy_told=[c[3] + e for c, e in zip(cases, rng.uniform(-.01, .01, len(cases)))])
    np.savez(answers_to, **unseen, names=[c[0] for c in cases], f=[c[4] for c in cases], f2=[c[5] for c in cases], sy=[c[3] for c in cases])


if __name__ == "__main__":
    main(*sys.argv[1:])
