"""0.2 The water engine gives the same bits for a run alone, in a batch and in a batch turned round. Rivers are not covered."""

import numpy as np
from made_up import CASES, engine, weather

CHECK = dict(id="0.2", mark="exact", data=[], licence="none needed", kind="open", expected="0", levels=["full"], minutes=1)


def grow(cases, seeds, years=30):
    e, w = engine(cases), weather(seeds, years)
    return np.stack([e.year(w.year(y))["index"] for y in range(years)])


def run(level, data):
    seeds = [i % 3 for i in range(len(CASES))]
    many = grow(CASES, seeds)
    gaps = [np.abs(grow([CASES[i]], [seeds[i]])[:, 0] - many[:, i]).max() for i in range(len(CASES))]
    gaps.append(np.abs(grow(CASES[::-1], seeds[::-1])[:, ::-1] - many).max())
    return dict(value=float(max(gaps)), unit="largest gap in drought index", n=len(CASES), passed=max(gaps) == 0, partial=True,
                note="rivers cut from a box are not compared with the national run yet")
