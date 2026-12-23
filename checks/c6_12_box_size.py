"""6.12 The same choke points when the box is doubled, and how wide a margin they need.

Rule from this check: a map of gates counts land for 10 km around it. Without a margin 11 of 20 gates hold, with 5 km 13, with 10 km 16."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gates_data import BOX, by_luck, same_stretch, shared, top20  # noqa: E402

CHECK = dict(
    id="6.12", mark="15 of the top 20 gates of a 40 km box, on the same stretch, when the box is 80 km", data=["checks/data/network.txt"],
    licence="Open Government Licence v3 (OS Terrain 50, Open Rivers, VectorMap; HadUK-Grid)", kind="open",
    expected="FAIL without a margin: 8 to 14 of 20. With 10 km of margin 15 or more. By stretch, with steepness and 32 directions: 9 to 14 without, 15 to 18 with 10 km", levels=["full"], minutes=30,
)
grow = lambda b, m: (b[0] - m, b[1] - m, b[2] + m, b[3] + m)  # noqa: E731


def run(level, data):
    at = {m: top20(data.raw, grow(BOX, m), 100, month=6, core=BOX) for m in (0, 5000, 10_000, 20_000)}
    same = {m: same_stretch(at[m], at[20_000]) for m in (0, 5000, 10_000)}
    return dict(value=same[0][0], unit="of 20 gates found again", better="higher", n=20, baseline=by_luck(at[20_000], BOX), passed=same[0][0] >= 15,
                parts={"margin_5_km": same[5000][0], "margin_10_km": same[10_000][0], "points_apart_m": same[0][1], "old_rule": shared(at[0]["spot"], at[20_000]["spot"])},
                note="at 100 m pixels")
