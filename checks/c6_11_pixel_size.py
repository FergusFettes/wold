"""6.11 The same choke points at 50, 100 and 250 m, for a plain walker in summer on Strathspey and the Cairngorms.

First rule: costliest spots within 250 m of each other. It scored 0 of 20, as a gate can be shut anywhere along a pass. Now two gates are the same
if half the shorter stretch lies within 250 m of the other. The old rule is still reported."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gates_data import BOX, by_luck, same_stretch, shared, top20  # noqa: E402

CHECK = dict(
    id="6.11", mark="15 of the top 20 gates on the same stretch, at 100 and at 250 m against 50 m", data=["checks/data/network.txt"],
    licence="Open Government Licence v3 (OS Terrain 50, Open Rivers, VectorMap; HadUK-Grid)", kind="open",
    expected="FAIL: 12 to 16 of 20 at 100 m, 5 to 10 at 250 m, where a waded river joins an unwadeable one in one cell. Written after one look at 100 m, which showed one valley counted ten times; the tool now merges those. Third run, after a score of 0 and a small box: 3 to 6 by the old rule; by stretch 11 to 15 at 100 m, 7 to 11 at 250 m: FAIL. Fourth, with steepness and 32 directions, which bring the traffic of pixel sizes closer: 12 to 16 at 100 m, 7 to 11 at 250 m, still FAIL", levels=["full"], minutes=3,
)


def run(level, data):
    at = {r: top20(data.raw, BOX, r, month=6, shares=(0.7, 0.9)) for r in (50, 100, 250)}
    same = {r: same_stretch(at[r], at[50]) for r in (100, 250)}
    parts = {}
    for r in (100, 250):
        parts |= {f"at_{r}_m": same[r][0], f"points_apart_m_at_{r}": same[r][1], f"old_rule_at_{r}": shared(at[r]["spot"], at[50]["spot"])}
    # The two free choices of the rule: what share of its ways makes a stretch (0.8), and how much of it must agree (0.5).
    for s in (0.7, 0.9):
        pick = {r: at[r] | {"stretch": at[r]["others"][s]} for r in at}
        parts[f"stretch_{s}"] = min(same_stretch(pick[r], pick[50])[0] for r in (100, 250))
    for h in (0.3, 0.7):
        parts[f"overlap_{h}"] = min(same_stretch(at[r], at[50], h)[0] for r in (100, 250))
    value = min(n for n, _ in same.values())
    return dict(value=value, unit="of 20 gates found again", better="higher", n=20, baseline=by_luck(at[50], BOX), passed=value >= 15, parts=parts)
