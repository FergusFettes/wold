"""Do the ways on the choke point map come from the land or from the method? One thing changed at a time, Strathspey and the Cairngorms, July, 100 m.

uv run python experiments/gates_doubts.py [case ...]     adds a line a case to out/gates_doubts.jsonl

Cases, each against `first`, the walker of the first map (8 directions, a red deer's climb, even ground):
  dirs16 dirs32          more directions
  steep                  a person's measured cost of height and steepness
  rough                  peat 1.5 times dearer than other ground
  valley                 places at the lowest dry spot of each square, not its middle
  new                    dirs32, steep and rough together
  new_valley             and places in valleys
  new_west new_margin    `new` with the box moved 10 km west; with 20 km of land around it, not 10
Written before the runs. The best gate, 34 % of ways at the Newtonmore end of the box, is a river crossing and not made by the edge: I expect it within 1 km
in new_west and new_margin, but with a share that falls by a third or more when the land around grows, as fewer pairs lie on both sides of it.
dirs16 and dirs32 take away the straight lines: steps along the eight old directions fall from all to under half; the top five gates stay, 8 to 12 of the rest.
steep does most: climb on the ways falls by 20 to 35 %, half the traffic runs on a third less ground, and the dearest gate costs 0.5 to 1.5 %, not 0.3.
rough moves little, under a tenth in any number. valley adds as much gathering as steep, as nobody has to go up to a start on a hill.

What came out (climb on the ways, m per km; share of land with half the traffic; share and cost of gate 1):
first 51, 1.4 %, 38 %, 0.31 % | dirs16 47, 1.7, 37, 0.29 | dirs32 45, 1.5, 37, 0.29 | steep 43, 1.1, 38, 0.37 | rough 52, 1.2, 38, 0.28 | valley 47, 1.3, 37, 0.31
new 38, 1.2, 38, 0.33 | new_valley 36, 1.0, 37, 0.28 | new_west 39, 1.3, 37, 0.30 | new_margin 34, 0.9, 35, 0.23
Right: gate 1 is a river crossing at one place in every case, so the edge does not make it. Steepness does most, and ways lie lower (472 to 440 m, land at 576).
Wrong: its share hardly falls with more land around (38 to 35 %, not a third); steep takes off 16 % of the climb, not 20 to 35, and all together 25 %; no gate
costs 0.5 %. That number is an average over all ways, most of which never come near. A way that uses a gate goes 1 to 3 % further when it is shut. 11 to 14 of
the gates of a case are also in the case it is set against. dirs32 still steps along the old directions 59 % of the time, not under half.

Gate 1 is the lowest place where the Spey can be waded, just above a join; below, depth times speed is 0.55 in July and the limit is an assumed 0.5. So two more
cases, new_timid (0.4 m, 0.3 m2/s) and new_bold (0.9 m, 1.0). Written before the runs: timid moves gate 1 upstream, out of the box or to its west edge, and leaves
over a tenth of pairs with no way; bold opens the Spey nearly to the north edge, gate 1 as we know it is gone, and the dearest gates become passes."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from gates_data import BOX, CLIMB, SPACING, STEEP, ground, lowest, same_stretch  # noqa: E402

from wold import gates  # noqa: E402
from wold.sources import Raw  # noqa: E402

RES, MONTH, OUT = 100, 6, Path("out/gates_doubts.jsonl")
FIRST = dict(climb=4.1, steep=0.0, directions=8, rough=False, valley=False, west=0, margin=10_000, wade=(0.6, 0.5))
MAN = dict(climb=CLIMB, steep=STEEP)
NEW = MAN | dict(directions=32, rough=True)
CASES = dict(first={}, dirs16=dict(directions=16), dirs32=dict(directions=32), steep=MAN, rough=dict(rough=True), valley=dict(valley=True), new=NEW,
             new_valley=NEW | dict(valley=True), new_west=NEW | dict(west=10_000), new_margin=NEW | dict(margin=20_000), new_timid=NEW | dict(wade=(0.4, 0.3)), new_bold=NEW | dict(wade=(0.9, 1.0)))


def main(names):
    raw = Raw.default(download=False)
    for name in names:
        k, t0 = FIRST | CASES[name], time.time()
        core = (BOX[0] - k["west"], BOX[1], BOX[2] - k["west"], BOX[3])
        box = (core[0] - k["margin"], core[1] - k["margin"], core[2] + k["margin"], core[3] + k["margin"])
        cost, z = ground(raw, box, RES, MONTH, rough=k["rough"], wade=k["wade"])
        p = lowest(cost, z, RES) if k["valley"] else gates.starts(cost, RES, (box[0], box[3]), SPACING)
        walk = {q: k[q] for q in ("climb", "steep", "directions")}
        t = gates.traffic(cost, RES, p, z=z, **walk)
        y, x = box[3] - (np.arange(z.shape[0]) + 0.5) * RES, box[0] + (np.arange(z.shape[1]) + 0.5) * RES
        inside = ((y > core[1]) & (y < core[3]))[:, None] & ((x > core[0]) & (x < core[2]))
        busy = np.sort(t[inside])[::-1]
        g = gates.gates(cost, RES, p, top=20, z=z, seen=t, within=inside, **walk)
        where = lambda rc: np.c_[box[0] + (rc[:, 1] + 0.5) * RES, box[3] - (rc[:, 0] + 0.5) * RES]  # noqa: E731, B023
        # what the ways do, from a few places: how much they climb, and how often they step along the eight old directions
        far_up, dist, old, steps = 0.0, 0.0, 0, 0
        for i in p[:: max(len(p) // 12, 1)]:
            _, back, _ = gates.spread(cost, RES, i, np.where(np.isfinite(z), z, 0), gates.gait(**walk), np.empty(0, np.int64))
            for v in p:
                while v >= 0 and back[v] >= 0:
                    u = back[v]
                    dr, dc = abs(v // z.shape[1] - u // z.shape[1]), abs(v % z.shape[1] - u % z.shape[1])
                    far_up, dist = far_up + abs(z.flat[v] - z.flat[u]), dist + RES * np.hypot(dr, dc)
                    old, steps, v = old + (min(dr, dc) == 0 or dr == dc), steps + 1, u
        out = dict(case=name, places=len(p), climb_m_per_km=far_up / dist * 1000, old_directions=old / steps, share_of_land_with_half_the_traffic=float((busy.cumsum() < busy.sum() / 2).mean()),
                   height_of_ways=float((t * np.nan_to_num(z))[inside].sum() / t[inside].sum()), height_of_land=float(np.nanmean(z[inside])),
                   gates=[dict(kind=q.kind, at=where(np.array([q.point]))[0].tolist(), share=q.share, extra=q.extra, lost=q.lost) for q in g],
                   stretch=[where(q.stretch).tolist() for q in g], seconds=time.time() - t0)
        OUT.parent.mkdir(exist_ok=True)
        with open(OUT, "a") as f:
            f.write(json.dumps(out) + "\n")
        print(name, f"{out['seconds']:.0f} s", flush=True)


def report():
    runs = {r["case"]: r for r in map(json.loads, open(OUT))}
    like = lambda r: {"stretch": [np.array(s) for s in r["stretch"]], "point": np.array([g["at"] for g in r["gates"]])}  # noqa: E731
    for name, r in runs.items():
        base = "new" if name.startswith("new_") else "first"
        n, away = same_stretch(like(r), like(runs[base])) if base in runs else (0, np.nan)
        g = r["gates"][0]
        print(f"{name:11s} climb {r['climb_m_per_km']:.0f} m/km, old directions {r['old_directions']:.0%}, half the traffic on {r['share_of_land_with_half_the_traffic']:.1%} of land, ways at {r['height_of_ways']:.0f} m "
              f"(land {r['height_of_land']:.0f}); gate 1 {g['kind']} {g['at'][0]:.0f},{g['at'][1]:.0f} share {g['share']:.0%} extra {g['extra']:.2%} lost {g['lost']:.1%}; {n} of {len(r['gates'])} gates as in {base}, {away:.0f} m apart")


if __name__ == "__main__":
    main(sys.argv[1:] or CASES)
    report()
