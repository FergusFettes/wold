"""The sun with passing rain, and the wait below the roots, on Dutch wells never read (unread_wells.yaml). The register's places and dates and all maps are dutch-table's, read from its worktree, named by DUTCH.

uv run python experiments/unread_wells.py count     # unread building wells on free sand, by square, from places and dates. No level
uv run python experiments/unread_wells.py lists     # wells already read: does each of the three draws pass by itself?
uv run python experiments/unread_wells.py foot      # the wait that ground over a wet foot gives at these depths, by this measure
uv run python experiments/unread_wells.py which     # wells already read: is it a wait, or a soil that near water keeps moist?"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import deep_late as D

SPLIT = Path.home() / "worldtree/personal/swarm/projects/landscape"
OUT = D.ROOT / "out" / "unread-wells"
READ_KM = 1.0


def register():
    """Every unread building well on ground the measure calls free sand, with its shallowest whole screen, by dutch-table's own rules. Each id and square is looked up in the split and in the list of spent wells."""
    sys.path.insert(0, str(D.DUTCH / "experiments"))
    import dutch_table as t
    import dutch_table_get as g

    part = {r["square"]: r["part"] for r in csv.DictReader(open(SPLIT / "dutch-well-split.csv"))}
    spent = {r["bro_id"] for r in csv.DictReader(open(SPLIT / "dutch-wells-spent.csv"))}
    wells = g.building()
    on_square = lambda r: f"{int(float(r['x_rd']) // g.SIDE):02d}-{int(float(r['y_rd']) // g.SIDE):02d}"  # noqa: E731
    if bad := [w for w, r in wells.items() if part.get(r["square"]) != "build" or on_square(r) != r["square"]]:
        raise ValueError(f"not in a building square: {len(bad)}")
    where = dict(zip(wells, g.Soil().at([float(r["x_rd"]) for r in wells.values()], [float(r["y_rd"]) for r in wells.values()]), strict=True))
    records = defaultdict(lambda: defaultdict(list))
    for r in json.loads((g.OUT / "tubes.json").read_text()):
        ground = float(wells[r["well"]]["ground_m_nap"])
        if ground - r["top"] >= 0 and ground - r["bottom"] <= 5 and r["first"] and r["last"]:
            records[r["well"]][r["tube"], round(ground - r["top"], 2), round(ground - r["bottom"], 2)].append((r["first"][:10], r["last"][:10]))
    out = []
    for w, r in wells.items():
        kind, texture, soil = where[w]
        tubes = [k for k, spans in records[w].items() if g._winters(spans) >= 5]
        if kind != "not mapped" and kind not in t.CLAY and kind != "peaty" and tubes:
            tube = min(tubes, key=lambda k: (k[2], k[0]))
            out.append({"bro_id": w, "tube": tube[0], "square": r["square"], "x_rd": r["x_rd"], "y_rd": r["y_rd"], "ground_m_nap": r["ground_m_nap"], "screen_top_m": tube[1], "screen_bottom_m": tube[2], "ground": kind, "texture": texture, "soil": soil, "read": w in spent})
    at = {w: (float(r["x_rd"]), float(r["y_rd"])) for w, r in wells.items()}
    far = cKDTree([at[w] for w in sorted(spent)]).query([at[r["bro_id"]] for r in out])[0] / 1000
    for r, f in zip(out, far, strict=True):
        r["km"] = f
    return out, part, spent, wells


def count():
    rows, part, spent, wells = register()
    build = {q for q, p in part.items() if p == "build"}
    seen = {wells[w]["square"] for w in spent}
    new = [r for r in rows if not r["read"]]
    away = [r for r in new if r["km"] > READ_KM]
    print(f"building squares {len(build)}, with wells {len({r['square'] for r in wells.values()})}, read in {len(seen)}; wells {len(wells)}, read {len(spent)}")
    print(f"free sand with a whole shallow screen and five winters: {len(rows)}, unread {len(new)}, of them over {READ_KM:.0f} km from any read {len(away)}")
    for name, v in (("unread", new), ("unread and away", away)):
        c = Counter(r["square"] for r in v)
        print(f"{name}: {len(c)} squares, {sum(n >= 5 for n in c.values())} with 5 or more; never read: { {q: n for q, n in c.items() if q not in seen} }")
        print("   ", dict(sorted(c.items(), key=lambda k: -k[1])))
    print("km to the nearest read well, 5, 25, 50, 75, 95 %", np.percentile([r["km"] for r in new], [5, 25, 50, 75, 95]).round(2))
    cells = {(int(float(r["x_rd"]) // 5000), int(float(r["y_rd"]) // 5000)) for r in new}
    old = {(int(float(wells[w]["x_rd"]) // 5000), int(float(wells[w]["y_rd"]) // 5000)) for w in spent}
    print(f"5 km cells with unread wells {len(cells)}, of them with none read {len(cells - old)}, wells in those {sum((int(float(r['x_rd']) // 5000), int(float(r['y_rd']) // 5000)) in cells - old for r in new)}")


ARMS = ("now", "sun", "sun, passes")


def held():
    import early_soil as E

    rows = {a: E.rows_of(a) for a in ARMS}
    fit, turned = ({a: np.load(E.OUT / f"{k} {a}.npy") for a in ARMS} for k in ("fit", "turns"))
    depth, over, square, ids = (np.array([r[k] for r in rows["now"]]) for k in ("depth", "over", "square", "id"))
    return E, rows, fit, turned, D.groups(rows["now"])["Dutch sand"], depth, over, square, ids


def lists():
    E, _, fit, _, sand, depth, over, square, ids = held()
    judged, now = fit["sun, passes"], fit["now"]
    for n in D.LISTS:
        path = D.ROOT / "out/deep-late" / n
        mine = sand & np.isin(ids, [r["bro_id"] for r in csv.DictReader(open(path if path.exists() else D.DUTCH / "experiments" / n))])
        k, j = mine & (now[:, 2] >= D.FIT), mine & (judged[:, 2] >= D.FIT)
        delay, more = E.middle(judged[k, 0], square[k]), E.middle((judged - now)[k, 2], square[k])
        print(f"{n}: {k.sum()} wells, {len(set(square[k]))} squares; delay now {np.median(now[k, 0]):+.0f}, judged {D.show(delay)}; told more {more[0]:+.3f} ({more[1]:+.3f} to {more[2]:+.3f}); wait {D.show(D.slope(judged[j, 0], depth[j], over[j], square[j]))}")


def foot():
    """Dutch sand's own mean inflow by the judged arm, sent through ground of so many m under wold's 1 m soil, over a wet foot and by its own weight, then into a store; read as a well is read."""
    import slow_way_down as w

    _, rows, _, _, sand, *_ = held()
    q = np.mean([r["q"] for r, z in zip(rows["sun, passes"], sand, strict=True) if z], 0)
    days = w.by_day(q.reshape(-1, 12))
    print("nothing between", D.fitted(q, w.by_month(w.table(days)).ravel())[:2])
    for tex in ("sand", "loamy_sand", "sandy_loam"):
        for m in (0.5, 1.0, 1.5, 2.0, 4.0):
            print(f"{tex:10s} {m} m under the soil: " + "; ".join(f"{name} waits {(f := D.fitted(q, w.by_month(w.table(v)).ravel()))[0]:+.0f} d, memory {f[1]:.0f}" for name, v in (("over a wet foot", w.box(days, tex, m)), ("own weight", w.column(days, tex, m)))), flush=True)


def which():
    _, _, fit, turned, sand, depth, over, square, _ = held()
    for a in ("sun", "sun, passes"):
        k = sand & (fit[a][:, 2] >= D.FIT)
        base = np.column_stack([depth[k], over[k]])
        names = sorted(set(square[k]))
        inside = np.column_stack([base, *[(square[k] == q) * 1.0 for q in names]])
        print(f"{a}: {k.sum()} wells. Days a metre: delay {D.show(D.slope(fit[a][k, 0], depth[k], over[k], square[k]))}; inside squares alone {D.line(inside, fit[a][k, 0])[0]:+.1f}; memory given too {D.line(np.column_stack([np.ones(k.sum()), base, np.log(fit[a][k, 1])]), fit[a][k, 0])[1]:+.1f}")
        for i, name in enumerate(("highest", "lowest")):
            v = turned[a][:, i]
            print(f"   {name} water: {D.show(D.slope(v[k], depth[k], over[k], square[k]))};", ", ".join(f"{b} to {c} m {np.median(v[k & (depth >= b) & (depth < c)]):+.0f}" for b, c in ((-9, 0.75), (0.75, 1.25), (1.25, 2), (2, 5))))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]](*sys.argv[2:])
