"""What the frozen curves foretell of buried soils, and their marks when those are opened (acid_ground.yaml). Two questions, never mixed: `ph`, is it at pH 5 or
over now; `names`, did its maker call it brown and not podzolic.

uv run python experiments/sweet_buried.py foretell ph|names STORE PLACES.csv [late]    before anything of their soils is known; a file there is not written over
uv run python experiments/sweet_buried.py score ph|names ONE.csv TWO.csv               two blind readers. id; share, 0 to 1, of sweet or of brown; why, where a row
                                                                                       is not called; near, yes for a soil near the line; stood, wood or open, empty where not told.
                                                                                       Each place against its own forecast, rows of one place as one. What the readers part on,
                                                                                       or was not told, is run both ways, and the outcome must be the same in all"""

import csv
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FILES, KINDS = {"ph": "sweet_buried", "names": "brown_buried"}, HERE / "sweet_buried_ground.csv"
WITHIN, LEAST, ODDS = 0.15, 15, 2  # ODDS: places the readers may part on
NAMES = ["id", "place", "age", "age_sure", "frozen", "today"]
GROUND = (("granite", "granite"), ("devonian", "Devonian sandstone and slate"), ("till of old red|arran", "sandstone and its drift"), ("andesite", "andesite till"),
          ("silurian", "mudstone drift"), ("clay", "clay"), ("limestone", "limestone, and sand with it"), ("sand", "sand and gravel"))  # fmt: skip


def ground(rock: str) -> str:
    return next((name for words, name in GROUND if any(w in rock.lower() for w in words.split("|"))), "other")


def foretell(what: str, store: str, path: str, late: str = "") -> None:
    """Two files: under wood, and on open ground."""
    import brown_ground
    import sweet_ground

    curve, rows = {"ph": sweet_ground, "names": brown_ground}[what].FROZEN, list(csv.DictReader(open(path)))
    ages = [(float(q["age_young"]) + float(q["age_old"])) / 2 for q in rows]
    for ground in ("", "_open"):
        out = HERE / f"{FILES[what]}{ground}{'_late' * bool(late)}.csv"
        if out.exists():
            print(f"{out.name} is there already; a forecast is not written over")
            continue
        got = sweet_ground.through_time(store, [*ages, 0.0], curve * [1, not ground, 1])
        with open(out, "w", newline="") as f:
            to = csv.writer(f, lineterminator="\n")
            to.writerow(NAMES)
            for i, (q, a) in enumerate(zip(rows, ages, strict=True)):
                at = 1229 - int(float(q["y"]) // 1000), int(float(q["x"]) // 1000)
                to.writerow([q["id"], q["one_place"] or q["id"], f"{a:.0f}", q["age_sure"], *(f"{got[k][at]:.3f}" for k in (i, -1))])


def kinds(*paths: str) -> None:
    """The ground of every place, from the librarian's lists: a place of several rows takes its first."""
    of = {}
    with open(KINDS, "w", newline="") as f:
        to = csv.writer(f, lineterminator="\n")
        to.writerow(["id", "ground"])
        for q in (q for p in paths for q in csv.DictReader(open(p))):
            to.writerow([q["id"], of.setdefault(q["one_place"] or q["id"], ground(q["rock"]))])


def foretold(what: str) -> list[dict]:
    """Every row, with both its forecasts: `frozen` and `today` under wood, and the same with ` open` on open ground."""
    kind, out = {q["id"]: q["ground"] for q in csv.DictReader(open(KINDS))}, []
    for end, late in (("", "no"), ("_late", "yes")):
        if (HERE / f"{FILES[what]}{end}.csv").exists():
            wood, bare = (list(csv.DictReader(open(HERE / f"{FILES[what]}{g}{end}.csv"))) for g in ("", "_open"))
            out += [q | {"late": late, "ground": kind[q["id"]], "frozen open": o["frozen"], "today open": o["today"]} for q, o in zip(wood, bare, strict=True)]
    return out


def places(rows: list[dict], *names: str) -> np.ndarray:
    """The mean of each column over the rows of each place, (places, names)."""
    at = defaultdict(list)
    for q in rows:
        at[q["place"]].append([float(q[n]) for n in names])
    return np.array([np.mean(v, 0) for v in at.values()])


def marks(rows: list[dict]) -> tuple[bool, np.ndarray]:
    s, old, now = places(rows, "seen", "told", "now").T
    gain = np.mean((now - s) ** 2) - np.mean((old - s) ** 2)
    return abs(s.mean() - old.mean()) <= WITHIN and gain > 0, np.array([s.mean(), old.mean(), now.mean(), gain])


def runs(rows: list[dict]) -> list[tuple[bool, np.ndarray]]:
    """The marks every way round: parted calls all high and all low, calls by one reader alone kept and left out, ground not told all wood and all open."""
    out = []
    for lean, alone, untold in product((max, min), (True, False), ("wood", "open")):
        some = [q for q in rows if alone or len(q["calls"]) == 2]
        if some:
            ends = ["" if (q["stood"] or untold) == "wood" else " open" for q in some]
            out.append(marks([q | {"seen": lean(q["calls"]), "told": q["frozen" + e], "now": q["today" + e]} for q, e in zip(some, ends, strict=True)]))
    return out


def read(path: str, known: set) -> dict:
    rows = {q["id"]: q for q in csv.DictReader(open(path))}
    if set(rows) != known:
        raise SystemExit(f"{path}: rows not foretold {sorted(set(rows) - known)}, rows left out {sorted(known - set(rows))}. Every row is named, with why where it is not called")
    got = {k: q for k, q in rows.items() if q["share"].strip()}
    if silent := [k for k, q in rows.items() if k not in got and not (q.get("why") or "").strip()]:
        raise SystemExit(f"{path}: no share and no why for {silent}")
    if out := [k for k, q in got.items() if not 0 <= float(q["share"]) <= 1]:
        raise SystemExit(f"{path}: a share outside 0 to 1 for {out}")
    print(f"{path}: {len(got)} of {len(rows)} rows called" + "".join(f"; {k} not, {q['why'].strip()}" for k, q in rows.items() if k not in got))
    return got


def score(what: str, one: str, two: str) -> None:
    told, rows = foretold(what), []
    a, b = (read(p, {q["id"] for q in told}) for p in (one, two))
    for q in told:
        if by := [r[q["id"]] for r in (a, b) if q["id"] in r]:
            stood = {(r.get("stood") or "").strip() for r in by}
            if odd := stood - {"", "wood", "open"}:
                raise SystemExit(f"row {q['id']}: what stood there is wood, open or empty, not {odd}")
            near = any((r.get("near") or "").strip() == "yes" for r in by)
            rows.append(q | {"calls": [float(r["share"]) for r in by], "near": near, "stood": stood.pop() if len(by) == 2 and len(stood) == 1 else ""})
    count = lambda v: len({q["place"] for q in v})  # noqa: E731
    odds = lambda v: count([q for q in v if len(q["calls"]) == 1 or len(set(q["calls"])) == 2])  # noqa: E731
    print(f"{what}: {count(rows)} of {count(told)} places left; the readers part on {odds(rows)}; stood under wood {count([q for q in rows if q['stood'] == 'wood'])}, "
          f"open {count([q for q in rows if q['stood'] == 'open'])}, not told or parted {count([q for q in rows if not q['stood']])}")  # fmt: skip
    sets = {"ALL PLACES": rows, "without the late ones": [q for q in rows if q["late"] == "no"], "ages that are sure": [q for q in rows if q["age_sure"] == "yes"], "without those near the line": [q for q in rows if not q["near"]]}
    for name, some in sets.items():
        got = runs(some)
        if not got:
            print(f"{name}: none")
            continue
        ways, v = {bool(ok) for ok, _ in got}, np.array([w for _, w in got])
        word = "too few places to say" if count(some) < LEAST else "not known" if len(ways) == 2 or odds(some) > ODDS else "both marks met" if ways == {True} else "not met"
        print(f"{name}, {count(some)} places. A look: {word}. Marks met in {sum(ok for ok, _ in got)} of {len(got)} ways round")
        lo, hi = v.min(0), v.max(0)
        print(f"  seen {lo[0]:.2f} to {hi[0]:.2f}; foretold {lo[1]:.2f} to {hi[1]:.2f} by the frozen curve, {lo[2]:.2f} to {hi[2]:.2f} by today's; Brier better than today's by {lo[3]:+.3f} to {hi[3]:+.3f}")
    print("by ground, places: seen at most and at least; foretold under wood, and on open ground")
    for g in sorted({q["ground"] for q in rows}):
        v = places([q | {"most": max(q["calls"]), "least": min(q["calls"])} for q in rows if q["ground"] == g], "most", "least", "frozen", "frozen open")
        print(f"  {g}, {len(v)}: " + ", ".join(f"{x:.2f}" for x in v.mean(0)))


if __name__ == "__main__":
    {"foretell": foretell, "kinds": kinds, "score": score}[sys.argv[1]](*sys.argv[2:])
