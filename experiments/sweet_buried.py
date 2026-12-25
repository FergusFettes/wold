"""What the frozen curves foretell of buried soils, and their marks when those are opened (acid_ground.yaml). Two questions, never mixed: `ph`, is it at pH 5 or
over now; `names`, did its maker call it brown and not podzolic.

uv run python experiments/sweet_buried.py foretell ph|names STORE PLACES.csv [late]    before anything of their soils is known; a file there is not written over
uv run python experiments/sweet_buried.py score ph|names ONE.csv TWO.csv               two blind readers. id; share, 0 to 1, of sweet or of brown; why, where a row
                                                                                       is not called; near, yes for a soil near the line. Rows of one place count as one"""

import csv
import sys
from collections import defaultdict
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
    import brown_ground
    import sweet_ground

    out, curve = HERE / f"{FILES[what]}{'_late' * bool(late)}.csv", {"ph": sweet_ground, "names": brown_ground}[what].FROZEN
    assert not out.exists(), f"{out} is there already; a forecast is not written over"
    rows = list(csv.DictReader(open(path)))
    ages = [(float(q["age_young"]) + float(q["age_old"])) / 2 for q in rows]
    got = sweet_ground.through_time(store, [*ages, 0.0], curve)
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
    kind = {q["id"]: q["ground"] for q in csv.DictReader(open(KINDS))}
    return [q | {"late": late, "ground": kind[q["id"]]} for p, late in ((HERE / f"{FILES[what]}.csv", "no"), (HERE / f"{FILES[what]}_late.csv", "yes")) if p.exists() for q in csv.DictReader(open(p))]


def places(rows: list[dict], *names: str) -> np.ndarray:
    """The mean of each column over the rows of each place, (places, names)."""
    at = defaultdict(list)
    for q in rows:
        at[q["place"]].append([float(q[n]) for n in names])
    return np.array([np.mean(v, 0) for v in at.values()])


def marks(rows: list[dict], lean: str) -> tuple[bool, str]:
    s, old, now = places(rows, lean, "frozen", "today").T
    gain, rng = (now - s) ** 2 - (old - s) ** 2, np.random.default_rng(0)
    better = np.mean([gain[rng.integers(len(s), size=len(s))].mean() > 0 for _ in range(5000)])
    near, sharper = abs(s.mean() - old.mean()) <= WITHIN, gain.mean() > 0
    return near and sharper, (f"seen {s.mean():.2f}, foretold {old.mean():.2f} by the frozen curve and {now.mean():.2f} by today's; within {WITHIN}: {'yes' if near else 'no'}; "
                              f"Brier {np.mean((old - s) ** 2):.3f} for {np.mean((now - s) ** 2):.3f}: {'better' if sharper else 'no better'}, in {better:.0%} of draws of places")  # fmt: skip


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
    told = foretold(what)
    a, b = (read(p, {q["id"] for q in told}) for p in (one, two))
    rows = []
    for q in told:
        v = [float(r[q["id"]]["share"]) for r in (a, b) if q["id"] in r]
        if len(v) == 2:
            line = any((r[q["id"]].get("near") or "").strip() == "yes" for r in (a, b))
            rows.append(q | {"leaning high": max(v), "leaning low": min(v), "near": line})
    count = lambda v: len({q["place"] for q in v})  # noqa: E731
    print(f"{what}: {len(rows)} of {len(told)} rows called by both readers, {count(rows)} of {count(told)} places left; the readers part on {count([q for q in rows if q['leaning high'] != q['leaning low']])} places")
    sets = {"ALL PLACES": rows, "without the late ones": [q for q in rows if q["late"] == "no"], "ages that are sure": [q for q in rows if q["age_sure"] == "yes"], "without those near the line": [q for q in rows if not q["near"]]}
    for name, some in sets.items():
        if not some:
            print(f"{name}: none")
            continue
        got = {lean: marks(some, lean) for lean in ("leaning high", "leaning low")}
        ways = {v[0] for v in got.values()}
        few, apart = count(some) < LEAST, count([q for q in some if q["leaning high"] != q["leaning low"]]) > ODDS
        print(f"{name}, {count(some)} places: " + ("under 15, a look and no verdict" if few else "not known" if len(ways) == 2 or apart else "PASS" if ways == {True} else "FAIL"))
        for lean, (ok, text) in got.items():
            print(f"  {lean}: {'both marks met' if ok else 'not met'}; {text}")
    print("by ground, places: sweet leaning high and sour; foretold frozen, today's")
    for g in sorted({q["ground"] for q in rows}):
        v = places([q for q in rows if q["ground"] == g], "leaning high", "leaning low", "frozen", "today")
        print(f"  {g}, {len(v)}: " + ", ".join(f"{x:.2f}" for x in v.mean(0)))


if __name__ == "__main__":
    {"foretell": foretell, "kinds": kinds, "score": score}[sys.argv[1]](*sys.argv[2:])
