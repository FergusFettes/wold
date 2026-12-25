"""The share of sweet ground foretold at buried soils, and its marks when their soils are opened (acid_ground.yaml).

uv run python experiments/sweet_buried.py foretell STORE PLACES.csv OUT.csv   before anything of their soils is known. sweet_buried.csv
                                                                            holds the first 27 rows; places that come after go to sweet_buried_late.csv
uv run python experiments/sweet_buried.py score ONE.csv TWO.csv              two blind readers: id, sweet (0 to 1; empty or left out: not called), and if
                                                                            wished near, yes for a soil near the line. Rows of one place count as one"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

FIRST, LATE, KINDS = (Path(__file__).with_name(f"sweet_buried{v}.csv") for v in ("", "_late", "_ground"))
WITHIN, LEAST = 0.15, 15
NAMES = ["id", "place", "age", "age_sure", "frozen", "today"]
GROUND = (("granite", "granite"), ("devonian", "Devonian sandstone and slate"), ("till of old red|arran", "sandstone and its drift"), ("andesite", "andesite till"),
          ("silurian", "mudstone drift"), ("clay", "clay"), ("limestone", "limestone, and sand with it"), ("sand", "sand and gravel"))  # fmt: skip


def ground(rock: str) -> str:
    return next((name for words, name in GROUND if any(w in rock.lower() for w in words.split("|"))), "other")


def foretell(store: str, path: str, out: str) -> None:
    from sweet_ground import through_time

    assert not Path(out).exists(), f"{out} is there already; a forecast is not written over"
    rows = list(csv.DictReader(open(path)))
    ages = [(float(q["age_young"]) + float(q["age_old"])) / 2 for q in rows]
    got = through_time(store, [*ages, 0.0])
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


def foretold() -> list[dict]:
    kind = {q["id"]: q["ground"] for q in csv.DictReader(open(KINDS))}
    return [q | {"late": late, "ground": kind[q["id"]]} for p, late in ((FIRST, "no"), (LATE, "yes")) if p.exists() for q in csv.DictReader(open(p))]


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
    return near and sharper, (f"sweet {s.mean():.2f}, foretold {old.mean():.2f} by the frozen curve and {now.mean():.2f} by today's; within {WITHIN}: {'yes' if near else 'no'}; "
                              f"Brier {np.mean((old - s) ** 2):.3f} for {np.mean((now - s) ** 2):.3f}: {'better' if sharper else 'no better'}, in {better:.0%} of draws of places")  # fmt: skip


def read(path: str, known: set) -> dict:
    got = {q["id"]: q for q in csv.DictReader(open(path)) if q["sweet"].strip()}
    assert set(got) <= known, f"{path} names rows that were not foretold: {sorted(set(got) - known)}"
    assert all(0 <= float(q["sweet"]) <= 1 for q in got.values())
    return got


def score(one: str, two: str) -> None:
    told = foretold()
    a, b = (read(p, {q["id"] for q in told}) for p in (one, two))
    rows = []
    for q in told:
        v = [float(r[q["id"]]["sweet"]) for r in (a, b) if q["id"] in r]
        if len(v) == 2:
            line = any((r[q["id"]].get("near") or "").strip() == "yes" for r in (a, b))
            rows.append(q | {"leaning sweet": max(v), "leaning sour": min(v), "near": line})
    count = lambda v: len({q["place"] for q in v})  # noqa: E731
    print(f"{len(rows)} of {len(told)} rows called by both readers, {count(rows)} of {count(told)} places; the readers differ on {sum(q['leaning sweet'] != q['leaning sour'] for q in rows)} rows")
    sets = {"ALL PLACES": rows, "without the late ones": [q for q in rows if q["late"] == "no"], "ages that are sure": [q for q in rows if q["age_sure"] == "yes"], "without those near the line": [q for q in rows if not q["near"]]}
    for name, some in sets.items():
        if not some:
            print(f"{name}: none")
            continue
        got = {lean: marks(some, lean) for lean in ("leaning sweet", "leaning sour")}
        ways = {v[0] for v in got.values()}
        few = count(some) < LEAST
        print(f"{name}, {count(some)} places: " + ("under 15, a look and no verdict" if few else "not known" if len(ways) == 2 else "PASS" if ways == {True} else "FAIL"))
        for lean, (ok, text) in got.items():
            print(f"  {lean}: {'both marks met' if ok else 'not met'}; {text}")
    print("by ground, places: sweet leaning sweet and sour; foretold frozen, today's")
    for g in sorted({q["ground"] for q in rows}):
        v = places([q for q in rows if q["ground"] == g], "leaning sweet", "leaning sour", "frozen", "today")
        print(f"  {g}, {len(v)}: " + ", ".join(f"{x:.2f}" for x in v.mean(0)))


if __name__ == "__main__":
    {"foretell": foretell, "kinds": kinds, "score": score}[sys.argv[1]](*sys.argv[2:])
