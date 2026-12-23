"""Deal the wells, and fetch monthly levels of the build and test ones (wells.yaml).

uv run python experiments/wells_fetch.py FOLDER deal|fetch      FOLDER holds stations.json from the Hydrology API"""

import csv
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from wold.cards import deal

HERE = Path(__file__).parents[1] / "checks" / "data"
API = "https://environment.data.gov.uk/hydrology/id/measures/{}/readings.csv?min-date=1991-01-01&max-date=2020-12-31&_limit=20000"


def dealt(folder: Path) -> list[dict]:
    at = [s for s in json.loads((folder / "stations.json").read_text())["items"] if s.get("datum", 0) > 0 and any("dipped" in m["@id"] for m in s["measures"])]
    square = lambda s: f"{int(s['easting'] // 10_000)}_{int(s['northing'] // 10_000)}"  # noqa: E731
    part = deal((square(s) for s in at), "wells")
    at.sort(key=lambda s: hashlib.sha256(s["notation"].encode()).digest())
    seen, out = {}, []
    for s in at:
        q = square(s)
        seen[q] = seen.get(q, 0) + 1
        if seen[q] <= 2:
            out.append({"id": s["notation"], "name": s["label"], "x": s["easting"], "y": s["northing"], "datum": s["datum"], "deep": s.get("boreholeDepth", ""),
                        "aquifer": s.get("aquifer", ""), "square": q, "part": part[q],
                        "measure": next(m["@id"] for m in s["measures"] if "dipped" in m["@id"]).rsplit("/", 1)[1]})
    return sorted(out, key=lambda r: r["id"])


def main(folder: Path, what: str):
    if what == "deal":
        rows = dealt(folder)
        with open(HERE / "wells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return print(len(rows), {p: sum(r["part"] == p for r in rows) for p in ("build", "test", "sealed")})
    to = folder / "levels"
    to.mkdir(exist_ok=True)
    for r in csv.DictReader(open(HERE / "wells.csv")):
        p = to / f"{r['id']}.csv"
        if r["part"] == "sealed" or p.exists():
            continue
        u = API.format(urllib.parse.quote(r["measure"]))
        for wait in (5, 30, 120, None):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "wold"}), timeout=60) as g:
                    text = g.read().decode()
                break
            except OSError as e:
                if wait is None:
                    raise
                print(r["id"], e, flush=True)
                time.sleep(wait)
        got = {}
        for q in csv.DictReader(io.StringIO(text)):
            if q["value"] and q.get("quality") not in ("Suspect", "Missing"):
                got.setdefault(q["date"][:7], []).append(float(q["value"]))
        p.write_text("".join(f"{k},{sum(v) / len(v):.3f}\n" for k, v in sorted(got.items())))
        time.sleep(0.3)
    print("done", len(list(to.iterdir())))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
