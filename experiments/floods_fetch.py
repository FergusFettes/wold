"""Deals the gauges that have a bankfull flow and open daily flows, by hydrometric area, and fetches the daily flows of the build and test ones (floods.yaml).

uv run python experiments/floods_fetch.py deal STATIONS GAUGES      STATIONS from the Environment Agency's Hydrology API; GAUGES landsim's nrfa_gauges.csv, for its areas
uv run python experiments/floods_fetch.py fetch

An area dealt for the river checks keeps its part; the rest are dealt here. Bankfull flows stay in data/raw/nrfa, which git ignores."""

import csv
import io
import json
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wold.cards import deal

ROOT = Path(__file__).parents[1]
LIST, TO = ROOT / "checks/data/flood_gauges.csv", ROOT / "data/raw/flows_ea"
API = "https://environment.data.gov.uk/hydrology/id/measures/{}/readings.csv?min-date=1990-10-01&max-date=2020-09-30&_limit=20000"


def main():
    if sys.argv[1] == "deal":
        full = {r["id"] for r in csv.DictReader(open(ROOT / "data/raw/nrfa/bankfull.csv")) if r["bankfull-flow"]}
        area = lambda i: str(int(i) // 1000)  # noqa: E731
        part = deal({area(r["id"]) for r in csv.DictReader(open(sys.argv[3])) if int(r["id"]) < 200_000}, "river gauges")
        at = {str(s["nrfaStationID"]): s for s in json.loads(Path(sys.argv[2]).read_text())["items"] if s.get("nrfaStationID")}
        at = {i: s for i, s in at.items() if i in full and any("-flow-m-86400-" in m["@id"] for m in s["measures"])}
        part |= deal({area(i) for i in at} - set(part), "floods")
        rows = [{"id": i, "easting": s["easting"], "northing": s["northing"], "part": part[area(i)],
                 "measure": next(m["@id"] for m in s["measures"] if "-flow-m-86400-" in m["@id"]).rsplit("/", 1)[1]} for i, s in sorted(at.items(), key=lambda v: int(v[0]))]
        with open(LIST, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return print(len(rows), Counter(r["part"] for r in rows), "areas", Counter(part[a] for a in {area(r["id"]) for r in rows}))
    TO.mkdir(parents=True, exist_ok=True)
    want = [r for r in csv.DictReader(open(LIST)) if r["part"] != "sealed" and not (TO / f"{r['id']}.csv").exists()]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(fetch, want))
    print("done", len(list(TO.glob("*.csv"))))


def fetch(r):
    for wait in (5, 30, 120, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(API.format(r["measure"]), headers={"User-Agent": "wold"}), timeout=90) as g:
                text = g.read().decode()
            break
        except OSError as e:
            if wait is None:
                return print("failed", r["id"], e, flush=True)
            time.sleep(wait)
    rows = [f"{q['date']},{float(q['value']):.4g}\n" for q in csv.DictReader(io.StringIO(text)) if q["value"] and q.get("quality") not in ("Suspect", "Missing")]
    (TO / f"{r['id']}.csv").write_text("".join(rows))


if __name__ == "__main__":
    main()
