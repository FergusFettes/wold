"""Mean flow by calendar month and year, of the build gauges only, from the National River Flow Archive's open service.

uv run python experiments/monthly_flows.py

Written to data/raw/nrfa, which git ignores: the archive's terms do not let its flows be passed on, nor kept from the service for over 30 days."""

import csv
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
URL = "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?format=json-object&data-type=gmf&station={}"


def one(gauge: str) -> list[tuple]:
    with urllib.request.urlopen(urllib.request.Request(URL.format(gauge), headers={"User-Agent": "wold"}), timeout=60) as r:
        s = json.load(r)["data-stream"]
    return [(gauge, t[:7], v) for t, v in zip(s[::2], s[1::2], strict=True) if v is not None]


def main() -> None:
    build = [r["id"] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"]
    with ThreadPoolExecutor(2) as pool:
        rows = [x for got in pool.map(one, build) for x in got]
    out = ROOT / "data/raw/nrfa/monthly_build.csv"
    with out.open("w", newline="") as f:
        csv.writer(f).writerows([("id", "month", "m3s"), *rows])
    print(len(build), "gauges,", len(rows), "months")


if __name__ == "__main__":
    main()
