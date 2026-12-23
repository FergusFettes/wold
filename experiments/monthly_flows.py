"""Flow of each month on record, of the build and the test gauges, from the National River Flow Archive's open service.

uv run python experiments/monthly_flows.py

Written to data/raw/nrfa, which git ignores: the archive's terms do not let its flows be passed on, nor kept from the service for over 30 days.
Fetched on 2026-12-23: delete by 2027-01-22, or fetch again."""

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
    for part in ("build", "test"):
        ids = [r["id"] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == part]
        with ThreadPoolExecutor(2) as pool:
            rows = [x for got in pool.map(one, ids) for x in got]
        with (ROOT / f"data/raw/nrfa/monthly_{part}.csv").open("w", newline="") as f:
            csv.writer(f).writerows([("id", "month", "m3s"), *rows])
        print(part, len(ids), "gauges,", len(rows), "months")


if __name__ == "__main__":
    main()
