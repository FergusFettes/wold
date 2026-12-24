"""Reads the cells about Britain of TraCE-21K-II, month by month for the last 12,050 years, through its makers' own time series page, one at a time (trace_climate.yaml).
uv run python experiments/trace2_fetch.py FOLDER     one file a cell and variable; a second run goes on where the first stopped

He & Clark 2022, doi 10.1038/s41558-022-01328-2. No licence is stated: for use on this machine only, nothing made from it leaves it."""

import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

PAGE = "http://ccrlab21.aos.wisc.edu/~fenghe/pub/timeseries/ts.pl"
LAT, LON = (50.10, 53.81, 57.52, 61.23), (-7.5, -3.75, 0.0, 3.75)  # the model's own cells
WHAT = {"LANDFRAC": "century", "TREFHT": "month", "PRECT": "month", "RELHUM.sfc": "month", "CLDTOT": "month", "WIND": "month"}

to, began = Path(sys.argv[1]), time.time()
to.mkdir(parents=True, exist_ok=True)
for name, step in WHAT.items():
    for la in LAT:
        for lo in LON:
            out = to / f"{name}_{la:.2f}_{lo:.2f}.npz"
            if out.exists():
                continue
            ask = urllib.request.Request(f"{PAGE}?var={name}&mode=point&lat={la}&lon={lo}&avg={step}&t0=-12.05&t1=0.05", headers={"User-Agent": "wold"})
            text = urllib.request.urlopen(ask, timeout=170).read().decode()
            head = [v for v in text.splitlines() if v.startswith("#")]
            if not head:
                raise SystemExit(f"{name} {la} {lo}: {text[:200]}")
            rows = np.array([v.split(",") for v in text.splitlines()[len(head) + 1:]], float)
            a, b = map(float, re.search(r"at lat ([-\d.]+), lon ([-\d.]+)", "\n".join(head)).groups())
            part = out.with_suffix(".part.npz")
            np.savez_compressed(part, rows=rows, head="\n".join(head), latitude=a, longitude=(b + 180) % 360 - 180)  # the page gives the nearest cell that has data
            part.rename(out)
            print(f"{name} asked {la} {lo}, given {a} {b}, {len(rows):,} rows, {time.time() - began:.0f} s", flush=True)
            time.sleep(1)
