"""Check 3.2 on made-up rivers: the months are those of the part asked for, whatever order Python gives a set."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MADE_UP = """
import pathlib
import tempfile
import types
import numpy as np
import c3_2_winter_summer as c

IDS = {"build": np.arange(1.0, 6), "test": np.arange(11.0, 18)}
YEAR = np.array([3.0, 2, 1, 1, 1, 0.5, 0.5, 0.5, 1, 1, 2, 3])
FLOW = np.stack([YEAR + 0.01 * i for i in range(20)])
c.network = lambda: types.SimpleNamespace(flow=FLOW)

def gauges(data, n, part):
    at = IDS[part].astype(int)
    seen = FLOW[at] * 1.1
    return {"id": IDS[part], "djf_q": seen[:, [11, 0, 1]].mean(1), "jja_q": seen[:, 5:8].mean(1)}, at, len(at)

def months(part, ids):
    return np.array([FLOW[int(i)] * 1.1 if i in IDS[part] else np.full(12, np.nan) for i in ids])

TOWNS = pathlib.Path(tempfile.mkdtemp()) / "below_towns.csv"
TOWNS.write_text("part,id,below_towns,dry\\nbuild,1,1,1\\nbuild,2,0,1\\nbuild,3,0,0\\nbuild,4,0,0\\nbuild,5,0,0\\n")
c.gauges, c.months = gauges, months
for part in ("build", "test"):
    r = c.run("full", types.SimpleNamespace(part=part, file=lambda name: TOWNS))
    assert r["n"] == len(IDS[part])
    assert abs(r["parts"]["each_month_out_by_share_of_mean"]) < 1e-9, part
    beside = r["parts"]["without_towns"]
    if part == "build":
        assert (beside["n"], beside["left_out"]) == (4, 1)
        assert (r["parts"]["under_800_mm"]["n"], r["parts"]["under_800_mm_without_towns"]["n"]) == (2, 1)
        assert "not_listed" not in beside
    else:
        assert beside == "no list for this part"
"""


@pytest.mark.parametrize("seed", ["0", "1"])  # a set of the two parts ends with test under the first, with build under the second
def test_months_are_those_of_the_part_asked_for(seed):
    got = subprocess.run([sys.executable, "-W", "ignore", "-c", MADE_UP], cwd=ROOT, env=os.environ | {"PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT / "checks")}, capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
