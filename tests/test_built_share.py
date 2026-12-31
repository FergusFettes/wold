"""The cut on buildings, and the list of gauges below towns."""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import built_share as bs

ROOT = bs.ROOT


def test_the_cut_sorts_like_the_other_map():
    town = np.linspace(0, 0.4, 41)
    roof = 0.4 * town
    cut, wrong = bs.set_cut(roof, town)
    assert wrong == 0
    assert ((roof >= cut) == (town >= 0.10)).all()


def test_every_listed_gauge_is_a_gauge_of_its_part_and_none_is_sealed():
    part = {r["id"]: r["part"] for r in csv.DictReader((ROOT / "checks/data/river_gauges.csv").open())}
    rows = list(csv.DictReader(bs.LIST.open()))
    assert all(part[r["id"]] == r["part"] for r in rows)
    assert {r["part"] for r in rows} == {"build", "test"}
    assert sum(r["part"] == "build" for r in rows) == 195
