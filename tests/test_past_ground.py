import re
from pathlib import Path

import numpy as np
import pytest

from wold.engine import Places
from wold.history import guard
from wold.history.peat import bogs
from wold.sources.ground import SUPERFICIAL

HERE = Path(__file__).parents[1]

SHUT = ("soil_depth", "soil_depth[class]", "texture_first", "texture_coarsest", "clay_named", "site_fraction[class]", "height_over_stream[class]",
        "wetness[class]", "wetness_rescaled[class]", "base_status", "base_status[class]", "elevation", "open_water_fraction")  # fmt: skip


def test_history_cannot_open_what_it_should_arrive_at():
    f = guard.Before({k: np.zeros((2, 2)) for k in (*SHUT, "pr")})
    assert f["pr"].shape == (2, 2)
    for k in SHUT:
        for read in (f.__getitem__, f.get):
            with pytest.raises(KeyError, match="may not read"):
                read(k)


def test_what_was_laid_since_the_ice_is_off_the_map():
    f = guard.Before({"superficial_class": np.arange(len(SUPERFICIAL), dtype=float)[None]})
    kept = {SUPERFICIAL[i] for i in f["superficial_class"].ravel()}
    assert not kept & {"peat", "alluvium", "marine_estuarine"} and "till" in kept


def test_history_runs_take_their_ground_by_that_door():
    for script, functions in (("src/wold/history/start.py", ["places"]), ("src/wold/history/peat.py", ["bogs", "fens"]), ("experiments/bog_history.py", ["soils", "grow"])):
        text = (HERE / script).read_text()
        for name in functions:
            body = re.search(rf"^def {name}\(.*?(?=^\S|\Z)", text, re.S | re.M).group()
            assert "fetch(" not in body and "read(" not in body and "np.load(" not in body, f"{script}: {name} opens layers of its own"


def test_history_runs_open_no_soil_survey():
    """The soil map, the pits and the borings of LandIS show today's soil, clay washed down since the ice among it."""
    for script in (*(f"src/wold/history/{k}.py" for k in ("guard", "start", "climate", "peat")), "experiments/bog_start.py", "experiments/bog_history.py", "experiments/bog_spread.py"):
        text = (HERE / script).read_text().lower()
        assert not [w for w in ("landis", "nationalsoilmap", "natmap", "auger", "nsisite", "nsiprofile", "nsifeatures", "soilseries", "horizon") if w in text], script


def test_peat_grows_in_the_rain_and_not_in_the_dry():
    n = 3
    one = np.ones((n, 1))
    p = Places(["dry", "wet", "wet again"], ["lower_slope"], one, one * 0.5, one * 5.0, one * 0, np.full((n, 1), "clay"), bog=np.zeros(n, bool), to_channel=np.full(n, 200.0),
               slope=one * 0.02, tight=np.array([[False], [True], [True]]))
    k = {"tas": np.full((n, 12), 8.0), "pr": np.array([40.0, 150.0, 150.0])[:, None] * np.ones(12), "pet": np.full((n, 12), 45.0)}
    grown, lost = bogs(p, lambda age: k, every=1300, years=2)
    assert grown.shape[1:] == (1, n) and lost < 1e-6
    assert grown[-1, 0, 0] < 0.05 and grown[-1, 0, 1] > 0.5 and grown[-1, 0, 1] == grown[-1, 0, 2]
