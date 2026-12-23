import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parents[1] / "experiments"
sys.path.insert(0, str(HERE))
import past_ground  # noqa: E402

from wold.sources.ground import SUPERFICIAL  # noqa: E402

SHUT = ("soil_depth", "soil_depth[class]", "texture_first", "texture_coarsest", "clay_named", "site_fraction[class]", "height_over_stream[class]",
        "wetness[class]", "wetness_rescaled[class]", "base_status", "base_status[class]", "elevation", "open_water_fraction")  # fmt: skip


def test_history_cannot_open_what_it_should_arrive_at():
    f = past_ground.Before({k: np.zeros((2, 2)) for k in (*SHUT, "pr")})
    assert f["pr"].shape == (2, 2)
    for k in SHUT:
        for read in (f.__getitem__, f.get):
            with pytest.raises(KeyError, match="may not read"):
                read(k)


def test_what_was_laid_since_the_ice_is_off_the_map():
    f = past_ground.Before({"superficial_class": np.arange(len(SUPERFICIAL), dtype=float)[None]})
    kept = {SUPERFICIAL[i] for i in f["superficial_class"].ravel()}
    assert not kept & {"peat", "alluvium", "marine_estuarine"} and "till" in kept


def test_history_runs_take_their_ground_by_that_door():
    for script, functions in (("bog_start.py", ["places"]), ("bog_history.py", ["soils", "grow"])):
        text = (HERE / script).read_text()
        for name in functions:
            body = re.search(rf"^def {name}\(.*?(?=^\S|\Z)", text, re.S | re.M).group()
            assert "fetch(" not in body and "read(" not in body and "np.load(" not in body, f"{script}: {name} opens layers of its own"


def test_history_runs_open_no_soil_survey():
    """The soil map, the pits and the borings of LandIS show today's soil, clay washed down since the ice among it."""
    for script in ("past_ground.py", "bog_start.py", "bog_history.py", "bog_spread.py"):
        text = (HERE / script).read_text().lower()
        assert not [w for w in ("landis", "nationalsoilmap", "natmap", "auger", "nsisite", "nsiprofile", "nsifeatures", "soilseries", "horizon") if w in text], script
