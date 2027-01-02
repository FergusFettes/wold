import dataclasses
import json

import numpy as np

import wold
from wold.cut import cut, recut
from wold.history.climate import EVAPORATION
from wold.history.peat import RULES
from wold.settings import NAMED, PROFILES, code, mark, read, save


def test_sets_run_from_coarse_to_fine_and_an_axis_can_stand_apart():
    q, s, f = (NAMED[k] for k in ("quick", "standard", "full"))
    for axis, finer in {"cell_m": -1, "water_steps": 1, "peat_steps": 1, "every": -1, "block": -1}.items():
        a, b, c = (finer * getattr(x, axis) for x in (q, s, f))
        assert a <= b <= c, axis
    assert s.but(peat_steps=5).peat()["steps"]["detailed"] == 5 and s.but(peat_steps=5).water() == s.water()
    assert q.water()["level"] == "start" and s.water()["level"] == "mean"


def test_the_named_profiles_name_rules_that_are_there():
    assert set(PROFILES) == {"release", "integration", "integration_monthly_rot", "integration_storage", "integration_perched"}
    assert PROFILES["integration_perched"].perch_by_ground and PROFILES["integration_perched"].perched == 1.0
    assert PROFILES["release"].awc_structure is None
    assert PROFILES["integration_storage"].awc_structure == "moderate"
    assert not PROFILES["release"].monthly_rot and not PROFILES["integration"].monthly_rot
    monthly = PROFILES["integration_monthly_rot"]
    assert monthly.monthly_rot and not monthly.double_slope and monthly.evaporation == "sun"
    for p in PROFILES.values():
        assert p.evaporation in EVAPORATION and p.peat_rules in RULES
    assert PROFILES["release"].evaporation == "sun" and PROFILES["release"].perched is None  # the release default stays pinned
    assert PROFILES["integration"].evaporation == "sun" and PROFILES["integration"].perched is None and PROFILES["integration"].label.startswith("building")
    assert mark(PROFILES) == mark(dict(PROFILES))


def test_an_engine_is_the_same_from_its_settings():
    one = np.ones((2, 1))
    p = wold.Places(["a", "b"], ["lower_slope"], one, one * 0.6, one * 0.5, one * 0.2, np.full((2, 1), "loam"))
    e = wold.Engine(p, ["simple"], ["simple"], ["on"], fen=False, melt="forclim", level="mean")
    kept = json.loads(json.dumps(e.settings()))
    again = wold.Engine(p, **kept)
    assert again.settings() == e.settings() and kept["melt"] == "forclim" and kept["fen"] is False
    k = {"tas": np.full((1, 2, 12), 9.0), "pr": np.full((1, 2, 12), 60.0), "pet": np.full((1, 2, 12), 55.0)}
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(e.year(k).values(), again.year(k).values(), strict=True))
    unsaid = {f.name for f in dataclasses.fields(wold.Engine)} - kept.keys()
    assert unsaid == {"places", "net", "net_land"}


def test_a_mark_follows_the_content(tmp_path):
    a = np.arange(6.0)
    assert mark(a) == mark(a.copy()) != mark(a.astype("f4")) and mark(a) != mark(a.reshape(2, 3)) and mark([a, a]) != mark([a, a + 1])
    f, g = tmp_path / "f", tmp_path / "g"
    f.write_text("x"), g.write_text("x")
    assert mark(f) == mark(g)


def test_settings_are_kept_with_the_code_that_made_them(tmp_path):
    save(tmp_path / "s.json", {"how": {"seed": np.int64(3)}})
    assert read(tmp_path / "s.json") == {"wold": code(), "how": {"seed": 3}} and code()["version"]


def test_a_store_is_cut_again_by_what_it_says_of_itself(store, raw, tmp_path):
    root, m, _ = store
    new, odd = recut(root, tmp_path / "again", raw, scratch=tmp_path)
    assert odd == [] and new["call"] == m["call"]


def test_everything_a_cut_is_told_is_in_its_manifest(store):
    said = store[1].keys() | store[1]["call"].keys() | {"grid", "out", "raw", "overwrite", "scratch"}
    code_of = cut.__code__
    assert set(code_of.co_varnames[: code_of.co_argcount]) <= said

