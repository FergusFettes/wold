from wold.settings import NAMED


def test_sets_run_from_coarse_to_fine_and_an_axis_can_stand_apart():
    q, s, f = (NAMED[k] for k in ("quick", "standard", "full"))
    for axis, finer in {"cell_m": -1, "water_steps": 1, "peat_steps": 1, "every": -1, "block": -1}.items():
        a, b, c = (finer * getattr(x, axis) for x in (q, s, f))
        assert a <= b <= c, axis
    assert s.but(peat_steps=5).peat()["steps"]["detailed"] == 5 and s.but(peat_steps=5).water() == s.water()
    assert q.water()["level"] == "start" and s.water()["level"] == "mean"
