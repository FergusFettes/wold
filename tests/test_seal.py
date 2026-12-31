"""Peat and the mineral layer under it as two floors in a row (`Places.peat_pass`, `peat.bogs` with `seal`)."""

from dataclasses import replace

import numpy as np
import pytest

from wold.engine import Engine, Places
from wold.engine.core import STEPS, _full
from wold.engine.params import COVER_TEXTURE, DAYS
from wold.history import peat

FAR = 1e7  # m to a channel: nothing leaves sideways


def places(thick, upper=None, leak=0.2, far=FAR):
    n = len(thick)
    one = np.ones((n, 1))
    thick = np.asarray(thick, float)[:, None]
    p = Places([""] * n, ["lower_slope"], one, np.where(thick >= 0.1, np.maximum(thick, 0.3), 0.5), 100 * one, 0.5 * one, np.where(thick >= 0.1, COVER_TEXTURE["peat"], "loam"), bog=thick >= 0.1, plain_m=np.zeros(n),
               to_channel=np.full(n, far), slope=0 * one, perch=0.35 * one, perch_leak=np.broadcast_to(leak, n)[:, None] * one)
    return p if upper is None else replace(p, peat_m=thick, peat_pass=np.broadcast_to(upper, n)[:, None] * one)


def engine(p, steps=20, **kw):
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", steps=STEPS | {"detailed": steps, "simple": steps}, level="mean", **kw)
    return e


def dry(n):
    return {"tas": np.full((1, n, 12), 8.0), "pr": np.zeros((1, n, 12)), "pet": np.zeros((1, n, 12))}


def test_what_full_ground_lets_down_by_hand():
    # 0.4 m of peat at 1 mm a day is 400 days, 0.35 m at 0.2 is 1,750: 750 mm over 2,150 days. Over free rock the peat alone: 1 mm. Bare ground: the layer's own
    p = places([0.4, 0.4, 0.0], upper=[1.0, 1.0, 50.0], leak=[0.2, 1000.0, 0.2])
    e = engine(p)
    np.testing.assert_allclose(e._sink[..., 0].ravel(), [750 / 2150, 1.0, 0.2], rtol=1e-12)
    for k in ("soil", "subsoil"):
        e.state[k] = np.ascontiguousarray(e._holds(k)).copy()
    full = np.vectorize(_full)(e._base, e._held_yield, e._loose)[None]
    e.state["held"] = np.ascontiguousarray(full).copy()
    e.start = e.stored()
    e.year(dry(3))
    # a year without rain: the bare layer gives 0.2 a day; the deep head falls with the water, so peat gives less than its first rate
    gone = (full - e.state["held"]).ravel()
    assert gone[2] == pytest.approx(min(0.2 * 12 * DAYS, full.ravel()[2]), rel=1e-9)
    assert 350 / 2150 * 12 * DAYS < gone[0] < 750 / 2150 * 12 * DAYS
    assert np.abs(e.residual()).max() < 1e-7


@pytest.mark.parametrize("leak", [0.05, 1.0, 1000.0])
def test_water_is_kept(leak):
    e = engine(places([0.0, 0.05, 0.1, 0.4, 3.0], upper=peat.passes([0.0, 0.05, 0.1, 0.4, 3.0]), leak=leak, far=150.0))
    rng = np.random.default_rng(1)
    for _ in range(10):
        e.year({"tas": rng.uniform(-2, 15, (1, 5, 12)), "pr": rng.uniform(0, 300, (1, 5, 12)), "pet": rng.uniform(0, 100, (1, 5, 12))})
    assert np.abs(e.residual()).max() < 1e-7


def test_peat_that_passes_everything_over_a_layer_is_the_layer():
    a, b = engine(places([0.0] * 3, leak=[0.1, 1.0, 5.0], far=150.0)), engine(places([0.0] * 3, upper=1e15, leak=[0.1, 1.0, 5.0], far=150.0))
    w = dry(3) | {"pr": np.full((1, 3, 12), 150.0), "pet": np.full((1, 3, 12), 40.0)}
    for _ in range(3):
        a.year(w), b.year(w)
    np.testing.assert_allclose(a.state["held"], b.state["held"], atol=1e-9)


def test_resistance_grows_and_has_no_step():
    at = np.linspace(0, 5, 5001)
    days = 1000 * at / peat.passes(at)
    assert (np.diff(days) >= 0).all()
    assert np.abs(np.diff(np.log(peat.passes(at)))).max() < 0.04
    assert np.interp([0.2, 1.6], at, days) == pytest.approx([180, 10_000], rel=1e-6)
    assert peat.passes(0.0) == 33


def test_bogs_with_a_seal_keep_water_and_leave_shut_ground_nearly_alone():
    p = places([0.0] * 3, leak=[1e-3, 0.2, 1000.0], far=150.0)
    air = {"tas": np.tile(8 + 5 * np.sin(np.arange(12) / 2 - 2), (3, 1)), "pr": np.full((3, 12), 150.0), "pet": np.full((3, 12), 45.0)}
    kw = {"every": 500, "years": 3, "steps": STEPS | {"detailed": 10, "simple": 10}, "level": "mean"}
    was, _ = peat.bogs(p, lambda age: air, **kw)
    new, lost = peat.bogs(p, lambda age: air, seal=peat.SEAL, **kw)
    assert lost < 1e-7
    assert new[-1, 0, 0] == pytest.approx(was[-1, 0, 0], rel=0.15)
    assert new[-1, 0, 2] < 1e-4  # free ground with nothing on it holds no water


def test_seal_asks_for_its_layer():
    p = replace(places([0.0]), perch=None, perch_leak=None)
    with pytest.raises(ValueError, match="needs `perch`"):
        peat.bogs(p, lambda age: None, seal=peat.SEAL)
    with pytest.raises(ValueError, match="own pull"):
        engine(places([0.0], upper=1.0), spill_last=True)
