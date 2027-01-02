"""The water engine: balance, time step, batches, edits and weather."""

import itertools
from dataclasses import replace

import numpy as np
import pytest

from wold import grid
from wold.engine import (
    Engine,
    Places,
    Record,
    Weather,
    draw,
    flood_years,
    spells,
    swing,
)
from wold.engine import water as eq
from wold.engine.core import FEEDBACK, SOIL, STEPS, TABLE, _depth, _full, _shed
from wold.engine.flood import flood_months
from wold.engine.held import PERCH_DEPTH_M, PERCH_LEAKS, PERCH_MIDDLE, perch_shares
from wold.engine.params import NITROGEN_COVER, NITROGEN_ROCK, TEXTURES, VALUE, P
from wold.engine.site import (
    _peaty,
    hill_peat,
    named,
    nitrogen,
    parted,
    peat_depth,
    perched,
)
from wold.engine.stream import lag, under_plain
from wold.rivernet import Net, lots

PLACES = Places(
    ["dry", "wet", "fen"], ["water", "riverbank", "mid_slope", "steep"],
    np.array([[0, 0.1, 0.8, 0.1], [0, 0.05, 0.35, 0.6], [0, 1.0, 0, 0]]),
    np.array([[1.5, 1.5, 1.2, 0.6], [1.5, 1.5, 0.9, 0.3], [1.5, 1.5, 1.4, 0.5]]),
    np.array([[0, 1.2, 14, 40.0], [0, 0.8, 20, 60], [0, 0.4, 5, 9]]),
    np.array([[1, 0.3, 0.05, 0]] * 3),
    np.array([["silt_loam", "silt_loam", "loamy_sand", "clay"], ["silt_loam", "silt_loam", "sandy_loam", "loam"],
              ["silt_loam", "silt_loam", "sand", "clay"]]))
MONTH = np.arange(12)
TAS = np.stack([m - 7 * np.cos((MONTH - 0.5) / 6 * np.pi) for m in (10.0, 5.0, 10.0)])
PR = np.stack([np.full(12, v) for v in (50.0, 150.0, 46.0)])
PET = np.stack([np.maximum(55 - 45 * np.cos((MONTH - 0.3) / 6 * np.pi), 2) for _ in range(3)])
CASES = list(itertools.product(SOIL, TABLE, FEEDBACK))


def record(years=76, places=3):
    rng = np.random.default_rng(1)
    t = np.arange(years)[:, None, None]
    rain = rng.gamma(4, 1, (years, places, 12)) * (10 + 0.05 * t)
    return Record.of([{"years": 1950 + np.arange(years), "tas": 9 + 0.03 * t[:, 0] + rng.normal(0, 1.3, (years, 12)),
                       "pr": rain[:, j], "pet": 50 + rng.normal(0, 8, (years, 12))} for j in range(places)])


def weather(sequence, years=60):
    """One run a sequence; -1 is the average year."""
    picks = np.stack([draw(s, 76, years, 1) for s in range(3)])  # the bounds below are for these years
    return Weather(TAS, PR, PET, record(), picks, np.maximum(sequence, 0), ["off" if s < 0 else "simple" for s in sequence])


def run(cases, w, years, cover=None, **kw):
    e = Engine(PLACES, *zip(*cases, strict=True), **kw)
    out = []
    for y in range(years):
        if cover is not None:
            e.accept(cover[:, None, None] if np.ndim(cover) == 1 else cover)
        out.append(e.year(w.year(y)))
    return e, {k: np.stack([o[k] for o in out]) for k in ("index", "wetness")}


@pytest.mark.parametrize("cover", ["forest", "grass", "bare"])
def test_water_balance_closes_for_every_combination(cover):
    e, out = run(CASES, weather([i % 3 for i in range(len(CASES))]), 60, cover=np.linspace(0, 1, len(CASES)))
    assert np.abs(e.residual()).max() < 1e-7
    assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in out.values())
    assert min(e.state[k].min() for k in ("soil", "subsoil", "snow")) >= 0
    fixed = [c for c in CASES if c[2] == "off"]
    one, _ = run(fixed, weather([0] * len(fixed)), 5, cover=None)
    one.cover = cover
    one.year(weather([0] * len(fixed)).year(6))
    assert np.abs(one.residual()).max() < 1e-8


def test_a_run_gives_the_same_bits_alone_and_in_any_batch():
    seq = [i % 3 for i in range(len(CASES))]
    _, many = run(CASES, weather(seq), 30, cover=np.linspace(0, 1, len(CASES)))
    for i in (0, 5, 11):
        _, one = run([CASES[i]], weather([seq[i]]), 30, cover=np.linspace(0, 1, len(CASES))[i:i + 1])
        for k in one:
            assert np.array_equal(one[k][:, 0], many[k][:, i])
    _, again = run(CASES[::-1], weather(seq[::-1]), 30, cover=np.linspace(0, 1, len(CASES))[::-1])
    assert np.array_equal(again["index"][:, ::-1], many["index"])


# Largest change in one year's index when the step is halved: where the store holds a month's largest draw, and
# on thinner soil. The simple store steps by the month because ForClim's does, and this is what that costs. Real
# places can exceed it: 0.17 on 0.27 m of soil at Ingleborough. `fine` is the same store without that cost.
@pytest.mark.parametrize("level,deep,thin", [("simple", 0.06, 0.16), ("fine", 0.01, 0.01), ("detailed", 0.01, 0.01)])
def test_halving_the_time_step(level, deep, thin):
    cases = [(level, t, "off") for t in TABLE]
    a = run(cases, weather([0] * len(cases)), 40)[1]["index"]
    b = run(cases, weather([0] * len(cases)), 40, steps=STEPS | {level: 2 * STEPS[level]})[1]["index"]
    holds = VALUE["awc_mm_m"] * PLACES.soil_depth >= VALUE["supply_max_mm"]
    gap, land = np.abs(a - b), PLACES.area > 0
    assert gap[..., land & holds].max() < deep and gap[..., land & ~holds].max() < thin
    assert np.abs((a - b)[..., land].mean()) < 0.01


def test_an_edit_moves_water_and_the_books_still_close():
    w = weather([0] * 4)
    e = Engine(PLACES, ["simple", "detailed", "simple", "off"], ["simple", "simple", "off", "simple"], ["off"] * 4)
    for y in range(3):
        e.year(w.year(y))
    climate = {k: v[..., 6] for k, v in w.year(3).items()}
    e.month(**climate)
    before = e.stored()
    took = e.edit("soil", -30.0, "drained")
    e.edit("table", 25.0, "drain blocked")
    assert np.all(took <= 0) and (took[0] < 0).any() and not took[3].any()
    np.testing.assert_allclose(e.stored() - before, e.books[..., -1], atol=1e-9)
    e.month(**climate)
    assert np.abs(e.residual()).max() < 1e-8
    assert [x[:2] for x in e.log] == [("soil", "drained"), ("table", "drain blocked")]
    with pytest.raises(ValueError, match="unknown store"):
        e.edit("lake", 1.0, "")


def test_inputs_can_be_supplied_or_scaled_from_outside():
    w, case = weather([-1]), [("simple", "off", "off")]
    base = run(case, w, 3)[1]["index"]
    e = Engine(PLACES, *zip(*case, strict=True))
    e.scale["pr"], e.supply["wetness"] = 0.7, 0.9
    out = [e.year(w.year(y)) for y in range(3)]
    assert out[-1]["index"][0, 0, 2] < base[-1, 0, 0, 2]
    assert np.all(out[-1]["wetness"] == 0.9) and np.abs(e.residual()).max() < 1e-8


def test_weather_keeps_every_months_mean_and_shares_the_year():
    rec = record()
    for block in (1, 5):
        picks = draw(3, 76, 76 * 4, block)
        assert np.all(np.bincount(picks) == 4)
        w = Weather(TAS, PR, PET, rec, picks[None], np.zeros(4, int), ["simple", "off", "heat", "water"])
        drawn = [w.year(y) for y in range(76 * 4)]
        for k, mean in (("tas", TAS), ("pr", PR), ("pet", PET)):
            x = np.stack([d[k] for d in drawn])
            np.testing.assert_allclose(x[:, 0].mean(0), mean, rtol=1e-10)
            assert np.array_equal(x[:, 1], np.broadcast_to(mean, x[:, 1].shape)) and x[:, 0].std() > x[:, 1].std()
            assert np.array_equal(x[:, 2], x[:, 0 if k == "tas" else 1]) and np.array_equal(x[:, 3], x[:, 1 if k == "tas" else 0])
    assert np.array_equal(draw(3, 76, 50), draw(3, 76, 200)[:50])


def test_the_record_loses_its_trend():
    rec = record()
    t = np.arange(76) - 37.5
    for k in ("tas", "pr", "pet"):
        assert np.abs(np.tensordot(t, getattr(rec, k), 1) / (t @ t)).max() < 1e-3
    assert spells(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)).tolist() == [2, 1, 3]


def test_a_water_table_within_reach_meets_demand():
    e, out = run([("simple", "off", "off"), ("simple", "simple", "off")], weather([-1, -1]), 20)
    dry, fed = out["index"][-1]
    assert fed[0, 1] > dry[0, 1] + 0.02 and fed[0, 1] > 0.99
    assert abs(fed[0, 2] - dry[0, 2]) < 1e-3  # the table is 14 m down
    assert out["wetness"][-1, 1, 2, 1] > out["wetness"][-1, 1, 0, 1] > out["wetness"][-1, 1, 0, 2]


def test_the_river_holds_the_water_under_its_bank():
    e, out = run([("simple", t, "off") for t in TABLE[:3]], weather([-1] * 3), 20)
    bank, others, last = 1, 2, {k: v[-1] for k, v in out.items()}
    assert np.all(last["index"][2][:, bank] > 0.99) and np.all(last["index"][0][[0, 2], bank] < 0.99)
    np.testing.assert_allclose(last["wetness"][2][:, bank], VALUE["root_beta"] ** (100 * PLACES.height[:, bank]))
    assert np.all(last["wetness"][1][1, bank] > last["wetness"][2][1, bank])  # rain lifts the shared level above the river
    assert abs(last["index"][1][0, others] - last["index"][2][0, others]) < 0.01
    assert np.abs(e.residual()).max() < 1e-8


@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_a_flood_fills_the_soil_no_faster_than_it_drinks_and_the_books_close(level):
    p = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"], base=np.array([[0, 0, 1.2, 0]] * 3), held_yield=np.full((3, 4), 0.1), seep_days=np.full((3, 4), np.inf))
    e = Engine(p, [level], ["simple"], ["off"], cover="grass", fen=False, held_floodplain=False)
    for m in (5, 6, 7):
        e.month(TAS[None, :, m], PR[None, :, m] * 0.2, PET[None, :, m])
    was = {k: e.state[k].copy() for k in ("soil", "subsoil", "held")}
    lacked = e.cap - was["soil"] - was["subsoil"]
    little = e.soak(np.array([[0.1, 0.0, 0.1]]))
    assert little[0, 0, 2] == pytest.approx(0.1 * e._hyd[0, 2, 0]) and little[0, 1].max() == 0
    assert little[..., [0, 3]].max() == 0  # neither open water nor the hillside
    much = little + e.soak(np.full((1, 3), 30.0))
    np.testing.assert_allclose(much[0, :2, 2], lacked[0, :2, 2] + 120 - was["held"][0, :2, 2])  # soil, then 1.2 m of ground at a yield of 0.1
    np.testing.assert_allclose(much[0, :2, 1], lacked[0, :2, 1])
    np.testing.assert_allclose(e.residual(), 0, atol=1e-9)


@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_an_open_floor_goes_to_the_level_below_both_ways_and_a_shut_one_stays(level):
    def run(head, through, months=24):
        p = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"], base=np.array([[0, 0, 1.2, 0]] * 3), held_yield=np.full((3, 4), 0.1), seep_days=np.full((3, 4), np.inf), through=np.array([[0, 0, through, 0]] * 3))
        e = Engine(p, [level], ["simple"], ["off"], cover="grass", fen=False, held_floodplain=False)
        for m in range(months):
            f = e.month(TAS[None, :, m % 12], PR[None, :, m % 12], PET[None, :, m % 12], head=head)
        np.testing.assert_allclose(e.residual(), 0, atol=1e-9)
        return f["deep"][0, :2, 2]

    shut = run(np.inf, 200.0)
    np.testing.assert_array_equal(shut, run(0.5, 0.0))
    np.testing.assert_allclose(run(0.5, 2000.0), 0.5, atol=0.04)
    assert (run(0.1, 200.0) < 0.2).all() and (run(1.1, 200.0) > 0.9).all()  # up, and down


@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_upward_floor_lifts_dry_ground_without_draining_wet_ground(level):
    def run(head, pr_scale, upward_floor, months=24):
        p = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"], base=np.array([[0, 0, 1.2, 0]] * 3), held_yield=np.full((3, 4), 0.1), seep_days=np.full((3, 4), np.inf), through=np.array([[0, 0, 200.0, 0]] * 3))
        e = Engine(p, [level], ["simple"], ["off"], cover="grass", fen=False, held_floodplain=False, upward_floor=upward_floor)
        for m in range(months):
            f = e.month(TAS[None, :, m % 12], PR[None, :, m % 12] * pr_scale, PET[None, :, m % 12], head=head)
        np.testing.assert_allclose(e.residual(), 0, atol=1e-9)
        return f["deep"][0, :2, 2]

    # Dry climate with a shallow head below: upward floor lifts water just like the two-way floor.
    up_dry = run(0.3, 0.1, True)
    two_dry = run(0.3, 0.1, False)
    np.testing.assert_allclose(up_dry, 0.3, atol=0.06)
    np.testing.assert_allclose(up_dry, two_dry, atol=0.06)
    # Wet climate with a deep head below: two-way drains down toward head, upward floor holds rainwater near the surface.
    assert (run(1.1, 3.0, False) > 0.9).all()
    assert (run(1.1, 3.0, True) < 0.1).all()
    # Head deeper than the floor: two-way empties held water, upward floor keeps it.
    assert (run(2.0, 3.0, True) < 0.1).all()


def test_ground_water_under_the_plain_follows_the_river_late():
    q = np.tile(1 + 0.8 * np.cos(np.arange(12) / 6 * np.pi), (4, 1, 1))
    now, late = under_plain(q, [0.5], 0.0)[-1, 0], under_plain(q, [0.5], 60.0)[-1, 0]
    np.testing.assert_allclose(now[3], 0.5 * (5**0.4 - 1), rtol=1e-6)
    assert now.argmin() == 0 and late.argmin() in (1, 2) and np.ptp(late) < np.ptp(now)
    assert under_plain(np.r_[q, 200 * q[:1]], [0.5], 0.0).min() == 0  # the ground water does not stand over the plain
    np.testing.assert_allclose(lag(250.0), 4 * 0.2 * 250**2 / (np.pi**2 * 300))


def test_flood_days_by_month_keep_the_mean_the_dry_winter_and_the_great_flood():
    q = np.random.default_rng(3).gamma(2.0, 20.0, (300, 2, 12)) * (1 + 0.6 * np.cos(MONTH / 6 * np.pi))
    d = flood_months(q)
    np.testing.assert_allclose(d.sum(-1).mean(0), 1)
    np.testing.assert_allclose(d[..., [0, 1, 2, 9, 10, 11]].sum(-1).mean(0), 0.89)
    winter = lambda v: v[:-1, :, 9:].sum(-1) + v[1:, :, :3].sum(-1)  # noqa: E731
    f = winter(q) ** VALUE["flood_power"]
    np.testing.assert_allclose(winter(d) / winter(d).mean(0), f / f.mean(0), rtol=0.02)  # a winter is October to March, not cut at New Year
    year = winter(d) / 0.89
    assert np.quantile(year, 0.1) < 0.3 and year.max() > 4
    assert flood_months(np.zeros((2, 1, 12))).sum() == pytest.approx(2)


def test_a_limited_stream_lends_what_it_carries_to_the_land_it_reaches():
    p, w = replace(PLACES, near=np.ones(3)), weather([-1] * 4)
    with_share = Engine(replace(PLACES, near=np.array([[1.0] * 3, [0.0] * 3])), ["simple"] * 2, ["limited"] * 2, ["off"] * 2)
    e = Engine(p, ["simple"] * 4, ["river", "limited", "limited", "limited"], ["off"] * 4)
    lent = np.zeros((4, 3))
    for y in range(20):
        c = w.year(y)
        for m in range(12):
            flow = np.array([np.inf, np.inf, 2.0, 0.0])[:, None]
            before = e.books[..., 3].copy()
            e.month(*(c[k][..., m] for k in ("tas", "pr", "pet")), flow=np.broadcast_to(flow, (4, 3)))
            now = np.maximum(before - e.books[..., 3], 0)
            assert np.all(now[2] <= 2.0 + 1e-9) and np.all(now[3] == 0)
            lent += now
    assert np.abs(e.residual()).max() < 1e-8
    np.testing.assert_allclose(e.state["table"][0], e.state["table"][1])  # with nothing to limit, the river as it was
    assert lent[0].max() > lent[2].max() > 0
    with_share.state["table"][:] = -50.0
    with_share.month(*(np.zeros((2, 3)) for _ in range(3)))
    assert np.all(with_share.state["table"][0] > -50.0) and np.all(with_share.state["table"][1] == -50.0)  # the share is each run's own


def test_a_floor_holds_water_up_until_the_ground_is_full():
    held = replace(PLACES, base=np.where(PLACES.area > 0, 1.0, 0.0), held_yield=np.full((3, 4), 0.1), seep_days=np.full((3, 4), 1e6))
    w = weather([-1] * 3)
    for soil in ("simple", "detailed"):
        a, b = (Engine(p, [soil] * 3, ["simple"] * 3, ["off"] * 3) for p in (PLACES, held))
        for y in range(20):
            before, now = a.year(w.year(y)), b.year(w.year(y))
        assert np.abs(b.residual()).max() < 1e-8 and b.state["held"].min() >= 0 and b.state["held"].max() <= 100 + 1e-9
        assert np.all(now["wetness"][:, 1, 2:] > before["wetness"][:, 1, 2:])  # the wet place's slopes now stand in water


def test_loose_peat_stores_more_and_sheds_water_fast_only_near_the_surface():
    deep, sy = 1.5, 0.1
    full = _full(deep, sy, 200.0)
    z = np.linspace(0, deep, 400)
    by_yield = np.trapezoid(np.interp(z, [0, VALUE["loose_m"]], [VALUE["loose_yield"], sy]), z)
    assert full == pytest.approx(1000 * by_yield, rel=1e-3) and _full(deep, sy, 0.0) == pytest.approx(150)
    held = np.linspace(0, full, 50)
    depth = np.array([_depth(x, deep, sy, 200.0) for x in held])
    assert depth[0] == pytest.approx(deep) and depth[-1] == pytest.approx(0, abs=1e-9) and np.all(np.diff(depth) < 0)
    on = np.where(PLACES.area > 0, 1.0, 0.0)
    floor = replace(PLACES, base=on * deep, held_yield=np.full((3, 4), sy), seep_days=np.full((3, 4), 1e9))
    peat = replace(floor, loose=on * 200.0)
    drop = []
    for p in (floor, peat):
        e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
        e.state["held"][0] = np.where(on > 0, _full(deep, sy, 0.0 if p.loose is None else 200.0), 0)
        e.start = e.stored()
        e.month(np.full((1, 3), 10.0), np.zeros((1, 3)), np.zeros((1, 3)))
        assert np.abs(e.residual()).max() < 1e-8
        drop.append(e.water_depth(e.state["held"][0])[1, 2])
    assert drop[0] == pytest.approx(0, abs=1e-3) and 0.03 < drop[1] < 0.3


def test_bog_moss_evaporates_less_over_a_deep_table():
    on = np.where(PLACES.area > 0, 1.0, 0.0)
    floor = replace(PLACES, base=on, held_yield=np.full((3, 4), 0.1), seep_days=np.full((3, 4), 1e9))
    dry, same = [], []
    for p in (floor, replace(floor, moss=on > 0)):
        for start, out in ((0.0, dry), (100.0, same)):
            e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass")
            e.state["held"][0] = on * start
            out.append(e.month(np.full((1, 3), 10.0), np.full((1, 3), 5.0), np.full((1, 3), 10.0))["want"][0, 1, 2])
    assert dry[1] == pytest.approx(VALUE["moss_dry"] * dry[0]) and same[1] == pytest.approx(same[0])
    with pytest.raises(ValueError, match="need a floor"):
        Engine(replace(PLACES, moss=on > 0), ["simple"], ["simple"], ["off"])


def test_open_bog_holds_its_water_and_nothing_else_changes():
    p = replace(PLACES, bog=np.array([False, True, False]), to_channel=np.array([np.nan, 300.0, np.nan]))
    w = weather([-1])

    def after(places, table="river", canopy="off", **how):
        e = Engine(places, ["detailed"], [table], [canopy], **how)
        for y in range(5):
            out = e.year(w.year(y))
        assert np.abs(e.residual()).max() < 1e-8
        return e, out["wetness"][0]

    (e, new), (_, old) = after(p, cover="grass"), after(PLACES, cover="grass")
    assert e.boggy.any(1).tolist() == [False, True, False]
    assert new[1, 2] > old[1, 2] and np.array_equal(new[[0, 2]], old[[0, 2]])
    np.testing.assert_allclose(e.cap[1], 1000 * VALUE["bog_held"] * PLACES.soil_depth[1])
    for how in ({"cover": "grass", "bog": False}, {"cover": "forest"}, {"cover": "grass", "canopy": "on"}, {"cover": "grass", "table": "off"}):
        assert not after(p, **how)[0].boggy.any()
        plain = {k: v for k, v in how.items() if k != "bog"}
        assert np.array_equal(after(p, **how)[1], after(PLACES, **plain)[1])
    with pytest.raises(ValueError, match="to_channel"):
        Engine(replace(p, to_channel=None), ["detailed"], ["river"], ["off"], cover="grass")


def test_the_years_water_depth_is_by_month_and_explains_the_wetness():
    e = Engine(PLACES, ["detailed"] * 2, ["river", "off"], ["off"] * 2)
    w = weather([-1, -1])
    for y in range(5):
        out = e.year(w.year(y), keep=True)
    deep, there = out["water_depth"], PLACES.area > 0
    assert deep.shape == (2, *PLACES.area.shape, 12)
    assert np.isnan(deep[1]).all() and np.isnan(deep[0][~there]).all() and (deep[0][there] >= 0).all()
    wet = out["months"]["wet"][0][there]
    assert (wet >= 0.966 ** (100 * deep[0][there]) - 1e-9).all()  # the mean of a curve that bends up lies on or above it


def test_a_fen_holds_water_under_trees_and_is_fed_no_more_than_the_stream_carries():
    plain = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"])
    p = replace(plain, fen=np.array([True, False, False]))
    w = weather([-1])

    def after(places, table="limited", flow=np.inf, **how):
        e = Engine(places, ["detailed"], [table], ["off"], **{"fen": True} | how)
        for y in range(5):
            out = e.year(w.year(y) | {"flow": np.full((1, 3, 12), flow)})
        assert np.abs(e.residual()).max() < 1e-8
        return e, out["wetness"][0]

    (e, fed), (_, dry) = after(p, fen_supply_mm=20.0), after(plain)
    assert np.argwhere(e.fenny).tolist() == [[0, 2]]
    assert fed[0, 2] > dry[0, 2] and np.array_equal(fed[1:], dry[1:])
    wet = [after(p, fen_supply_mm=mm, flow=flow)[1][0, 2] for mm, flow in ((20.0, np.inf), (0.0, np.inf), (20.0, 0.0))]
    assert wet[0] > wet[1] == wet[2]
    for how in ({"fen": False}, {"table": "off"}):
        assert not after(p, **how)[0].fenny.any()
        assert np.array_equal(after(p, **how)[1], after(plain, **{k: v for k, v in how.items() if k != "fen"})[1])


def test_nitrogen_follows_the_ground():
    p = replace(PLACES, bog=np.array([False, True, False]))
    n = nitrogen(p, ["none_mapped", "peat", "till"], ["sandstone", "chalk", "chalk"])
    assert n.shape == (*p.area.shape, 3) and (np.diff(n) > 0).all()
    slope, bank = p.habitats.index("mid_slope"), p.habitats.index("riverbank")
    assert n[:, slope, 1].tolist() == [60, 10, 80] and n[:, bank, 1].tolist() == [120, 10, 120]
    from wold.sources.ground import (  # every class a map can hold is placed, or is unknown by intent
        BEDROCK,
        SUPERFICIAL,
    )
    assert set(NITROGEN_ROCK) <= set(BEDROCK) and set(NITROGEN_COVER) <= set(SUPERFICIAL)


def test_a_river_that_rises_wets_its_bank():
    w, e = weather([-1] * 2), Engine(PLACES, ["simple"] * 2, ["river"] * 2, ["off"] * 2)
    stage = np.zeros((2, 3, 12))
    stage[1] = 0.3
    out = e.year(w.year(0) | {"stage": stage})
    assert np.all(out["wetness"][1, :, 1] > out["wetness"][0, :, 1])
    np.testing.assert_allclose(out["wetness"][1, :2, 1], VALUE["root_beta"] ** (100 * (PLACES.height[:2, 1] - 0.3)))
    assert np.abs(e.residual()).max() < 1e-8


def test_grass_between_crowns_uses_the_water_bare_ground_leaves():
    cases = [("simple", "off", c) for c in ("off", "bare", "on")]
    _, out = run(cases, weather([0] * 3), 40, cover=np.full(3, 0.4))
    closed, bare, grass = out["index"][5:, :, 0, 2].mean(0)
    assert closed < grass < bare
    full = run(cases, weather([0] * 3), 10, cover=np.ones(3))[1]["index"]
    assert np.array_equal(full[:, 0], full[:, 1]) and np.array_equal(full[:, 0], full[:, 2])


def test_rise_falls_with_depth_and_is_exact_for_gardners_soil():
    hb, lam, ks, _ = TEXTURES["loam"]
    rates = [eq.rise_max(z, ks, hb, lam) for z in (0.5, 1, 2, 4)]
    assert ks > rates[0] > rates[1] > rates[2] > rates[3]
    q, n = rates[2], 2 + 3 * lam
    h = np.geomspace(1e-6, 1e6, 400_001)
    with np.errstate(over="ignore"):
        height = np.trapezoid(1 / (1 + q / ks * (1 + (h / hb) ** n)), h)
    assert height == pytest.approx(2.0, rel=0.02)


def test_every_number_has_a_source():
    assert all(len(v) == 2 and v[1] for v in P.values()) and VALUE["recession_days"] == 45


def test_the_simple_store_is_forclims():
    water = pytest.importorskip("weald.processes.water", reason="weald is not installed")
    if not hasattr(water, "forclim_bucket"):
        pytest.skip("this weald has no ForClim bucket")
    e = Engine(PLACES, ["simple"], ["off"], ["off"], steps={"simple": 1})  # Match weald’s monthly bucket.
    w = weather([-1])
    for y in range(2):
        out = e.year(w.year(y))
    cap = VALUE["awc_mm_m"] * PLACES.soil_depth
    two = [np.stack([a, a], -2)[:, None] for a in (PR, PET, TAS)]
    theirs = water.forclim_bucket(*two, cap)
    ok = PLACES.area > 0
    np.testing.assert_allclose(out["index"][0][ok], theirs[ok], rtol=1e-12)


@pytest.mark.parametrize("cover", ["off", "on", "bare"])
def test_each_layer_balances(cover):
    """Rain = caught by leaves + drawn from the top + passed down + change in the top layer; and so for the layer below."""
    e, w = Engine(PLACES, ["detailed"], ["off"], [cover]), weather([0])
    on = PLACES.area > 0
    for y in range(3):
        c, before = w.year(y), {k: v.copy() for k, v in e.state.items()}
        m = {k: v.sum(-1)[0][on] for k, v in e.year(c, keep=True)["months"].items() if k not in ("wet", *before)}
        rain = np.broadcast_to(c["pr"].sum(-1)[0][:, None], on.shape)[on]
        grown = {k: (e.state[k] - before[k])[0][on] for k in ("soil", "subsoil", "snow")}
        np.testing.assert_allclose(rain, m["caught"] + m["drawn_top"] + m["passed"] + grown["soil"] + grown["snow"], atol=1e-8)
        np.testing.assert_allclose(m["passed"], m["evap"] - m["drawn_top"] + m["recharge"] + grown["subsoil"], atol=1e-8)


def test_the_daily_maximum_comes_from_the_same_years():
    base = record()
    rng = np.random.default_rng(3)
    rec = replace(base, tmax=base.tas + 0.1 * rng.standard_normal(base.tas.shape))
    picks = draw(0, 76, 60)[None]
    w = Weather(TAS, PR, PET, rec, picks, np.zeros(3, int), ["simple", "off", "water"], tmax=TAS + 4)
    y = w.year(5)
    np.testing.assert_allclose(y["tmax"][0], TAS + 4 + rec.tmax[picks[0, 5]])
    np.testing.assert_array_equal(y["tmax"][1:], np.stack([TAS + 4] * 2))
    with pytest.raises(ValueError, match="tmax"):
        Weather(TAS, PR, PET, base, picks, np.zeros(1, int), ["simple"], tmax=TAS)


def test_a_table_by_rock_swings_further_in_tighter_rock():
    one = np.ones((3, 1))
    p = Places(list("abc"), ["mid_slope"], one, one, 50 * one, 0 * one, np.full((3, 1), "silt_loam"), rock=["chalk", "sandstone", "gneiss_migmatite"])
    make = lambda rock_table: Engine(p, ["fine"], ["simple"], ["off"], cover="grass", rock_table=rock_table)  # noqa: E731
    soil, rock = make(False), make(True)
    for m in range(24):
        for e in (soil, rock):
            e.month(np.full((1, 3), 8.0), np.full((1, 3), 140.0 if m % 12 < 6 else 20.0), np.full((1, 3), 40.0))
    level = lambda e: e.state["table"][0] / 1000 / e._yield  # noqa: E731
    assert level(rock)[0] > level(rock)[1] > level(soil)[1]
    assert level(rock)[2] == pytest.approx(level(soil)[2])  # no wells in this rock: unchanged
    with pytest.raises(ValueError, match="rock"):
        Engine(replace(p, rock=None), ["fine"], ["simple"], ["off"], rock_table=True)


def test_a_sloped_water_table_pins_to_the_stream_and_conserves_water():
    area = np.array([[0.25, 0.25, 0.50], [0.25, 0.25, 0.50]])
    height = np.array([[1.0, 5.0, 30.0], [1.0, 5.0, 30.0]])
    soil = np.full((2, 3), 1.0)
    p = Places(["chalk", "sand"], ["valley_floor", "lower_slope", "upper_slope"], area, soil, height, np.zeros((2, 3)), np.full((2, 3), "silt_loam"), rock=["chalk", "sandstone"])
    flat = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", rock_table=True, table_shape="flat")
    sloped = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", rock_table=True, table_shape="sloped")
    assert sloped.settings()["table_shape"] == "sloped" and Engine(p, **sloped.settings()).settings() == sloped.settings()
    for m in range(36):
        pr = np.full((1, 2), 130.0 if m % 12 in (10, 11, 0, 1, 2) else 25.0)
        f_out = flat.month(np.full((1, 2), 9.0), pr, np.full((1, 2), 55.0))
        s_out = sloped.month(np.full((1, 2), 9.0), pr, np.full((1, 2), 55.0))
    assert np.abs(flat.residual()).max() < 1e-8 and np.abs(sloped.residual()).max() < 1e-8
    # Low ground stays drier under a sloped table (no flat groundwater tower drowning the valley floor); high ground has the mound.
    assert s_out["deep"][0, 0, 0] > f_out["deep"][0, 0, 0]
    assert s_out["deep"][0, 0, 2] < f_out["deep"][0, 0, 2]
    # Exact volumetric consistency: area-weighted mean of habitat table levels equals store / (1000 * sy).
    levels = sloped.table_level(height, sloped.state["table"][0][:, None])
    np.testing.assert_allclose((area * levels).sum(1), sloped.state["table"][0] / (1000 * sloped._yield), rtol=1e-12)
    np.testing.assert_allclose(sloped.table_level(height)[0], levels, rtol=1e-12)
    # Two runs and two places (runs == places) still broadcast specific yield along places, not runs.
    two = Engine(p, ["detailed", "detailed"], ["simple", "simple"], ["off", "off"], cover="grass", rock_table=True, table_shape="sloped")
    two.edit("table", np.array([[100.0, 200.0], [300.0, 400.0]]), "set")
    np.testing.assert_allclose((area * two.table_level(height)).sum(-1), two.state["table"] / (1000 * two._yield[None, :]), rtol=1e-12)
    # Full store saturates every habitat at once: table_level(height, _top) == height.
    np.testing.assert_allclose(sloped.table_level(height, sloped._top[:, None]), height, rtol=1e-12)
    # Tidal sea floor holds low ground no lower than sea level and does not amplify flat sea level onto hills.
    tidal = replace(p, sea=np.array([2.0, np.nan]))
    t_eng = Engine(tidal, ["detailed"], ["river"], ["off"], cover="grass", rock_table=True, table_shape="sloped")
    t_eng.edit("table", np.array([[t_eng._sea[0], 0.0]]), "set at sea")
    t_out = t_eng.month(np.full((1, 2), 9.0), np.full((1, 2), 0.0), np.full((1, 2), 40.0))
    assert t_out["deep"][0, 0, 0] == pytest.approx(0.0) and t_out["deep"][0, 0, 2] == pytest.approx(28.0)
    # `table_level` lays the table as the engine does: from the sea up, 2 m under the hill as under the plain, not 3.6.
    np.testing.assert_allclose(height[0] - t_eng.table_level(height)[0, 0], [-1.0, 3.0, 28.0])
    for level in ("simple", "river", "limited"):
        for shape in ("flat", "sloped"):
            both = Engine(tidal, ["detailed"], [level], ["off"], cover="grass", rock_table=True, table_shape=shape, steps={"off": 1, "simple": 1, "fine": 1, "detailed": 1})
            both.edit("table", np.array([[2.0 * both._sea[0], 0.6 * both._top[1]]]), "set over the sea")
            level_then = both.table_level(height)[0]
            np.testing.assert_allclose((area * level_then).sum(-1), both.state["table"][0] / (1000 * both._yield), rtol=1e-12)
            np.testing.assert_allclose(both.table_level(height, both.state["table"][0]), level_then, rtol=1e-12)
            seen = both.month(np.full((1, 2), 9.0), np.full((1, 2), 0.0), np.full((1, 2), 40.0))["deep"][0]  # one step a month: the depth it started with
            np.testing.assert_allclose(seen, np.maximum(height - level_then, 0.0), atol=1e-12)
    # Each run may stand on its own ground and at its own level: the store given is read as the run named.
    mixed = Engine(tidal, ["detailed", "detailed"], ["simple", "river"], ["off", "off"], cover="grass", rock_table=True, table_shape="sloped")
    own = np.stack([height, 2 * height])
    mixed.reshape(height=own)
    mixed.edit("table", np.full((2, 2), 200.0), "set")
    for run in range(2):
        np.testing.assert_allclose(mixed.table_level(own[run], mixed.state["table"][run], run=run), mixed.table_level(own)[run], rtol=1e-12)
    # Reshape updates the mound weights cleanly.
    sloped.reshape(height=np.array([[2.0, 2.0, 2.0], [1.0, 5.0, 30.0]]))
    np.testing.assert_allclose(sloped._mound[0], 1.0)
    with pytest.raises(ValueError, match="table shape"):
        Engine(p, ["detailed"], ["simple"], ["off"], table_shape="steep")


def test_wet_winters_bring_the_floods():
    f = flood_years([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    assert f[0] == pytest.approx([0.3, 0.3, 2.4]) and f.mean(1) == pytest.approx([1, 1])  # no river: the same every year


def test_topsoil_takes_the_coarse_end_where_it_is_wet():
    assert named("clay_loam", "sandy_loam", 1200.0) == "sandy_loam" and named("clay_loam", "sandy_loam", 600.0) == "clay_loam"
    assert named("unknown", "unknown", 1200.0) is None  # the lookup by cover and rock then stands


def test_snow_melts_at_the_measured_rate_and_a_little_in_the_frost():
    a_month = 30.5
    assert eq.thaw(12.0, 0.0) == pytest.approx(3.51 * 12 * a_month, rel=1e-3) and eq.thaw(12.0, 1.0) == pytest.approx((3.51 - 1.6) * 12 * a_month, rel=1e-3)
    assert 0 < eq.thaw(-3.0, 0.0) < eq.thaw(0.0, 0.0) == pytest.approx(3.51 * a_month * VALUE["day_spread"] / np.sqrt(2 * np.pi))
    assert eq.thaw(1.0, 0.7, "forclim") == pytest.approx(0.5 * 2 * a_month) and np.isinf(eq.thaw(5.5, 0.0, "forclim"))
    with pytest.raises(ValueError, match="melt rule"):
        eq.thaw(1.0, 0.0, "fast")


def test_hill_peat_comes_in_by_degrees_and_stays_off_the_river_and_the_steep():
    assert list(hill_peat([700.0, 1000.0, 1300.0, 1300.0, 1300.0], [5.0, 5.0, 5.0, 12.0, 20.0])) == pytest.approx([0, 0.5, 1, 0.5, 0])
    habitats, area, wet = ["riverbank", "valley_floor", "upper_slope", "steep"], np.array([0.1, 0.3, 0.4, 0.2]), np.array([0.9, 0.5, 0.1, 0.0])
    peat = [list(_peaty(s, area, wet, habitats)) for s in (0.0, 0.2, 0.6)]
    assert peat == [[False] * 4, [False, True, False, False], [False, True, True, False]]


def test_bog_on_some_habitats_matches_bog_on_the_whole_place_there():
    far = replace(PLACES, bog=np.ones(3, bool), to_channel=np.full(3, 200.0))
    whole = Engine(far, ["detailed"], ["simple"], ["off"], cover="grass")
    same = Engine(replace(far, bog=np.ones(PLACES.area.shape, bool)), ["detailed"], ["simple"], ["off"], cover="grass")
    some = np.zeros(PLACES.area.shape, bool)
    some[:, -1] = True
    part = Engine(replace(far, bog=some), ["detailed"], ["simple"], ["off"], cover="grass")
    for e in (whole, same, part):
        for m in range(12):
            e.month(TAS[None, :, m], PR[None, :, m], PET[None, :, m])
        assert np.abs(e.residual()).max() < 1e-8
    np.testing.assert_array_equal(whole.state["held"], same.state["held"])
    assert (part.boggy == some).all() and not part.state["held"][..., :-1].any()


def test_a_held_floodplain_is_wetter_there_and_closes_its_books():
    h = int(np.argmax(PLACES.height.max(0)))  # ground well over its stream
    places = replace(PLACES, habitats=["floodplain" if i == h else k for i, k in enumerate(PLACES.habitats)])
    free, kept = (Engine(places, ["detailed"], ["simple"], ["off"], held_floodplain=v) for v in (False, True))
    out = [[e.year(w.year(y))["water_depth"] for y in range(5)][-1] for e in (free, kept) for w in [weather([0], 5)]]
    on = PLACES.area[:, h] > 0
    assert (out[1][0, on, h].mean(-1) < out[0][0, on, h].mean(-1)).all()
    assert np.abs(kept.residual()).max() < 1e-8 and not kept.silty[:, [i for i in range(len(PLACES.habitats)) if i != h]].any()


def test_a_wider_swing_of_rain_keeps_every_months_mean():
    rec = record()
    wide = swing(rec)
    np.testing.assert_allclose(wide.pr.mean(0), rec.pr.mean(0), rtol=1e-12)
    assert (wide.pr >= 0).all() and 1.15 < wide.pr[:, 0, 3:9].mean(1).std() / rec.pr[:, 0, 3:9].mean(1).std() < 1.3
    assert wide.tas is rec.tas and np.allclose(swing(rec, (1, 1)).pr, rec.pr)


def test_peat_is_deepest_by_the_sea_and_thin_off_the_mapped_bogs():
    np.testing.assert_array_equal(peat_depth([2.0, 400.0, 400.0], [False, True, False]), [1.6, 0.65, 0.2])


def test_the_streams_of_a_square_are_read_off_the_national_lines(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import shapely

    from wold.engine import stream
    from wold.sources import ground

    # Two rivers from north to south, 50 m wide, at 500 m and 3,500 m from the west edge of a box of 2 by 4 km; the first was dug by people.
    west, north, down = 400_000, 300_000, np.arange(-20, 60)
    row = (stream.NORTH - north) // 50 + down
    cell = np.concatenate([row * stream.ACROSS + west // 50 + 10, row * stream.ACROSS + west // 50 + 70])
    flow = np.repeat([[5.0], [0.002]], len(down), 0) * np.ones(12)
    np.savez(tmp_path / "lines.npz", cell=cell, flow=flow)
    dug = shapely.LineString([(west + 525, north + 900), (west + 525, north - 2900)])
    monkeypatch.setattr(ground, "_links", lambda raw, bounds: (np.array([dug]), np.array([True])))
    land = np.ones((10, 10, 12))
    monkeypatch.setattr(stream, "load_manifest", lambda *a: {"bounds": [0, 0, 1, 1]})
    monkeypatch.setattr(stream, "fetch", lambda *a: SimpleNamespace(fields={"tas": 9 * land, "pr": 80 * land, "pet": 45 * land, "pet_sun": 45 * land, "land_fraction": land[..., 0]}))
    years = np.arange(1990, 1996)
    record = Record(years, *(np.ones((len(years), 1, 12)) * v for v in (9.0, 80.0, 45.0)))
    record.pr[2] *= 0.3  # a dry year

    def cut(res, rows, columns):
        n, one = len(rows), np.ones((len(rows), 1))
        p = Places([str(i) for i in range(n)], ["lower_slope"], one, one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"))
        return stream.limits(p, [west, north - 2000, west + 4000, north], res, rows, columns, record, tmp_path / "lines.npz", tmp_path, None, tmp_path / "kept")

    s = cut(1000, [0, 0, 1], [0, 3, 3])
    assert s.flow.shape == (len(years) + 1, 3, 12)
    assert s.near[0] < 1e-6 < s.near[1]  # the dug channel feeds nothing; the other its own cell
    np.testing.assert_allclose(s.flow[:-1, s.index[1]].sum(-1).mean(), 0.002 * grid.YEAR_S / 1000, rtol=1e-3)
    assert s.flow[2].sum() < 0.6 * s.flow[1].sum()
    fine = cut(100, np.repeat(np.arange(10), 10), 30 + np.tile(np.arange(10), 10))
    assert set(fine.index) == {0} and fine.flow.shape[1] == 1  # a hundred small cells share one stream
    assert fine.near.mean() == pytest.approx(s.near[1], rel=1e-3)
    again = cut(1000, [0, 0, 1], [0, 3, 3])
    np.testing.assert_array_equal(again.near, s.near)


def test_ground_by_the_sea_drains_no_lower_than_the_sea():
    one, dry = np.ones((3, 1)), {"tas": np.full((2, 3, 12), 18.0), "pr": np.zeros((2, 3, 12)), "pet": np.full((2, 3, 12), 90.0), "flow": np.zeros((2, 3, 12))}
    p = Places(["shore", "inland", "sunk"], ["floodplain"], one, 1.5 * one, 2 * one, 0 * one, np.full((3, 1), "silt_loam"),
               near=np.zeros(3), sea=np.array([-0.7, np.nan, 5.0]))
    deep = {}
    for floor in (False, True):
        e = Engine(p, ["simple", "simple"], ["limited", "off"], ["grass", "grass"], sea_floor=floor)
        for _ in range(6):
            o = e.year(dry)
        deep[floor] = o["water_depth"][0, :, 0, -1]
        np.testing.assert_allclose(e.residual(), 0, atol=1e-6)
    assert (deep[False] > 2.75).all()
    assert deep[True][0] == pytest.approx(2.7, abs=0.02)  # 2 m over the stream, which stands 0.7 m over the sea
    assert deep[True][1] == deep[False][1]
    assert deep[True][2] == pytest.approx(0, abs=0.02)  # under the sea: full to the top, and no higher


def _levels(runs=3):
    return ["detailed", "simple", "fine"][:runs], ["limited", "simple", "river"][:runs], ["off"] * runs


def _run(e, years=2):
    n = (e.runs, len(PLACES.names), 12)
    c = {"tas": np.broadcast_to(8 - 6 * np.cos(np.arange(12) / 6 * np.pi), n), "pr": np.full(n, 80.0), "pet": np.full(n, 45.0), "flow": np.full(n, 20.0)}
    return [e.year(c) for _ in range(years)][-1]


def test_ground_given_again_changes_nothing():
    a, b = Engine(PLACES, *_levels()), Engine(PLACES, *_levels())
    _run(a), _run(b)
    b.reshape(soil_depth=PLACES.soil_depth, height=PLACES.height)
    one, two = _run(a), _run(b)
    for k in one:
        np.testing.assert_array_equal(one[k], two[k])


def test_each_run_can_have_its_own_ground():
    """Every run on its own ground gives what it gives alone on that ground."""
    e = Engine(PLACES, *_levels())
    thin = np.stack([PLACES.soil_depth * k for k in (1.0, 0.5, 0.8)])
    e.reshape(soil_depth=thin)
    out = _run(e)
    for r in range(3):
        alone = Engine(replace(PLACES, soil_depth=thin[r]), *([v[r]] for v in _levels()))
        for k, v in _run(alone).items():
            np.testing.assert_allclose(out[k][r], v[0], rtol=1e-12, atol=1e-12)
    assert e.cap.shape == (3, *PLACES.area.shape) and np.abs(e.residual()).max() < 1e-8


def test_changing_the_ground_loses_no_water():
    e = Engine(PLACES, *_levels())
    _run(e)
    area = PLACES.area[:, ::-1] / PLACES.area.sum(1, keepdims=True)
    for change in ({"soil_depth": PLACES.soil_depth * 0.3}, {"height": PLACES.height * 0.1}, {"area": area}, {"soil_depth": PLACES.soil_depth * 2}):
        e.reshape(**change)
        assert np.abs(e.residual()).max() < 1e-8
        assert (e.state["soil"] <= e.cap + 1e-9).all() and (e.state["table"] <= e._top + 1e-9).all()
        _run(e, 1)
        assert np.abs(e.residual()).max() < 1e-8
    with pytest.raises(ValueError, match="unknown ground"):
        e.reshape(depth=1.0)


@pytest.mark.parametrize("far", [75.0, 150.0, 300.0])
@pytest.mark.parametrize("bog", [False, True])
def test_flat_mound_drains_over_the_whole_stream_to_divide_strip(far, bog):
    from wold.physics.hillslope import Hillslope

    p = replace(PLACES, soil_depth=np.full(PLACES.area.shape, 0.5), to_channel=np.full(3, far),
                bog=np.full(3, bog), tight=np.full(PLACES.area.shape, not bog))
    e = Engine(p, *_levels(1), cover="grass")
    k, sy = (VALUE["bog_k"], VALUE["bog_yield"]) if bog else TEXTURES["loam"][2:]
    hill = Hillslope(2 * far, k / 1000, 0.5, sy)
    assert e._seep[1, 3] == pytest.approx(1 / hill.late_rate)


@pytest.mark.parametrize("far", [75.0, 150.0, 300.0])
def test_initial_loss_from_full_loose_peat(far):
    sy, base, days = VALUE["bog_yield"], 0.5, 1e-5
    full = _full(base, sy, far)
    loss = _shed(full, days, base, sy, far, 0.0)
    wave = np.pi / (2 * (2 * far))
    assert loss / days == pytest.approx(1000 * 10**VALUE["loose_flow"] * base * wave**2, rel=1e-3)


def test_a_slope_drains_a_bog_and_flat_ground_is_as_it_was():
    p = replace(PLACES, bog=np.array([False, True, False]), to_channel=np.full(3, 200.0))
    how = dict(cover="grass")
    out = {}
    for s in (None, 0.0, 0.1):
        e = Engine(p if s is None else replace(p, slope=np.full(PLACES.area.shape, s)), *_levels(), **how)
        out[s] = _run(e)["water_depth"][:, 1, 2].mean(-1)
        assert np.abs(e.residual()).max() < 1e-7
    np.testing.assert_array_equal(out[None], out[0.0])
    assert (out[0.1] > out[0.0]).all()


def test_soil_over_full_ground_holds_water_and_a_slope_lets_it_go():
    tight = np.array([[False, False, True, False]] * 3)
    level = {}
    for name, how in (("open", {}), ("flat", {"tight": tight}), ("steep", {"tight": tight, "slope": np.full(PLACES.area.shape, 0.3)})):
        e = Engine(replace(PLACES, to_channel=np.full(3, 30.0), **how), *_levels(), cover="grass")
        level[name] = _run(e)["water_depth"][0, 1, 2].mean()
        assert np.abs(e.residual()).max() < 1e-7
    assert level["flat"] < level["steep"] < level["open"]


def test_ground_can_become_a_bog_and_stop_being_one():
    p = replace(PLACES, to_channel=np.full(3, 200.0), bog=np.zeros(3, bool))
    e = Engine(p, *_levels(), cover="grass")
    assert not e.boggy.any()
    on = np.zeros((3, *PLACES.area.shape), bool)
    on[1, 1, 2] = True
    e.reshape(bog=on)
    assert np.argwhere(e.boggy).tolist() == [[1, 1, 2]]
    _run(e)
    e.reshape(bog=np.zeros(3, bool))
    assert not e.boggy.any() and np.abs(e.residual()).max() < 1e-7


def test_a_tight_layer_holds_winter_water_over_a_dry_rock_and_a_leaky_one_does_not():
    p = replace(PLACES, to_channel=np.full(3, 200.0), slope=np.full(PLACES.area.shape, 0.05))
    level = {}
    for leak in (0.04, 200.0):
        q = parted(p, [(np.array([0.5, 0.5, 0.5]), 0.3, leak)])
        assert q.area.sum(1) == pytest.approx(1) and len(q.habitats) == 8 and (q.area[:, 5] == 0).all()
        e = Engine(q, *_levels(), cover="grass")
        out = _run(e)["water_depth"][0]
        level[leak] = out[1, 6].min()
        assert np.abs(e.residual()).max() < 1e-7
        assert out[1, 2].min() > 1 and np.isfinite(out[1, 6]).all()
    assert level[0.04] < 0.3 and level[200.0] > 1


def test_no_tight_ground_changes_nothing():
    p = replace(PLACES, to_channel=np.full(3, 200.0))
    a, b = (_run(Engine(q, *_levels(), cover="grass")) for q in (p, parted(p, [(np.zeros(3), 0.3, 0.04)])))
    np.testing.assert_allclose(b["water_depth"][:, :, :4], a["water_depth"], atol=1e-12)


def test_tight_ground_must_say_how_it_leaks():
    with pytest.raises(ValueError, match="perch_leak"):
        Engine(replace(PLACES, perch=np.full(PLACES.area.shape, 0.3)), *_levels(), cover="grass")
    with pytest.raises(ValueError, match="shares"):
        parted(PLACES, [(np.full(3, 0.6), 0.3, 1.0), (np.full(3, 0.6), 0.3, 1.0)])


def test_the_leak_over_a_layer_is_a_spread_that_a_slope_shifts():
    flat, steep = (perch_shares(np.tan(np.radians(d))) for d in (0, 20))
    assert flat == pytest.approx([0.232, 0.536, 0.218], abs=0.01) and flat.sum() < 1  # what is left drains freely
    assert steep[0] < flat[0] and steep.sum() < flat.sum() and perch_shares(0.0, PERCH_MIDDLE[2])[0] < flat[0] < perch_shares(0.0, PERCH_MIDDLE[0])[0]
    two = perch_shares(np.zeros(2))
    assert two.shape == (len(PERCH_LEAKS), 2) and (two >= 0).all()


def test_hill_soil_can_stand_on_a_layer_by_its_slope():
    p = replace(PLACES, to_channel=np.full(3, 200.0), slope=np.full(PLACES.area.shape, 0.05))
    q = perched(p)
    assert q.area.sum(1) == pytest.approx(1) and len(q.habitats) == 16
    assert (q.perch[:, 6] == PERCH_DEPTH_M).all() and (q.perch[:, :4] == 0).all() and q.perch_leak[0, 6] == PERCH_LEAKS[0]
    e = Engine(q, *_levels(), cover="grass")
    out = _run(e)["water_depth"][0]
    assert np.abs(e.residual()).max() < 1e-7 and out[1, 6].min() < out[1, 2].min()  # the tightest part of a slope stands wetter than its free part
    with pytest.raises(ValueError, match="slope"):
        perched(PLACES)
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite slope"):
            perched(replace(p, slope=np.full_like(p.slope, bad)))
        with pytest.raises(ValueError, match="shares"):
            parted(p, [(np.full(3, bad), 0.3, 1.0)])


@pytest.mark.parametrize("limit", [0.0, 1.0])
def test_roots_that_draw_before_the_soil_spills_need_no_small_steps(limit):
    def drained(depth, rain, n, first):
        """mm a month from two layers that began full, in the fourth year."""
        cap, top = 150 * depth, 150 * min(depth, 0.3)
        roots = (1 - 0.966 ** (100 * min(depth, 0.3))) / (1 - 0.966 ** (100 * depth))
        w, sub, out = top, cap - top, np.zeros(12)
        for _ in range(4):
            out[:] = 0
            for m in range(12):
                for _ in range(n):
                    was = w + sub
                    w, sub, _s, _pi, e, d, _r, drain, _sp, _t = eq.detailed(w, sub, 0.0, rain / 12 / n, PET[0, m] / n, 0.0, 0.0, 0.0, 1.0, cap, top, roots, 0.0, 1 / n, 0.0, limit, first)
                    assert was + rain / 12 / n == pytest.approx(w + sub + e + drain, abs=1e-9)
                    assert -1e-12 <= e <= d + 1e-12 and 0 <= w <= top + 1e-9 and -1e-9 <= sub <= cap - top + 1e-9
                    out[m] += drain
        return out

    for depth, rain in ((0.2, 900.0), (1.0, 900.0), (1.0, 1500.0)):
        truth = drained(depth, rain, 1000, True)
        np.testing.assert_allclose(drained(depth, rain, 1000, False), truth, atol=0.3)  # the order is lost in small steps
        assert np.abs(drained(depth, rain, 1, True) - truth).mean() < 1.0
        assert np.abs(drained(depth, rain, 1, False) - truth).mean() > 5.0


def test_roots_first_goes_where_it_is_asked_to():
    year = {"tas": TAS[None], "pr": np.full((1, 3, 12), 110.0), "pet": PET[None]}
    floor = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"], base=np.array([[0, 0, 1.2, 0]] * 3), held_yield=np.full((3, 4), 0.1), seep_days=np.full((3, 4), 400.0))
    ran = {}
    for how in ("never", "free ground", "everywhere"):
        e = Engine(floor, ["detailed"], ["simple"], ["off"], cover="grass", roots_first=how, steps=STEPS | {"detailed": 1})
        for _ in range(3):
            ran[how] = e.year(year, keep=True)["months"]["evap"][0]
        assert np.abs(e.residual()).max() < 1e-7
    held = (e._base > 0) & (floor.area > 0)
    assert held.any() and not held.all()
    plain = ~held & (floor.area > 0) & (floor.soil_depth > 0)
    assert np.abs(ran["free ground"] - ran["never"])[plain].max() > 0.01
    assert np.abs(ran["everywhere"] - ran["free ground"])[held].max() > 0.0
    with pytest.raises(ValueError, match="roots_first"):
        Engine(PLACES, ["detailed"], ["simple"], ["off"], roots_first="yes")
    with pytest.raises(ValueError, match="two layers"):
        Engine(PLACES, ["simple"], ["simple"], ["off"], roots_first="everywhere")


def test_a_layer_can_be_held_to_its_share_of_roots():
    ask = lambda top, low, limit, roots=0.8, d=1.0: eq._two(top, low, 22.0, 80.0, d, roots, limit)  # noqa: E731  mm left in each
    drawn = lambda top, low, limit, **k: np.subtract((top, low), ask(top, low, limit, **k))  # noqa: E731
    np.testing.assert_allclose(drawn(40.0, 150.0, 1.0), (0.8, 0.2))  # both wet: each gives its share, at any limit
    np.testing.assert_allclose(drawn(40.0, 150.0, 0.5), (0.8, 0.2))
    np.testing.assert_allclose(drawn(0.0, 150.0, 0.0), (0.0, 1.0))  # as the engine is: all from below
    np.testing.assert_allclose(drawn(0.0, 150.0, 1.0), (0.0, 0.2))
    np.testing.assert_allclose(drawn(0.0, 150.0, 0.5), (0.0, 0.4))  # a fifth of the roots at work, of a half needed
    np.testing.assert_allclose(drawn(40.0, 0.0, 0.5), (1.0, 0.0))  # and the top makes up for a dry layer below
    for top, low, limit, d in itertools.product((0.0, 5.0, 21.0, 45.0), (0.0, 30.0, 150.0), (0.0, 0.3, 0.5, 1.0), (0.01, 3.0, 50.0)):
        got = drawn(top, low, limit, d=d)
        assert (got >= 0).all() and got.sum() <= d + 1e-12 and got[0] <= top and got[1] <= low

    year = {"tas": TAS[None], "pr": np.full((1, 3, 12), 45.0), "pet": PET[None]}
    engines = {k: Engine(PLACES, ["detailed"], ["simple"], ["off"], cover="grass", **how) for k, how in (("now", {}), ("off", {"share_draw": 0.0}), ("half", {"share_draw": 0.5}), ("none", {"share_draw": 1.0}))}
    evap = {}
    for k, e in engines.items():
        for _ in range(3):
            evap[k] = np.nansum(e.year(year, keep=True)["months"]["evap"])
        assert np.abs(e.residual()).max() < 1e-7
    assert evap["now"] == evap["off"] > evap["none"] < evap["half"]  # at a half the top makes up for the layer below too, so it may give more than now
    assert Engine(PLACES, ["detailed"], ["simple"], ["off"], share_draw=0.5).settings()["share_draw"] == 0.5
    with pytest.raises(ValueError, match="share_draw"):
        Engine(PLACES, ["detailed"], ["simple"], ["off"], share_draw=1.5)
    with pytest.raises(ValueError, match="two layers"):
        Engine(PLACES, ["simple"], ["simple"], ["off"], share_draw=0.5)


def test_the_climb_can_be_held_to_the_roots_it_reaches():
    k, hb, lam, beta, soil_m = 500.0, 0.3, 0.3, 0.943, 1.45  # mm a day, m
    under = lambda z: (beta ** (100 * z) - beta ** (100 * soil_m)) / (1 - beta ** (100 * soil_m))  # noqa: E731  share of roots below z
    fed = lambda below, d=3.0, top=0.0, low=0.0: eq.climb(below, soil_m, k, hb, lam, beta, under(0.3), d, top, low, 1.0)  # noqa: E731  mm in a day
    assert fed(0.0) == pytest.approx(3.0) and fed(-0.5) == pytest.approx(3.0)  # table at the surface: no plant goes short
    assert fed(0.0, top=2.0, low=0.4) == pytest.approx(0.6)  # nor is it given more than it lacks
    assert fed(30.0) <= eq.rise_max(30.0 - soil_m, k, hb, lam) < 0.002  # far down: next to nothing, so what is left is each layer's share
    got = np.array([fed(b) for b in np.linspace(0, 4, 60)])
    assert (np.diff(got) <= 1e-9).all() and (got >= 0).all()
    # by hand, on a fine line of depths: the best depth to climb to, of what arrives there and what the roots below it want
    z = np.linspace(0, soil_m, 20001)
    for below in (0.4, 0.9, 1.6, 2.5):
        by_hand = np.minimum([eq.rise_max(below - x, k, hb, lam) for x in z], 3.0 * under(z)).max()
        assert fed(below) == pytest.approx(by_hand, abs=2e-3)
    roots = 1.0 - under(0.3)
    assert fed(1.6, top=3.0 * roots, low=3.0 * (1 - roots)) == pytest.approx(0.0, abs=1e-9)  # soil that gives every root its share leaves nothing to climb for
    assert eq.climb(0.2, 0.25, k, hb, lam, beta, 0.0, 3.0, 0.0, 0.0, 1.0) > 0  # soil of one layer

    year = {"tas": TAS[None], "pr": np.full((1, 3, 12), 45.0), "pet": PET[None]}
    risen, drunk = {}, {}
    for name, how in (("none", {"share_draw": 1.0}), ("held", {"share_draw": 1.0, "share_climb": True})):
        e = Engine(PLACES, ["detailed"], ["simple"], ["off"], cover="grass", roots="cover", **how)
        for _ in range(3):
            m = e.year(year, keep=True)["months"]
        risen[name], drunk[name] = np.nansum(m["risen"]), np.nansum(m["evap"])
        assert np.abs(e.residual()).max() < 1e-7
    assert risen["held"] < risen["none"] and drunk["held"] <= drunk["none"]
    assert e.settings()["share_climb"]
    with pytest.raises(ValueError, match="share_climb"):
        Engine(PLACES, ["detailed"], ["simple"], ["off"], share_climb=True)


def test_grass_can_have_the_roots_of_grass():
    year = {"tas": TAS[None], "pr": np.full((1, 3, 12), 60.0), "pet": PET[None]}
    grass = lambda **how: Engine(PLACES, ["detailed"], ["simple"], ["off"], cover="grass", **how)  # noqa: E731
    was, now = grass(), grass(roots="cover")
    assert was.beta == VALUE["root_beta"] and now.beta == VALUE["root_beta_grass"] == 0.943
    deep = PLACES.soil_depth
    np.testing.assert_allclose(now.top_roots, (1 - 0.943 ** (100 * np.minimum(deep, now.top_m))) / (1 - 0.943 ** (100 * deep)))
    a, b = was.year(year, keep=True), now.year(year, keep=True)
    there = np.isfinite(b["water_depth"][0]).all(-1) & (PLACES.area > 0)
    assert (b["wetness"][0][there] <= a["wetness"][0][there]).all()  # shallower roots stand less in water
    assert np.abs(now.residual()).max() < 1e-7
    assert (now.top_roots >= was.top_roots).all()
    forest = Engine(PLACES, ["detailed"], ["simple"], ["off"], roots="cover")
    assert forest.beta == VALUE["root_beta"]
    assert Engine(PLACES, ["detailed"], ["simple"], ["on"], cover="grass", roots="cover").beta == VALUE["root_beta"]  # told its crowns: the roots are trees'
    with pytest.raises(ValueError, match="some runs"):
        Engine(PLACES, ["simple"] * 2, ["simple"] * 2, ["off", "on"], cover="grass", roots="cover")
    with pytest.raises(ValueError, match="no roots"):
        grass(roots="grass")


def test_bare_chalk_gets_no_layer_and_other_ground_keeps_its_own():
    p = replace(PLACES, to_channel=np.full(3, 200.0), slope=np.full(PLACES.area.shape, 0.05), rock=["chalk", "chalk", "limestone"])
    unknown = perched(replace(p, rock=None))
    q = perched(p, cover=["none_mapped", "till", "none_mapped"])
    n = len(p.habitats)
    np.testing.assert_array_equal(q.area[0, :n], p.area[0])
    assert (q.area[0, n:] == 0).all()
    np.testing.assert_array_equal(q.area[1:], unknown.area[1:])
    np.testing.assert_array_equal(perched(p, cover=np.array(["head_colluvium"] * 3)).area[0], q.area[0])
    with pytest.raises(ValueError, match="cover"):
        perched(p)
    with pytest.raises(ValueError, match="unknown loose deposit"):
        perched(p, cover=["bare", "till", "till"])
    no_chalk = replace(p, rock=["limestone"] * 3)
    np.testing.assert_array_equal(perched(no_chalk).area, unknown.area)


@pytest.mark.parametrize("rock", ["limestone", "mudstone_shale"])
def test_perching_by_ground_uses_till_before_rock_and_keeps_bare_chalk_free(rock):
    p = replace(PLACES, slope=np.full(PLACES.area.shape, 0.05), rock=[rock, rock, "chalk"])
    cover = ["none_mapped", "till", "none_mapped"]
    for middle in PERCH_MIDDLE:
        q = perched(p, middle, cover, by_ground=True)
        np.testing.assert_array_equal(q.area[0], perched(p, middle * 2, cover).area[0])
        np.testing.assert_array_equal(q.area[1], perched(p, middle / 2, cover).area[1])
        np.testing.assert_allclose(q.area.sum(1), p.area.sum(1))
        chalk = replace(p, rock=["chalk", "chalk", rock])
        on_chalk = perched(chalk, middle, cover, by_ground=True)
        np.testing.assert_array_equal(on_chalk.area[0, :len(p.habitats)], p.area[0])
        np.testing.assert_array_equal(on_chalk.area[1], q.area[1])
        covered = ["alluvium"] * 3
        np.testing.assert_array_equal(perched(p, middle, covered, by_ground=True).area, perched(p, middle, covered).area)
    with pytest.raises(ValueError, match="rock"):
        perched(replace(p, rock=None), cover=cover, by_ground=True)
    with pytest.raises(ValueError, match="cover"):
        perched(replace(p, rock=[rock] * 3), by_ground=True)


def test_ground_over_a_layer_can_become_a_bog_run_by_run():
    """Peat growing reshapes the ground by the run; the layer, which does not, must still be read (found by perched_bogs.py grow)."""
    p = replace(PLACES, to_channel=np.full(3, 200.0), slope=np.full(PLACES.area.shape, 0.05), bog=np.zeros(3, bool))
    e = Engine(perched(p), *_levels(), cover="grass")
    _run(e)
    on = np.zeros((3, *perched(p).area.shape), bool)
    on[1, 1, 6] = True
    e.reshape(bog=on, soil_depth=np.broadcast_to(np.full((3, 1, 1), 1.1), on.shape).astype(float))
    _run(e)
    assert np.abs(e.residual()).max() < 1e-7


@pytest.mark.parametrize("soil_level", ["simple", "fine", "detailed"])
@pytest.mark.parametrize("level", ["mean", "start"])
def test_perched_water_does_not_drain_into_dry_soil_below_the_pan(soil_level, level):
    """Water held over a pan shallower than the soil only refills soil above the pan, never dry soil below it (#64)."""
    got = {}
    for sd in (0.5, 1.0):
        p = Places(
            ["p"], ["mid_slope"], np.array([[1.0]]), np.array([[sd]]), np.array([[5.0]]),
            np.array([[0.0]]), np.array([["loam"]]), to_channel=np.array([200.0]),
            perch=np.array([[0.35]]), perch_leak=np.array([[0.2]]),
        )
        e = Engine(p, [soil_level], ["simple"], ["off"], cover="grass", level=level)
        e.state["soil"][0, 0, 0] = 30.0
        if soil_level == "detailed":
            e.state["subsoil"][0, 0, 0] = 5.0
        e.state["held"][0, 0, 0] = 10.0
        e.start = e.stored()
        out = e.month(np.array([[10.0]]), np.array([[0.0]]), np.array([[0.0]]))
        assert np.abs(e.residual()).max() < 1e-7
        assert e.state["soil"][0, 0, 0] == pytest.approx(30.0)
        if soil_level == "detailed":
            # Only the 0.05 m of subsoil between top_m (0.30 m) and perch (0.35 m) is above the pan: 150 * 0.05 = 7.5 mm.
            assert e.state["subsoil"][0, 0, 0] == pytest.approx(7.5)
        assert e.state["held"][0, 0, 0] > 1.0
        assert out["deep"][0, 0, 0] < 0.35
        got[sd] = (float(e.state["held"][0, 0, 0]), float(e.state["subsoil"][0, 0, 0]), float(out["deep"][0, 0, 0]))
    # Soil thickness below the 0.35 m pan does not change what happens on the pan.
    np.testing.assert_allclose(got[0.5], got[1.0], rtol=1e-12, atol=1e-12)


def test_shallow_pan_above_top_layer_and_ponded_pan_do_not_refill_below_base():
    """A pan shallower than top_m leaves dry subsoil untouched, and ponded water over a pan never refills below base (#64)."""
    p_above = Places(
        ["p"], ["mid_slope"], np.array([[1.0]]), np.array([[1.0]]), np.array([[5.0]]),
        np.array([[0.0]]), np.array([["loam"]]), to_channel=np.array([200.0]),
        perch=np.array([[0.25]]), perch_leak=np.array([[0.2]]),
    )
    e = Engine(p_above, ["detailed"], ["simple"], ["off"], cover="grass")
    e.state["soil"][0, 0, 0] = 30.0
    e.state["subsoil"][0, 0, 0] = 0.0
    e.state["held"][0, 0, 0] = 10.0
    e.start = e.stored()
    out = e.month(np.array([[10.0]]), np.array([[0.0]]), np.array([[0.0]]))
    assert np.abs(e.residual()).max() < 1e-7
    assert e.state["subsoil"][0, 0, 0] == 0.0 and e.state["soil"][0, 0, 0] == pytest.approx(30.0)
    assert e.state["held"][0, 0, 0] > 3.5 and out["deep"][0, 0, 0] < 0.25

    p_ponded = replace(p_above, perch=np.array([[0.35]]), perch_leak=np.array([[0.01]]))
    for soil_level in ("simple", "detailed"):
        e = Engine(p_ponded, [soil_level], ["simple"], ["off"], cover="grass")
        if soil_level == "simple":
            e.state["soil"][0, 0, 0] = 52.5  # full above 0.35 m, dry below
        else:
            e.state["soil"][0, 0, 0] = 45.0  # full top 0.30 m
            e.state["subsoil"][0, 0, 0] = 7.5  # full 0.05 m above pan, dry below
        e.state["held"][0, 0, 0] = 40.0  # above full = 28.0 mm
        e.start = e.stored()
        e.month(np.array([[10.0]]), np.array([[0.0]]), np.array([[0.0]]))
        assert np.abs(e.residual()).max() < 1e-7
        if soil_level == "simple":
            assert e.state["soil"][0, 0, 0] == pytest.approx(52.5)
        else:
            assert e.state["soil"][0, 0, 0] == pytest.approx(45.0) and e.state["subsoil"][0, 0, 0] == pytest.approx(7.5)


def test_the_months_mean_level_loses_no_water_and_nears_many_steps():
    """Ground that holds water, one step a month: read as the month's mean its level lies nearer that of twenty steps once a flood drains through an open floor."""
    p = replace(PLACES, base=np.full(PLACES.area.shape, 1.2), held_yield=np.full(PLACES.area.shape, 0.1), seep_days=np.full(PLACES.area.shape, 200.0), through=np.full(PLACES.area.shape, 150.0))
    def run(level, steps):
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", level=level, steps=STEPS | {"simple": steps})
        c = {"tas": TAS[None], "pr": PR[None], "pet": PET[None], "head": np.full((1, 3, 12), 0.6), "flooded": np.full((1, 3, 12), 1.0)}
        for _ in range(3):
            y = e.year(c)
        assert np.abs(e.residual()).max() < 1e-9
        return y["water_depth"]
    truth, now, mean = run("start", 20), run("start", 1), run("mean", 1)
    on = np.isfinite(truth)
    assert np.abs(mean - truth)[on].mean() < 0.5 * np.abs(now - truth)[on].mean()
    with pytest.raises(ValueError, match="level"):
        Engine(p, ["simple"], ["simple"], ["off"], level="end")


def test_a_bog_beside_a_fen_leaves_the_fen_its_rule():
    p = replace(PLACES, habitats=["floodplain"], **{k: getattr(PLACES, k)[:, :1] for k in ("soil_depth", "height", "wetness", "texture")}, area=np.ones((3, 1)), to_channel=np.full(3, 300.0), fen=np.ones(3, bool))
    alone, beside = (Engine(replace(p, bog=np.array(b)), ["simple"], ["simple"], ["off"], cover="grass") for b in ([False] * 3, [False, True, False]))
    assert alone.fenny.all() and beside.fenny[..., 0].ravel().tolist() == [True, False, True] and beside.boggy[..., 0].ravel().tolist() == [False, True, False]
    np.testing.assert_array_equal(alone._feed.ravel()[[0, 2]], beside._feed.ravel()[[0, 2]])


def test_a_fine_cell_takes_its_floodplains_width_from_the_square_it_lies_in():
    from wold.engine.site import plain_width

    m = {"classes": [{"name": "water", "treeless": True}, {"name": "floodplain", "treeless": False}, {"name": "mid_slope", "treeless": False}]}
    share = np.zeros((4, 8, 3))
    share[..., 2] = 1
    share[1, :4] = [0, 1, 0]  # a quarter of the first square
    np.testing.assert_allclose(plain_width(share, m, 250.0, [0, 0, 2000, 1000]), np.r_[np.full(4, 250.0), np.zeros(4)][None].repeat(4, 0))
    p = Places(["whole"], ["floodplain", "mid_slope"], np.array([[0.25, 0.75]]), np.ones((1, 2)), np.array([[1.0, 5.0]]), np.zeros((1, 2)), np.array([["clay"] * 2]))
    same, wide = (Engine(q, ["simple"], ["limited"], ["off"]) for q in (p, replace(p, plain_m=np.array([500.0]))))
    np.testing.assert_allclose(Engine(replace(p, plain_m=np.array([250.0])), ["simple"], ["limited"], ["off"])._seep, same._seep)
    np.testing.assert_allclose(wide._seep[0, 0], 4 * same._seep[0, 0])


def test_a_river_carries_down_what_the_hills_do_not_use_and_no_more():
    down = np.array([2, 2, 3, -1])
    order, ends = lots(down)
    assert ends.tolist() == [2, 3, 4] and order[2:].tolist() == [2, 3]
    one, land = np.ones((4, 2)), np.array([1.0, 0.5, 1.0, 0.8])
    p = Places([*"abcd"], ["lower_slope", "floodplain"], one * [0.5, 0.5], one, one * [0.5, 0.1], 0 * one, np.full((4, 2), "loam"))
    year = {"tas": np.full((1, 4, 12), 14.0), "pr": np.tile([300.0, 90, 10, 0], (12, 1)).T[None], "pet": np.full((1, 4, 12), 90.0)}
    e = Engine(p, ["simple"], ["limited"], ["off"], net=Net(down, order, ends, np.zeros((4, 12))), net_land=land)
    lone, free = (Engine(p, ["simple"], [t], ["off"]) for t in ("limited", "simple"))
    for _ in range(30):
        a, b, c = e.year(year), lone.year(year | {"flow": np.zeros((1, 4, 12))}), free.year(year)
    dry = [x["index"][0, 3, 1] for x in (b, a, c)]
    open_ = Engine(p, ["simple"], ["lent"], ["off"], net=Net(down, order, ends, np.zeros((4, 12))), net_land=land)
    open_.free[:] = True
    one_year = Engine(p, ["simple"], ["simple"], ["off"]).year(year)
    assert all(np.array_equal(v, one_year[k]) for k, v in open_.year(year).items())
    assert dry[0] < dry[1] <= dry[2] + 1e-9
    assert np.allclose(a["index"][0, :2], b["index"][0, :2])
    got = e.books[0]
    sent = (got[:, 3] * land).sum()
    kept = ((e.stored() - e.start)[0] * land).sum()
    assert sent > 0 and np.isclose(((got[:, 0] - got[:, 1] - got[:, 2]) * land).sum(), sent + kept)


def test_a_river_cut_in_pieces_gives_the_same_water_on_any_number_of_threads(monkeypatch):
    import wold.engine.core as core
    from wold.rivernet import feeders, pieces

    rng, n = np.random.default_rng(5), 300
    down = np.array([-1 if i % 97 == 0 else rng.integers(max(i - 9, 0), i) for i in range(n)])  # three rivers
    net = Net(down, *lots(down), np.zeros((n, 12)))
    fed, starts = feeders(net)
    assert all((down[fed[starts[j] : starts[j + 1]]] == j).all() for j in range(n)) and len(fed) == (down >= 0).sum()
    for cut in (1, 4, 50):
        first, last = pieces(net, cut)
        assert np.array_equal(np.sort(np.concatenate([*first, *last])), np.arange(n))
        assert max(map(len, first)) <= 2 * max(n // cut, 1)
        done = np.zeros(n, bool)
        for part in (first, last):
            before = done.copy()
            for piece in part:
                here = before.copy()
                for j in piece:
                    assert here[fed[starts[j] : starts[j + 1]]].all()  # by the round before or in this piece
                    here[j] = True
                done[piece] = True
    one = np.ones((n, 2))
    p = Places([str(i) for i in range(n)], ["lower_slope", "floodplain"], one * [0.5, 0.5], one, one * [0.5, 0.1], 0 * one, np.full((n, 2), "loam"))
    year = {"tas": np.full((1, n, 12), 14.0), "pr": rng.uniform(0, 200, (1, n, 12)), "pet": np.full((1, n, 12), 90.0)}
    got = []
    for size in (1, 8):
        monkeypatch.setattr(core, "PIECES", size)
        e = Engine(p, ["simple"], ["lent"], ["off"], net=net, net_land=rng.permutation(n) * 0 + 1.0)
        e.year(year)
        got.append((e.year(year), e.sent, e.books))
    a, b = got
    assert all(np.array_equal(a[0][k], b[0][k]) for k in a[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


def test_a_bare_engine_runs_the_adopted_water_under_trees():
    """Others build `Engine` themselves: what they do not say must be what a joined run uses."""
    from dataclasses import fields

    from wold.engine.core import STEPS, Engine
    from wold.settings import NAMED

    standard = NAMED["standard"]
    assert STEPS["simple"] == standard.water_steps
    assert {f.name: f.default for f in fields(Engine)}["level"] == standard.water()["level"]


def fine_box(rng, n=30):
    """Cells of 100 m over 3 km by 2 km and a bit, some without a kind of ground, some all lake."""
    r, c = (v.ravel() for v in np.indices((20, n)))
    keep = rng.random(len(r)) > 0.1
    r, c = r[keep], c[keep]
    kinds = ["riverbank", "floodplain", "valley_floor", "upper_slope"]
    area = rng.random((len(r), 4)) * (rng.random((len(r), 4)) > 0.5) + [0, 0, 0, 1e-3]
    area /= area.sum(1, keepdims=True)
    one = np.ones_like(area)
    p = Places([str(i) for i in range(len(r))], kinds, area, one * [0.5, 1.5, 0.8, 0.6], np.where(area > 0, rng.uniform(0.5, 6, area.shape), np.nan), 0.3 * one,
               np.where(rng.random(area.shape) > 0.3, "loam", "clay"), bog=np.zeros(len(r), bool), fen=np.zeros(len(r), bool), rock=["chalk"] * len(r))
    return p, rng.uniform(0.2, 1, len(r)), r, c


def test_fine_cells_worked_by_the_square_add_up_to_it():
    from wold.engine.squares import squares

    rng = np.random.default_rng(5)
    p, land, r, c = fine_box(rng)
    s = squares(p, land, [400_000, 300_000, 403_000, 302_000], 100, r, c)
    assert len(s.places.names) == 6 and s.places.rock == ["chalk"] * 6 and s.of[0] == 0 and s.of[-1] == 5
    np.testing.assert_allclose(s.places.area.sum(1), 1)
    whole = np.bincount(s.of, land)
    e = Engine(s.places, ["simple"], ["simple"], ["on"])
    crowns = rng.random(p.area.shape)
    e.accept(s.cover(crowns[None]))
    weather = {k: np.broadcast_to(v, (1, len(r), 12)) for k, v in (("tas", 9.0), ("pr", 70.0), ("pet", 45.0))}
    out = e.year({k: s.climate(v[0])[None] for k, v in weather.items()})

    def adds_up(fine, square):
        fine, square = (np.nan_to_num(v).reshape(*v.shape[:2], -1) for v in (fine, square))
        cells = (fine * (p.area * land[:, None])[..., None]).sum(1)
        np.testing.assert_allclose(np.stack([np.bincount(s.of, v) for v in cells.T], 1), (square * s.places.area[..., None]).sum(1) * whole[:, None], rtol=1e-9)

    adds_up(crowns, e.seen[0])
    for k in ("index", "wetness", "water_depth"):
        on = s.lay(out[k])[0]
        assert np.array_equal(np.isnan(on).reshape(*p.area.shape, -1)[..., 0], p.area == 0)
        adds_up(on, out[k][0])


def test_a_square_cut_in_like_pieces_is_the_square():
    from wold.engine.squares import squares

    one = np.ones((1, 3))
    whole = Places(["a"], ["floodplain", "valley_floor", "upper_slope"], one * [0.2, 0.3, 0.5], one, one * [1, 2, 20], 0.3 * one, np.full((1, 3), "loam"), bog=np.zeros(1, bool), sea=np.array([np.nan]))
    kind = np.repeat([0, 1, 2], [20, 30, 50])
    many = Places([str(i) for i in range(100)], whole.habitats, np.eye(3)[kind], np.repeat(one, 100, 0), np.repeat(one * [1, 2, 20], 100, 0), np.full((100, 3), 0.3), np.full((100, 3), "loam"),
                  bog=np.zeros(100, bool), sea=np.full(100, np.nan), plain_m=np.full(100, 200.0))
    s = squares(many, np.ones(100), [0, 0, 1000, 1000], 100, *np.divmod(np.arange(100), 10))
    dry = {"tas": np.full((1, 1, 12), 12.0), "pr": np.full((1, 1, 12), 90.0), "pet": np.full((1, 1, 12), 60.0)}
    a, b = (Engine(p, ["simple"], ["simple"], ["grass"], cover="grass").year(dry)["water_depth"] for p in (whole, s.places))
    np.testing.assert_allclose(a, b, rtol=1e-9)
    np.testing.assert_allclose(s.lay(b)[0, np.arange(100), kind], a[0, 0, kind], rtol=1e-9)
    with pytest.raises(ValueError, match="must fit"):
        squares(many, np.ones(100), [0, 0, 1000, 1000], 300, *np.divmod(np.arange(100), 10))


def test_a_tight_subsoil_holds_more_of_its_winter_rain_than_an_open_one():
    from wold import held_up
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS

    drift = [DRIFT_UNITS.index(k) for k in ("none_mapped", "till", "clayey_till", "lacustrine", "glaciofluvial_sand_gravel", "none_mapped")]
    rock = [ROCK_UNITS.index(k) for k in ("chalk", "soft_clay", "chalk", "chalk", "soft_clay", "soft_clay")]
    share = lambda rain: held_up(drift, rock, np.full((6, 12), rain), np.full((6, 12), 20.0))  # noqa: E731
    wet = share(100.0)
    assert wet[0] == wet[4] == 0 and wet[3] == 1 and 0 < wet[1] < wet[2] < 1 and wet[1] < wet[5]
    alone = held_up(drift, rock, np.full((6, 12), 100.0), np.full((6, 12), 20.0), subsoil=False)
    assert (wet >= alone).all() and wet[1] > alone[1]
    assert (share(200.0) >= wet).all() and (share(10.0) == 0).all()
    at_middle = held_up([DRIFT_UNITS.index("clayey_till")], [np.nan], np.full((1, 12), 2.5 * 30.5), np.zeros((1, 12)), subsoil=False)
    np.testing.assert_allclose(at_middle, 0.5, atol=0.01)
    half = held_up(drift, rock, np.full((6, 12), 100.0), np.full((6, 12), 20.0), gradient=0.5)
    np.testing.assert_allclose(half, share(180.0))  # half the pull is as twice the 80 mm to spare
    assert np.isnan(held_up([0, 0, np.nan], [0, np.nan, 1], np.array([[90.0] * 12] * 2 + [[np.nan] * 12]), np.zeros((3, 12)))).all()


def test_a_square_half_bog_keeps_its_bog_and_its_dry_ground_apart():
    from wold.engine.squares import squares

    one, n = np.ones((100, 1)), 100
    bog = np.arange(n) < 40
    p = Places([str(i) for i in range(n)], ["floodplain", "lower_slope"], one * [0.2, 0.8], np.where(bog[:, None], 3.0, 1.0) * [1, 1], one * [0.5, 20.0], 0 * one * [1, 1],
               np.full((n, 2), "loam"), bog=bog, to_channel=np.r_[np.nan, np.full(n - 1, 200.0)])
    s = squares(p, np.ones(n), [400_000, 300_000, 401_000, 301_000], 100, *np.divmod(np.arange(n), 10))
    assert s.places.habitats == ["floodplain", "lower_slope", "floodplain, bog", "lower_slope, bog"]
    np.testing.assert_allclose(s.places.to_channel, [200.0])
    np.testing.assert_allclose(s.places.area, [[0.2, 0.48, 0, 0.32]])
    np.testing.assert_allclose(s.places.soil_depth[0, [1, 3]], [1.0, 3.0])
    assert s.places.bog.tolist() == [[False, False, False, True]]
    e = Engine(s.places, ["detailed"], ["simple"], ["off"], cover="grass")
    for _ in range(5):
        deep = e.year({"tas": np.full((1, 1, 12), 8.0), "pr": np.full((1, 1, 12), 120.0), "pet": np.full((1, 1, 12), 40.0)})["water_depth"]
    laid = s.lay(deep)[0]
    assert laid.shape == (n, 2, 12) and (laid[bog, 1] < 0.3).all() and (laid[~bog, 1] > 1).all()
    crowns = np.where(bog[:, None], 0.0, 0.5) * [1, 1]
    np.testing.assert_allclose(s.cover(crowns[None]), [[[0.3, 0.5, 0, 0]]])


def test_a_floor_under_part_of_a_square_is_not_thinned_into_one_under_all_of_it():
    from wold.engine.squares import squares

    one, n = np.ones((100, 1)), 100
    for many, base in ((40, 0.0), (60, 0.3)):
        on = (np.arange(n) < many)[:, None]
        p = Places([str(i) for i in range(n)], ["lower_slope"], one, one, 9 * one, 0 * one, np.full((n, 1), "loam"), base=0.3 * on, held_yield=np.where(on, 0.1, 1.0), seep_days=np.where(on, np.inf, 1.0),
                   perch=0.8 * on, perch_leak=0.04 * on)
        q = squares(p, np.ones(n), [400_000, 300_000, 401_000, 301_000], 100, *np.divmod(np.arange(n), 10)).places
        got = [float(getattr(q, k)[0, 0]) for k in ("base", "held_yield", "seep_days", "perch", "perch_leak")]
        np.testing.assert_allclose(got, [base, 0.1, np.inf, 0.8, 0.04] if base else [0, 1, 1, 0, 0])


def test_fen_may_lie_on_one_kind_of_ground_of_a_place():
    p = Places(["a"], ["floodplain", "valley_floor, fen"], np.full((1, 2), 0.5), np.ones((1, 2)), np.ones((1, 2)), np.zeros((1, 2)), np.full((1, 2), "loam"), fen=np.array([[False, True]]))
    assert Engine(p, ["simple"], ["simple"], ["off"], cover="grass")._base[..., :].reshape(-1, 2)[0, 1] == 1


def test_a_deep_store_gives_in_full_and_then_slows():
    """What a store under the soil gives: all until `free` mm are gone, whatever the step; then in proportion to what is left. Its books close."""
    left = lambda w, **more: eq.simple(w, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 1.0, 370.0, 0.0, 1.0, **more)[0]  # noqa: E731
    assert left(370.0, free=187.0) == 270 and left(250.0) > 150  # ForClim's rule has slowed by then
    assert left(183.0, free=187.0) == pytest.approx(183 * np.exp(-100 / 183))
    assert left(233.0, free=187.0) == pytest.approx(left(233.0 - 50, free=187.0) * np.exp(50 / 183))  # the free part goes first
    for w, wet, d in ((300.0, 40.0, 110.0), (150.0, 90.0, 60.0), (360.0, 100.0, 30.0), (120.0, 0.0, 130.0), (183.0, 20.0, 80.0)):
        x, drawn, drained = w, 0.0, 0.0
        for _ in range(12):
            x, e, q = eq._through(x, 370.0, 183.0, wet / 12, d / 12)
            drawn, drained = drawn + e, drained + q
        assert eq._through(w, 370.0, 183.0, wet, d) == pytest.approx((x, drawn, drained), abs=1e-9)  # one step does for a month
    deep = np.where(np.isin(PLACES.habitats, ("mid_slope", "steep")), 370.0, 0.0) * np.array([[1.0], [0], [0]])
    on = lambda p, **more: Engine(p, ["simple"], ["simple"], ["on"], **more)  # noqa: E731
    dry = {"tas": TAS[None], "pr": 0.5 * PR[None], "pet": 1.6 * PET[None]}
    a, b = on(PLACES), on(replace(PLACES, deep=deep, deep_free=187.0 * (deep > 0)))
    x, y = a.year(dry), b.year(dry)
    slopes = [2, 3]
    assert (y["index"][0, 0, slopes] > x["index"][0, 0, slopes] + 0.05).all() and np.array_equal(x["index"][0, 1:], y["index"][0, 1:], equal_nan=True)
    assert np.allclose(b.stored() - b.start, b.books[..., 0] - b.books[..., 1:].sum(-1), atol=1e-6)
    with pytest.raises(ValueError, match="one store"):
        Engine(replace(PLACES, deep=deep, deep_free=deep), ["detailed"], ["simple"], ["on"])


def test_a_store_that_goes_with_the_crowns_keeps_what_is_missing():
    """Grass's store in the open and the wood's under closed crowns; water missing stays missing, and what the deeper ground brings is booked."""
    deep = np.where(np.isin(PLACES.habitats, ("mid_slope", "steep")), 360.0, 0.0) * np.ones((3, 1))
    grass = np.stack([100.0 * (deep > 0), 290.0 * (deep > 0)], -1)
    e = Engine(replace(PLACES, deep=deep, deep_free=100.0 * (deep > 0), deep_grass=grass), ["simple"], ["simple"], ["on"])
    assert e.cap[0, 2] == 290
    for m in range(8):
        e.month(TAS[None, :, m], PR[None, :, m], PET[None, :, m])
    gone = e.cap - e.state["soil"][0]
    e.accept(np.full((1, *PLACES.area.shape), 0.5))
    assert e.cap[0, 2] == 325 and np.allclose((e.cap - e.state["soil"][0])[:, 2:], gone[:, 2:])
    e.accept(np.zeros((1, *PLACES.area.shape)))
    assert np.allclose(e.cap - e.state["soil"][0], gone) and np.abs(e.residual()).max() < 1e-7
    with pytest.raises(ValueError, match="one run"):
        Engine(e.places, ["simple"] * 2, ["simple"] * 2, ["on"] * 2)


@pytest.mark.parametrize("slope", [0., .05])
def test_slab_mean_residence_under_uniform_recharge(slope):
    length, depth = 300., .5
    k, sy = TEXTURES["loam"][2:]
    k /= 1000
    p = replace(PLACES, soil_depth=np.full(PLACES.area.shape, depth), to_channel=np.full(3, length/2),
                slope=np.full(PLACES.area.shape, slope), tight=np.ones_like(PLACES.area, bool))
    # Integrate k(depth h' + slope h) = recharge (length - x), h(0) = 0.
    if slope:
        b = depth/slope
        residence = sy/(k*slope) * (length/2 + b + b*(1+b/length)*np.expm1(-length/b))
    else:
        residence = sy * length**2 / (3*k*depth)
    old = Engine(p, *_levels(1))
    new = Engine(p, *_levels(1), double_slope=True)
    assert residence / new._seep[1, 3] == pytest.approx(1, abs=.2)
    assert residence / old._seep[1, 3] == pytest.approx(.54 if slope else .82, abs=.005)
    assert new._seep[1, 3]**-1 - old._seep[1, 3]**-1 == pytest.approx(k*slope/(length*sy))


@pytest.mark.parametrize(("slope", "target"), [(.05, .160), (.20, .203)])
def test_steady_loose_peat_under_two_mm_a_day(slope, target):
    p = replace(PLACES, soil_depth=np.full_like(PLACES.area, .5), to_channel=np.full(3, 150.),
                slope=np.full_like(PLACES.area, slope), bog=np.ones(3, bool))
    e = Engine(p, *_levels(1), cover="grass", double_slope=True)
    args = tuple(a[1, 3] for a in (e._base, e._held_yield, e._loose))
    fall = e._fall[1, 3]
    assert fall == slope/150
    full = held = _full(*args)
    lost, levels = 0., []
    for i in range(10000):
        shed = _shed(held, .01, *args, fall)
        lost += shed
        held += .02 - shed
        if i >= 9000:
            levels.append(_depth(held, *args))
    assert abs(held + lost - full - 200) < 1e-7
    assert np.ptp(levels) < 1e-7
    assert np.mean(levels) == pytest.approx(target, abs=.01)
    _run(e)
    assert np.abs(e.residual()).max() < 1e-7


def test_slope_switch_leaves_floodplain_alone():
    p = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"], slope=np.full_like(PLACES.area, .05))
    a, b = (Engine(p, *_levels(1), double_slope=v) for v in (False, True))
    assert a.silty.any()
    second = _run(b)
    for key, value in _run(a).items():
        np.testing.assert_array_equal(value, second[key])


def test_a_plain_that_drains_only_through_its_floor_needs_two_way_flow():
    places = replace(PLACES, habitats=[*PLACES.habitats[:2], "floodplain", "steep"],
                     both_ways=np.ones(len(PLACES.names), bool))
    with pytest.raises(ValueError, match="both_ways.*upward_floor"):
        Engine(places, ["simple"], ["simple"], ["off"], upward_floor=True)
    Engine(places, ["simple"], ["simple"], ["off"])
    Engine(replace(places, both_ways=~places.both_ways), ["simple"], ["simple"], ["off"], upward_floor=True)


def test_chalk_floor_uses_local_rock_and_only_occupied_floodplain():
    from wold.engine.stream import chalk_floor

    p = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"])
    with pytest.raises(ValueError, match="bedrock"):
        chalk_floor(p)
    p = replace(p, rock=["chalk", "sandstone", "chalk"])
    expected = np.zeros_like(p.area)
    expected[0, 2] = TEXTURES[p.texture[0, 2]][2]
    np.testing.assert_array_equal(chalk_floor(p), expected)
    for drift in ("none_mapped", "alluvium", "till", "other_diamicton"):
        cover = [drift, "till", "alluvium"]
        for rate in (0, .2, 1000):
            want = expected.copy()
            if drift in ("till", "other_diamicton"):
                want[0, 2] = min(rate, want[0, 2])
            np.testing.assert_array_equal(chalk_floor(p, cover=cover, tight_mm=rate), want)
    for invalid in (None, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="tight_mm"):
            chalk_floor(p, cover=["till"] * 3, tight_mm=invalid)
    for bad in (None, ["till"], ["unknown"] * 3):
        with pytest.raises(ValueError, match="cover"):
            chalk_floor(p, cover=bad, tight_mm=1)
    assert p.through is None


def test_chalk_floor_parallel_paths_share_the_head():
    from wold.engine.stream import chalk_floor

    p = replace(PLACES, habitats=["water", "riverbank", "floodplain", "steep"], rock=["chalk"] * 3)
    cover = ["till", "peat", "alluvium"]
    full = chalk_floor(p)
    limited = chalk_floor(p, cover=cover, tight_mm=1)
    np.testing.assert_array_equal(chalk_floor(p, cover=cover, tight_mm=1, open_share=0), limited)
    np.testing.assert_array_equal(chalk_floor(p, cover=cover, tight_mm=1, open_share=1), full)
    mixed = chalk_floor(p, cover=cover, tight_mm=1, open_share=[.25, .5, 1])
    np.testing.assert_allclose(mixed[:2, 2], [.75 + full[0, 2] / 4, .5 + full[1, 2] / 2])
    np.testing.assert_array_equal(chalk_floor(p, cover=["alluvium"] * 3, tight_mm=0, open_share=.1), full)
    for bad in (-.1, 1.1, np.nan, [0], [0, 1, np.inf]):
        with pytest.raises(ValueError, match="open_share"):
            chalk_floor(p, cover=cover, tight_mm=1, open_share=bad)
    with pytest.raises(ValueError, match="tight_mm"):
        chalk_floor(p, open_share=.1)


@pytest.mark.parametrize("fraction", [0.0, 0.01, 0.5, 1.0])
def test_pressure_leak_uses_saturated_thickness_and_stops_at_empty(fraction):
    from wold.engine.params import DAYS

    one = np.ones((1, 1))
    p = Places(["p"], ["steep"], one, 0.6 * one, 5 * one, 0 * one, np.array([["loam"]]),
               to_channel=np.array([200.0]), perch=0.35 * one, perch_leak=0.2 * one)
    for pressure in (False, True):
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass",
                   steps=STEPS | {"simple": 1}, pressure_leak=pressure)
        assert e.settings()["pressure_leak"] is pressure
        held = 1000 * 0.35 * e._held_yield.item() * fraction
        e.state["held"][:] = held
        e.state["soil"][:] = e.cap
        e.start = e.stored()
        e.month(10 * one, 0 * one, 0 * one)
        down = DAYS * 0.2 * (1 + fraction if pressure else 1)
        remaining = max(0, held - down) * np.exp(-DAYS / e._seep.item())
        assert e.state["held"].item() == pytest.approx(remaining)
        assert np.abs(e.residual()).max() < 1e-7


def _over_layer(steps, soil="clay", leak=2.0, depth=0.6, perch=0.6, level="simple", rain=1800.0, asks=450.0, years=6, **how):
    one = np.ones((1, 1))
    p = Places(["p"], ["mid_slope"], one, depth * one, 20 * one, 0 * one, np.array([[soil]]), to_channel=np.array([130.0]), slope=0.1 * one, perch=perch * one, perch_leak=leak * one)
    e = Engine(p, [level], ["simple"], ["off"], cover="grass", steps=STEPS | {level: steps}, **how)
    pet = asks / 12 * (1 - 0.85 * np.cos(2 * np.pi * (np.arange(12) + 0.5) / 12))
    for _ in range(years):
        out = e.year({"tas": np.full((1, 1, 12), 8.0), "pr": np.full((1, 1, 12), rain / 12), "pet": pet[None, None]})
    assert np.abs(e.residual()).max() < 1e-7
    return e, out["water_depth"][0, 0, 0]


@pytest.mark.parametrize("pressure", [False, True])
def test_soil_over_a_leaking_layer_stays_full_under_steady_rain_at_any_step(pressure):
    winter = [11, 0, 1]
    few, many = (_over_layer(n, spill_last=True, pressure_leak=pressure)[1][winter].mean() for n in (4, 320))
    assert abs(few - many) < 0.05
    assert _over_layer(4, pressure_leak=pressure)[1][winter].mean() > 10  # the rule it stands beside
    assert _over_layer(4, spill_last=True)[0].settings()["spill_last"] and not _over_layer(4, years=1)[0].settings()["spill_last"]


def test_a_step_over_a_floor_is_the_sum_of_many_small_ones():
    from wold.engine.core import _drained

    rng = np.random.default_rng(0)
    for _ in range(200):
        full = rng.uniform(5, 100)
        was, came, leak = rng.uniform(0, full), rng.choice([0.0, 1.0]) * rng.uniform(0, 80), rng.choice([0.0, 1.0]) * rng.uniform(0, 60)
        steeper, side = rng.choice([0.0, 1.0]) * leak / full, rng.choice([0.0, 1e-9, 1.0]) * rng.uniform(0, 3)
        got = np.array(_drained(was, came, full, leak, steeper, side))
        assert was + came == pytest.approx(got[:4].sum(), abs=1e-10) and (got >= 0).all() and got[0] <= full
        n, h, sums = 4000, was, np.zeros(4)
        for _ in range(n):
            h, spilt, down, aside, mean = _drained(h, came / n, full, leak / n, steeper / n, side / n)
            sums += spilt, down, aside, mean / n
        np.testing.assert_allclose(got, [h, *sums], atol=1e-6)
    assert _drained(10.0, 0.0, 50.0, 0.0, 0.0, 0.0) == (10.0, 0.0, 0.0, 0.0, 10.0)
    assert _drained(3.0, 0.0, 50.0, 60.0, 60 / 50, 0.0)[2] == pytest.approx(3.0)  # with pressure too, no more than is there
    for full, leak in ((0.2, 94.55), (7.0, 400.0), (1.0, 60.0)):  # rain that is the leak to the last digit nears empty and never meets it
        for came in np.nextafter(leak, [0, leak, np.inf]):
            got = _drained(full, came, full, leak, leak / full, 1e-3)
            assert np.isfinite(got).all() and min(got) >= 0 and sum(got[:4]) == pytest.approx(full + came)


def test_soil_takes_back_through_a_step_as_the_sum_of_many_small_ones():
    from wold.engine.core import _drained_back, _filled_first

    rng = np.random.default_rng(1)
    for _ in range(150):
        full, room = rng.uniform(5, 60), rng.uniform(10, 80)
        was, came, leak, side = rng.uniform(0, full), rng.choice([0.0, 1.0]) * rng.uniform(0, 40), rng.uniform(0, 20), rng.uniform(0, 2)
        line, none = (room / full, 0.0, room), (0.0, 0.0, 0.0)
        top0 = rng.uniform(room * was / full, room)
        top1 = max(top0 - rng.uniform(0, 30), 0.0)
        got = np.array(_drained_back(was, came, full, leak, 0.0, side, top0, top1, line, room, 0.0, 0.0, none, 0.0))
        assert was + came == pytest.approx(got[:4].sum() + got[6:].sum(), abs=1e-9) and got.min() >= 0 and got[0] <= full and got[5] <= 1
        n, h, top, sums = 200, was, top0, np.zeros(7)
        for _ in range(n):
            h, *rest = _drained_back(h, came / n, full, leak / n, 0.0, side / n, top, top + (top1 - top0) / n, line, room, 0.0, 0.0, none, 0.0)
            top += (top1 - top0) / n + rest[5]
            sums += np.array(rest) * [1, 1, 1, 1 / n, 1 / n, 1, 1]
        np.testing.assert_allclose(got[[0, 1, 2, 3, 4, 6]], [h, *sums[[0, 1, 2, 3, 5]]], atol=0.03 * full)
    dry = _filled_first(0.0, 30.0, 30.0, 40.0, 0.0, 0.0, 0.0, 20.0, 50.0, (0.0, 0.0, 0.0), 50.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0)
    assert dry[0] == pytest.approx(30) and dry[5] == pytest.approx(0.5) and dry[4] == pytest.approx(7.5)  # 60 mm of rain, half of it to fill the soil


@pytest.mark.parametrize("split", [False, True])
def test_uneven_rain_on_clay_over_a_layer_keeps_its_wet_months_at_few_steps(split):
    def wet(steps, first, **how):
        one = np.ones((1, 1))
        p = Places(["p"], ["lower_slope"], one, 1.36 * one, 20 * one, 0 * one, np.array([["clay"]]), to_channel=np.array([130.0]), slope=0.03 * one, perch=0.35 * one, perch_leak=0.2 * one)
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": steps}, spill_last=True, split_soil=split, **how)
        pet = 500 / 12 * (1 - 0.85 * np.cos(2 * np.pi * (np.arange(12) + 0.5) / 12))
        for _ in range(8):
            out = e.year({"tas": np.full((1, 1, 12), 8.0), "pr": np.tile([150.0, 0.0] if first else [0.0, 150.0], 6)[None, None], "pet": pet[None, None]})
        assert np.abs(e.residual()).max() < 1e-7
        return int((out["water_depth"] < 0.34).sum())

    for first in (True, False):
        assert abs(wet(4, first, within_step=True) - wet(320, first, within_step=True)) <= 1
        assert abs(wet(320, first) - wet(320, first, within_step=True)) <= 1  # both come to the same with many steps
    if split:
        assert wet(320, True) - wet(4, True) >= 3  # the rule it stands beside
    with pytest.raises(ValueError, match="needs spill_last"):
        _over_layer(4, years=1, within_step=True)


@pytest.mark.parametrize("within", [False, True])
@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_spilling_last_keeps_the_books_over_every_kind_of_floor(level, within):
    p = replace(PLACES, bog=np.arange(PLACES.area.shape[0]) == 0, to_channel=np.full(PLACES.area.shape[0], 150.0), slope=np.full(PLACES.area.shape, 0.05),
                perch=np.full(PLACES.area.shape, 0.4), perch_leak=np.full(PLACES.area.shape, 1.0))
    for how in ({}, {"downhill": True}, {"level": "start"}, {"split_soil": True, "pressure_leak": True}):
        e = Engine(p, [level], ["simple"], ["off"], cover="grass", spill_last=True, within_step=within, **how)
        shape = (1, PLACES.area.shape[0], 12)
        for _ in range(3):
            out = e.year({"tas": np.full(shape, 6.0), "pr": np.full(shape, 130.0), "pet": np.full(shape, 40.0)})
        assert np.abs(e.residual()).max() < 1e-7 and np.nanmin(out["water_depth"]) >= 0 and min(v.min() for v in e.state.values()) >= -1e-9


@pytest.mark.parametrize("level", ["simple", "fine", "detailed"])
def test_a_layer_parts_the_soil_and_only_the_leak_wets_what_lies_below(level):
    one = np.ones((1, 1))
    for steps in (4, 20):
        e, _ = _over_layer(steps, leak=0.5, depth=1.2, perch=0.4, level=level, years=1, split_soil=True)
        assert e.cap_top.item() == pytest.approx(VALUE["awc_mm_m"] * 0.4) and e.state["subsoil"].item() > 0
        e.state["soil"][:], e.state["subsoil"][:], e.state["held"][:] = 40.0, 10.0, 0.0
        e.start, e.books[:] = e.stored(), 0
        e.month(8 * one, 60 * one, 0 * one)
        assert np.abs(e.residual()).max() < 1e-9
        assert e.state["held"].item() > 1 and e.state["soil"].item() == pytest.approx(e.cap_top.item())
        assert 0 < e.state["subsoil"].item() - 10 <= 0.5 * 30.5  # no more than leaks
        whole, _ = _over_layer(steps, leak=0.5, depth=1.2, perch=0.4, level=level, years=1)
        whole.state["soil"][:], whole.state["subsoil"][:], whole.state["held"][:] = (50, 0, 0) if level != "detailed" else (40, 10, 0)
        whole.month(8 * one, 60 * one, 0 * one)
        assert whole.state["held"].item() == 0  # the rule it stands beside


@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_a_layer_at_the_soils_foot_is_left_as_it_was(level):
    was, now = (_over_layer(20, depth=0.6, perch=perch, level=level, split_soil=split)[1] for perch, split in ((0.6, False), (0.6, True)))
    np.testing.assert_array_equal(was, now)
    deeper = _over_layer(20, depth=0.6, perch=0.9, level=level, split_soil=True)[1]
    np.testing.assert_array_equal(was, deeper)


def test_parts_as_full_as_each_other_give_what_one_store_would():
    from wold.engine import water

    for full in (0.9, 0.5, 0.1, 0.0):
        for pet in (60.0, 5.0):
            one = water.simple(200 * full, 0.0, 1.0, pet, 0.0, 0.0, 0.1, 0.9, 200.0, 0.0, 0.05)
            two = water.over_layer(60 * full, 140 * full, 0.0, 1.0, pet, 0.0, 0.0, 0.1, 0.9, 200.0, 60.0, 0.7, 0.0, 0.05, False)
            assert two[4] == pytest.approx(one[4]) and two[0] + two[1] == pytest.approx(one[0]) and min(two[:2]) >= 0


@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_water_stays_in_the_soil_as_its_foot_crosses_the_layer(level):
    for depth, to, perch in ((0.61, 0.60, 0.6), (0.60, 0.61, 0.6), (0.25, 0.2, 0.2), (1.2, 0.6, 0.6), (0.6, 1.2, 0.6)):
        e, _ = _over_layer(20, depth=depth, perch=perch, level=level, years=1, split_soil=True)
        e.state["soil"][:], e.state["subsoil"][:], e.state["held"][:] = e._holds("soil"), e._holds("subsoil"), 0.0
        was, room = (e.state["soil"] + e.state["subsoil"]).item(), VALUE["awc_mm_m"] * to
        e.reshape(soil_depth=np.full((1, 1), to))
        assert (e.state["soil"] + e.state["subsoil"]).item() == pytest.approx(min(was, room))


@pytest.mark.parametrize("level", ["simple", "detailed"])
def test_parted_soil_keeps_its_books_when_the_ground_moves(level):
    """The layer comes to lie at the soil's foot and back: water is shared out, and what does not fit is sent off and booked."""
    one = np.ones((1, 1))
    e, _ = _over_layer(4, leak=0.5, depth=1.2, perch=0.4, level=level, split_soil=True, spill_last=True)
    for depth in (0.4, 1.0, 0.8, 0.3, 1.2):
        e.reshape(soil_depth=depth * one)
        assert (e.state["soil"] <= e._holds("soil") + 1e-9).all() and (e.state["subsoil"] <= e._holds("subsoil") + 1e-9).all()
        for wet in (0.0, 150.0):
            e.month(8 * one, wet * one, 40 * one)
        e.edit("subsoil", 5.0, "test")
        e.edit("soil", -5.0, "test")
        assert np.abs(e.residual()).max() < 1e-7 and min(v.min() for v in e.state.values()) >= -1e-9


@pytest.mark.parametrize("downhill", [False, True])
def test_side_flow_of_a_bog_can_pass_the_table_by(downhill):
    names, one = ["upper_slope", "lower_slope"], np.ones((1, 2))
    p = Places(["p"], names, one / 2, one, 5 * one, 0 * one, np.array([["loam", "loam"]]), base=np.array([[1.0, 0.0]]), held_yield=0.1 * one, seep_days=60.0 * one)
    year = {"tas": np.full((1, 1, 12), 8.0), "pr": np.full((1, 1, 12), 100.0), "pet": np.full((1, 1, 12), 40.0)}
    got = {}
    for on in (False, True):
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", side_passes=on, downhill=downhill)
        assert e.settings()["side_passes"] is on
        for _ in range(4):
            e.year(year)
        assert np.abs(e.residual()).max() < 1e-7
        got[on] = e.state["table"].item(), e.books[0, 0, 3]
    if downhill:  # the ground below has no floor, so what comes to it sinks to the table there, as before
        assert got[True] == pytest.approx(got[False], rel=1e-9)
    else:  # less waits in the table, and more has reached the stream
        assert got[True][0] < 0.8 * got[False][0] and got[True][1] > got[False][1]


@pytest.mark.parametrize("downhill", [False, True])
def test_bog_baseflow_splits_bog_side_flow_and_conserves_water(downhill):
    """With side_passes=True, bog_baseflow splits exiting bog runoff (over + leak) once on exit to the stream,
    either into the square's water table (bog_baseflow_days=None) or into a dedicated slow store (bog_baseflow_days>0)."""
    one = np.ones((1, 2))
    p = Places(["p"], ["upper_slope", "lower_slope"], one / 2, one, 5 * one, 0 * one, np.array([["silt_loam", "silt_loam"]]), bog=np.array([[True, True]]), to_channel=np.array([300.0]), slope=0.02 * one)
    year = {"tas": np.full((1, 1, 12), 8.0), "pr": np.array([[[220, 190, 160, 110, 80, 60, 55, 70, 110, 170, 210, 240.0]]]), "pet": np.array([[[10, 15, 30, 50, 75, 85, 85, 70, 45, 25, 12, 8.0]]])}
    got = {}
    for label, kw in (
        ("now", {}),
        ("straight", {"side_passes": True}),
        ("bfi_tab", {"side_passes": True, "bog_baseflow": VALUE["bog_bfi"]}),
        ("bfi_122", {"side_passes": True, "bog_baseflow": VALUE["bog_bfi"], "bog_baseflow_days": 122.0}),
        ("full_tab", {"side_passes": True, "bog_baseflow": 1.0}),
    ):
        e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", downhill=downhill, **kw)
        assert e.settings()["bog_baseflow"] == kw.get("bog_baseflow", 0.0)
        assert e.settings()["bog_baseflow_days"] == kw.get("bog_baseflow_days")
        assert ("bog_slow" in e.state) is (kw.get("bog_baseflow_days") is not None)
        for _ in range(8):
            out = e.year(year)
        assert np.abs(e.residual()).max() < 1e-7
        got[label] = (e.state["table"].item(), e.state.get("bog_slow", np.zeros((1, 1))).item(), e.state["held"].copy(), out["water_depth"].copy(), e.sent[0, 0].copy())
    # bog_baseflow into table lies strictly between straight and full; dedicated slow store keeps table empty and lifts summer flow further
    assert got["straight"][0] < got["bfi_tab"][0] < got["full_tab"][0]
    assert got["straight"][4][5:8].mean() < got["bfi_tab"][4][5:8].mean() < got["bfi_122"][4][5:8].mean()
    assert got["bfi_122"][0] == pytest.approx(got["straight"][0], abs=1e-12)
    assert got["bfi_122"][1] > 0.0
    # Dedicated slow store receives exact bog_baseflow share of total annual runoff (no downhill double-taxing, includes surface spill `over`)
    e_check = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", downhill=downhill, side_passes=True, bog_baseflow=VALUE["bog_bfi"], bog_baseflow_days=122.0)
    for _ in range(12):
        o_check = e_check.year(year, keep=True)["months"]
    mean_slow_out = o_check["bog_slow"][0, 0].mean() * (12 * 30.5 / 122.0)
    e_check2 = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", downhill=downhill, side_passes=True, bog_baseflow=VALUE["bog_bfi"], bog_baseflow_days=122.0)
    for _ in range(12):
        e_check2.year(year)
    total_annual = e_check2.sent[0, 0].sum()
    assert mean_slow_out / total_annual == pytest.approx(VALUE["bog_bfi"], rel=0.05)
    # Bog's own held water and depth are unaffected by bog_baseflow (both downhill=False and downhill=True, since split happens on exit to stream)
    np.testing.assert_allclose(got["bfi_tab"][2], got["straight"][2], rtol=1e-12)
    np.testing.assert_allclose(got["bfi_122"][2], got["straight"][2], rtol=1e-12)
    np.testing.assert_allclose(got["bfi_122"][3], got["straight"][3], rtol=1e-12)
    # Non-bog shut floor (tight mineral ground) ignores bog_baseflow and bog_baseflow_days
    p_tight = Places(["p"], ["lower_slope"], np.ones((1, 1)), np.ones((1, 1)), np.full((1, 1), 5.0), np.zeros((1, 1)), np.array([["loam"]]), tight=np.ones((1, 1), bool), to_channel=np.array([300.0]))
    e0 = Engine(p_tight, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=0.0)
    e1 = Engine(p_tight, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=VALUE["bog_bfi"], bog_baseflow_days=122.0)
    for _ in range(3):
        e0.year(year)
        e1.year(year)
    np.testing.assert_allclose(e1.sent, e0.sent, rtol=1e-12)
    assert e1.state["table"].item() == pytest.approx(e0.state["table"].item(), rel=1e-12)
    assert e1.state["bog_slow"].item() == 0.0
    # Input validation
    with pytest.raises(ValueError, match="bog_baseflow"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", bog_baseflow=0.2)
    with pytest.raises(ValueError, match="bog_baseflow"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=-0.1)
    with pytest.raises(ValueError, match="bog_baseflow"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=1.2)
    with pytest.raises(ValueError, match="bog_baseflow_days"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow_days=122.0)
    with pytest.raises(ValueError, match="bog_baseflow_days"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=0.2, bog_baseflow_days=0.0)
    with pytest.raises(ValueError, match="bog_baseflow_days"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=0.2, bog_baseflow_days=float("inf"))
    with pytest.raises(ValueError, match="bog_baseflow_days"):
        Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=0.2, bog_baseflow_days=float("nan"))
    # reshape conserves water when bog_slow store is active
    e_r = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, bog_baseflow=VALUE["bog_bfi"], bog_baseflow_days=122.0)
    for _ in range(3):
        e_r.year(year)
    assert e_r.state["bog_slow"].item() > 0.0
    e_r.reshape(soil_depth=np.full((1, 2), 0.7))
    e_r.year(year)
    assert np.abs(e_r.residual()).max() < 1e-7


def test_loose_peat_with_downward_sink_conserves_water_without_spill_last():
    """Loose peat over a leaking floor with spill_last=False never drives held water negative and keeps books closed."""
    one = np.ones((1, 1))
    p = Places(["p"], ["lower_slope"], one, one, 5 * one, 0 * one, np.array([["silt_loam"]]), bog=np.array([True]), to_channel=np.array([300.0]), slope=0.05 * one)
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", side_passes=True, spill_last=False)
    e._sink = np.full_like(e._sink, 5.0)  # strong downward leak that empties held in dry months
    year = {"tas": np.full((1, 1, 12), 10.0), "pr": np.array([[[80, 70, 50, 20, 10, 5, 5, 10, 30, 60, 80, 90.0]]]), "pet": np.array([[[10, 15, 30, 55, 80, 95, 95, 80, 50, 25, 12, 8.0]]])}
    for _ in range(3):
        e.year(year)
    assert e.state["held"].min() >= -1e-12
    assert np.abs(e.residual()).max() < 1e-7


def test_texture_capacity_respects_the_layer_and_peat():
    e, _ = _over_layer(20, depth=1.2, perch=0.4, split_soil=True, awc_structure="moderate")
    assert e.cap.item() == pytest.approx(51 + 0.9 * 160)
    assert e.cap_top.item() == pytest.approx(51 + 0.1 * 160)
    p = replace(PLACES, bog=np.array([False, True, False]), to_channel=np.array([np.nan, 300.0, np.nan]))
    e = Engine(p, ["detailed"], ["river"], ["off"], cover="grass", awc_structure="moderate", top_m=0.2)
    assert e.settings()["awc_structure"] == "moderate"
    assert e.cap[0, 2] == pytest.approx(39 + 0.9 * 72)
    assert e.cap_top[0, 2] == pytest.approx(26)
    np.testing.assert_allclose(e.cap[1], 1000 * VALUE["bog_held"] * p.soil_depth[1])
    for y in range(5):
        e.year(weather([-1]).year(y))
    assert np.abs(e.residual()).max() < 1e-7
    with pytest.raises(ValueError, match="awc_structure"):
        Engine(p, ["simple"], ["simple"], ["off"], awc_structure="typo")


def test_clay_first_keeps_names_and_the_river_lookup():
    from wold.engine.site import _places, clay_first

    assert clay_first("sand", "clay", 1) == "clay"
    assert clay_first("sand", "sand", 1) == "clay_loam"
    assert clay_first("sand", "sand", np.nan) == "sand"
    assert clay_first("sand", "clay", 0) == "sand"
    assert clay_first(None, "unknown", 1) is None
    names = ["hill", "riverbank", "floodplain"]
    textures = {"enum": ["sandy_loam", "clay_loam"]}
    m = {"classes": [{"name": k, "treeless": False, "wetness": 0} for k in names],
         "fields": dict.fromkeys(["texture_first", "texture_coarsest"], textures)}
    f = {"pr": np.full(12, 100.), "texture_first": 1, "texture_coarsest": 0,
         "site_fraction[class]": np.ones(3), "soil_depth[class]": np.ones(3),
         "height_over_stream[class]": np.ones(3)}
    rows = [("store", "cell", m, f)]
    with pytest.raises(ValueError, match="clay_named"):
        _places(rows, "clay_first", "mapped")
    f["clay_named"] = 1
    for rule, hill in (("named", "sandy_loam"), ("clay_first", "clay_loam")):
        p, _ = _places(rows, rule, "mapped")
        assert p.texture.tolist() == [[hill, "silt_loam", "silt_loam"]]


def test_mapped_depth_scales_mineral_slopes_and_keeps_river_and_peat():
    from wold.engine.site import _places, mapped_depth
    from wold.sources.ground import DEPTH_CLASS

    names = ["water", "riverbank", "floodplain", "lower_slope", "upper_slope"]
    d = np.array([0.0, 1.5, 1.5, 1.2, 0.9])
    np.testing.assert_allclose(mapped_depth(d, "shallow", "none_mapped", names), [0.0, 1.5, 1.5, 0.4, 0.3])
    np.testing.assert_allclose(mapped_depth(d, "intermediate", "till", names), [0.0, 1.5, 1.5, 0.8, 0.6])
    np.testing.assert_allclose(mapped_depth(d, "shallow", "peat", names), d)
    np.testing.assert_allclose(mapped_depth(d, "unknown", "none_mapped", names), d)
    m = {
        "classes": [{"name": k, "treeless": k == "water", "wetness": 0} for k in names],
        "fields": {
            "texture_first": {"enum": ["unknown", "loam"]},
            "texture_coarsest": {"enum": ["unknown", "loam"]},
            "superficial_class": {"enum": ["none_mapped", "peat"]},
            "bedrock_class": {"enum": ["unknown", "sandstone"]},
            "depth_class": {"enum": list(DEPTH_CLASS)},
        },
    }
    base = {
        "pr": np.full(12, 80.0), "texture_first": 1, "texture_coarsest": 1,
        "bedrock_class": 1, "superficial_class": 0,
        "site_fraction[class]": np.array([0.0, 0.1, 0.2, 0.4, 0.3]),
        "soil_depth[class]": d.copy(), "height_over_stream[class]": np.ones(5),
    }
    with pytest.raises(ValueError, match="depth_class"):
        _places([("store", "cell", m, base)], "named", "mapped", "mapped")
    with pytest.raises(ValueError, match="depth rule"):
        _places([("store", "cell", m, base)], "named", "mapped", "typo")
    mineral = base | {"depth_class": float(DEPTH_CLASS.index("shallow"))}
    peat = base | {"superficial_class": 1, "depth_class": float(DEPTH_CLASS.index("shallow"))}
    p_slope, _ = _places([("store", "min", m, mineral), ("store", "peat", m, peat)], "named", "mapped", "slope")
    p_mapped, _ = _places([("store", "min", m, mineral), ("store", "peat", m, peat)], "named", "mapped", "mapped")
    np.testing.assert_allclose(p_slope.soil_depth, [d, d])
    np.testing.assert_allclose(p_mapped.soil_depth[0], [0.0, 1.5, 1.5, 0.4, 0.3])
    np.testing.assert_allclose(p_mapped.soil_depth[1], d)
    # Combining peat_rule="hill" with depth_rule="mapped" leaves hill peat depth unscaled.
    wet_hill = mineral | {
        "pr": np.full(12, 110.0), "pet": np.full(12, 30.0), "slope": 6.0,
        "wetness[class]": np.array([1.0, 0.3, 0.4, 0.8, 0.1]),
    }
    p_hill, _ = _places([("store", "hill", m, wet_hill)], "named", "hill", "mapped")
    assert p_hill.bog[0, 3] and not p_hill.bog[0, 4]
    np.testing.assert_allclose(p_hill.soil_depth[0], [0.0, 1.5, 1.5, 1.2, 0.3])


def test_gley_rule_likely_attaches_share_and_preserves_default():
    from wold.engine import gley
    from wold.engine.site import _places, parted
    from wold.settings import mark
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS

    names = ["water", "riverbank", "floodplain", "lower_slope"]
    m = {
        "classes": [{"name": k, "treeless": k == "water", "wetness": 0.2} for k in names],
        "fields": {
            "texture_first": {"enum": ["unknown", "clay_loam"]},
            "texture_coarsest": {"enum": ["unknown", "clay_loam"]},
            "superficial_class": {"enum": ["none_mapped", "till", "peat"]},
            "bedrock_class": {"enum": ["unknown", "chalk", "mudstone_shale"]},
        },
    }
    pr, pet = np.full(12, 100.0), np.full(12, 20.0)
    common = {
        "pr": pr, "pet": pet, "texture_first": 1, "texture_coarsest": 1,
        "site_fraction[class]": np.array([0.0, 0.1, 0.2, 0.7]),
        "soil_depth[class]": np.array([0.0, 1.5, 1.5, 1.2]),
        "height_over_stream[class]": np.ones(4),
        "slope": 0.3,
    }
    flat_clay = common | {"superficial_class": 1, "bedrock_class": 2, "drift_unit": float(DRIFT_UNITS.index("clayey_till")), "rock_unit": float(ROCK_UNITS.index("mudstone_shale")), "part_slope": np.full(5, 0.005)}
    steep_chalk = common | {"superficial_class": 0, "bedrock_class": 1, "drift_unit": float(DRIFT_UNITS.index("none_mapped")), "rock_unit": float(ROCK_UNITS.index("chalk")), "part_slope": np.full(5, 0.4)}
    peat_cell = common | {"superficial_class": 2, "bedrock_class": 2, "drift_unit": float(DRIFT_UNITS.index("peat")), "rock_unit": float(ROCK_UNITS.index("mudstone_shale")), "part_slope": np.full(5, 0.005)}
    rows = [("store", "wet", m, flat_clay), ("store", "dry", m, steep_chalk), ("store", "peat", m, peat_cell)]
    ranks = gley.GleyRanks.of(
        np.array([[DRIFT_UNITS.index("clayey_till"), DRIFT_UNITS.index("none_mapped")]]),
        np.array([[ROCK_UNITS.index("mudstone_shale"), ROCK_UNITS.index("chalk")]]),
        np.broadcast_to(pr, (1, 2, 12)), np.broadcast_to(pet, (1, 2, 12)),
        np.array([[[0.2, 0.3, 0.4, 0.5, 0.6], [15.0, 18.0, 20.0, 22.0, 25.0]]]),
        np.ones((1, 2)),
    )
    p_none, _ = _places(rows, "named", "mapped", "slope", "none")
    assert p_none.gleyed is None
    assert mark(p_none) == mark(replace(p_none, gleyed=None))
    p_likely, _ = _places(rows, "named", "mapped", "slope", "likely", ranks)
    assert p_likely.gleyed is not None and p_likely.gleyed.shape == (3,)
    assert p_likely.gleyed[0] > p_likely.gleyed[1]
    assert np.isnan(p_likely.gleyed[2])
    assert np.array_equal(parted(p_likely, [(np.full(3, 0.5), 0.35, 1.0)]).gleyed, p_likely.gleyed, equal_nan=True)
    with pytest.raises(ValueError, match="gley rule"):
        _places(rows, "named", "mapped", "slope", "typo")
    with pytest.raises(ValueError, match="gley_ranks"):
        _places(rows, "named", "mapped", "slope", "none", ranks)
    with pytest.raises(ValueError, match="gley_ranks"):
        _places(rows, "named", "mapped", "slope", "likely", None)


def test_gravel_floor_opens_plains_by_rock_or_cover_only():
    from wold.engine.stream import gravel_floor

    p = Places(["a", "b", "c", "d"], ["floodplain", "lower_slope"], np.array([[0.2, 0.8]] * 3 + [[0.0, 1.0]]), np.ones((4, 2)), np.ones((4, 2)), np.zeros(4), np.full((4, 2), "silt_loam"), rock=["chalk", "mudstone_shale", "mudstone_shale", "chalk"])
    got = gravel_floor(p, ["alluvium", "river_terrace", "alluvium", "alluvium"])
    k = TEXTURES["silt_loam"][2]
    np.testing.assert_array_equal(got, [[k, 0], [k, 0], [0, 0], [0, 0]])
    with pytest.raises(ValueError, match="mapped cover"):
        gravel_floor(p, ["sand pit"] * 4)
    with pytest.raises(ValueError, match="bedrock"):
        gravel_floor(replace(p, rock=None), ["alluvium"] * 4)


def test_mounded_lifts_gravel_water_to_the_steady_strip_and_never_over_the_ground():
    from wold.engine.stream import mound, mounded

    flat = lambda v: np.full((6, 3, 12), float(v))  # noqa: E731
    half, under = np.array([50.0, 200.0, 50.0]), flat(1.5)
    under[:, 2] = np.inf  # no river
    got = mounded(under, flat(1.0), flat(0.02), half, 60.0)
    np.testing.assert_allclose(got[-1, :2], (1.5 - mound(1.0, 0.02, half[:2], 60.0))[:, None].repeat(12, 1))
    assert np.isinf(got[:, 2]).all()
    assert mounded(under, flat(1.0), flat(5.0), half, 60.0)[:, :2].max() == 0  # the rest seeps out
    dry = mounded(under, flat(-1.0), flat(0.0), half, 60.0)  # grass draws it under the river
    assert (dry[-1, :2] > 1.5).all()
    late = flat(0.0)
    late[1:] = 1.0  # a wide plain follows a wetter year slowly, and keeps its level over the new year
    wide = mounded(under, late, flat(0.0), np.full(3, 450.0), 60.0)[:, 0].ravel()
    assert (np.diff(wide[11:]) < 0).all()
    with pytest.raises(ValueError, match="one shape"):
        mounded(under, flat(1.0)[:1], flat(0.0), half)
