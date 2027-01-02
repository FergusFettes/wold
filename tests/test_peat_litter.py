"""Litter of moss and of a bog's other plants."""

import numpy as np
import pytest

from wold.history import peat


def test_two_plants_that_rot_alike_are_one(monkeypatch):
    monkeypatch.setattr(peat, "PLANTS", ((0.55, 0.2, 1.0), (0.45, 0.2, 1.0)))
    tas, way, litter = np.tile(peat.MER_BLEUE, (3, 1)), np.array([0.05, 0.2, 0.6]), np.array([0.4, 0.5, 0.7])
    for left in peat._by_plant(tas, litter, way):
        assert left == pytest.approx(np.exp(-0.2 * peat.FRESH / litter * way), rel=1e-6)


def test_litter_rots_at_the_published_rate_where_that_was_set():
    moss, rest = peat._by_plant(peat.MER_BLEUE[None], np.array([0.5]), np.array([0.1]))
    t = [(1 / v - 1) / k for v, (_, k, _) in zip((moss, rest), peat.PLANTS, strict=True)]
    assert t[0] == pytest.approx(t[1])
    assert sum(a * np.log1p(k * t[0]) / k for a, k, _ in peat.PLANTS) == pytest.approx(0.1 * peat.FRESH / 0.5)


def test_moss_outlasts_other_litter_and_warmth_rots_both():
    cold, warm = (peat._by_plant(np.full((1, 12), t), np.array([0.5]), np.array([0.2])) for t in (6.0, 14.0))
    assert cold[0] > cold[1] and warm[0] > warm[1] and cold[0] > warm[0]


def test_empty_bog_exposes_the_column_without_adding_mineral_depth():
    # Two years, the second with half its months dry. Mineral soil keeps the annual rule.
    depths = np.full((2, 1, 4, 12), .1)
    depths[1, 0, :, 6:] = np.array([1., 5., 5., 5.])[:, None]
    path, exposed = peat._exposure(np.array([[.12, .12, .6, 0.]]), depths)
    np.testing.assert_allclose(path[0], .1)
    np.testing.assert_allclose(path[1, 0], [.2, .2, .35, 2.55])
    np.testing.assert_allclose(exposed[0], [.25, .25, .25, .5])
    assert peat.thicken(.12, path[:, 0, 0], 8., 100, exposed=.25) < peat.thicken(.12, path[:, 0, 0], 8., 100, exposed=0.)


def test_no_peat_gathers_over_the_limit_and_what_is_there_rots_on():
    water = np.full((2, 2), 0.05)
    grown = peat.thicken(np.array([0.0, 1.0]), water, 8.0, 100, gathers=1.0)
    none = peat.thicken(np.array([0.0, 1.0]), water, 8.0, 100, gathers=np.array([False, False]))
    assert none[0] == 0 and 0.98 < none[1] < 1.0 < grown[1]


def _hill(**kw):
    one = np.ones((2, 1))
    return peat.Places(["a", "b"], ["lower_slope"], one, 0.5 * one, 20 * one, 0 * one, np.full((2, 1), "sandy_loam"), slope=0.05 * one, to_channel=np.full(2, 280.0), **kw)


def _air(age):
    wave = -np.cos((np.arange(12) - 0.5) / 6 * np.pi)
    ask = np.maximum(1 + wave, 0.05)
    tas = np.stack([8 + 5 * wave, 11 + 5 * wave])  # warmest months of 12.8 and 15.8 degC
    return {"tas": tas, "pr": np.full((2, 12), 1200 / 12), "pet": np.tile(510 * ask / ask.sum(), (2, 1))}


def test_a_layer_that_shuts_and_a_warmest_month_act_on_a_bog_run():
    run = lambda **kw: peat.bogs(_hill(perch=np.full((2, 1), 0.35), perch_leak=np.full((2, 1), 0.2)), _air, every=1000, years=4, **kw)[0][-1, 0]  # noqa: E731
    usual = run()
    assert np.array_equal(usual, run(closes=0.0, warmest=np.inf))
    limited = run(warmest=peat.BLANKET_WARMEST)
    assert limited[0] == usual[0] > 0 and limited[1] == 0 < usual[1]
    assert (run(closes=0.05) >= usual).all()
    with pytest.raises(ValueError, match="closes"):
        peat.bogs(_hill(), _air, closes=0.05)
    with pytest.raises(ValueError, match="closes"):
        peat.bogs(_hill(perch_leak=np.full((2, 1), 0.2)), _air, closes=0.05)
    # given > 0 with closes reduces perch_leak before the first century too
    start_closed = peat.bogs(_hill(perch=np.full((2, 1), 0.35), perch_leak=np.full((2, 1), 1.0)), _air, every=1000, years=4, given=0.04, closes=0.05)[0][0, 0]
    start_open = peat.bogs(_hill(perch=np.full((2, 1), 0.35), perch_leak=np.full((2, 1), 1.0)), _air, every=1000, years=4, given=0.04, closes=0.0)[0][0, 0]
    assert (start_closed >= start_open).all() and (start_closed > start_open).any()


def test_side_k_and_clogs_drain_slopes_and_match_the_engine_mark():
    from wold.engine import Engine
    from wold.settings import mark

    base = _hill(tight=np.ones((2, 1), bool))
    fast = _hill(tight=np.ones((2, 1), bool), slab_k=np.full((2, 1), peat.HILL_K))
    assert mark(base) == mark(_hill(tight=np.ones((2, 1), bool), slab_k=None))
    assert mark(base) != mark(fast)
    # Fast sideways conductivity drains a sloped tight slab deeper than texture conductivity
    k = {a: v[None] for a, v in _air(0).items()}
    d_base = Engine(base, ["detailed"], ["simple"], ["off"], cover="grass").year(k)["water_depth"][0, :, 0].mean(-1)
    d_fast = Engine(fast, ["detailed"], ["simple"], ["off"], cover="grass").year(k)["water_depth"][0, :, 0].mean(-1)
    assert (d_fast > d_base).all()
    # In peat.bogs, side_k + clogs dries out steep ground, clayey keeps core*CORE_SCALE, and water is conserved
    steep = _hill(tight=np.ones((2, 1), bool))
    steep.slope = np.full((2, 1), 0.35)
    steep.to_channel = np.full(2, 60.0)
    plain, lost0 = peat.bogs(steep, _air, every=1000, years=4)
    drained, lost1 = peat.bogs(steep, _air, every=1000, years=4, side_k=peat.HILL_K, clogs=peat.CLOG_YR, clayey=np.array([False, True]))
    assert lost0 < 1e-7 and lost1 < 1e-7
    assert drained[-1, 0, 0] < plain[-1, 0, 0]  # non-clayey drains much faster and grows less bog
    assert drained[-1, 0, 1] > drained[-1, 0, 0]  # clayey stays slower than HILL_K * exp(age/clogs)
    # clayey also applies when side_k is set with clogs=0
    k_noclog = peat._hill_k(steep, peat.HILL_K, 0.0, np.array([False, True]), 0)
    assert k_noclog[0, 0] == pytest.approx(peat.HILL_K) and k_noclog[1, 0] < peat.HILL_K
    # Per-place clogs keeps side_k fixed through time where clogs == 0 without forcing core*CORE_SCALE
    per_place = np.array([peat.CLOG_YR, 0.0])
    k_early = peat._hill_k(steep, peat.HILL_K, per_place, None, peat.START)
    k_today = peat._hill_k(steep, peat.HILL_K, per_place, None, 0)
    assert k_early[0, 0] > peat.HILL_K and k_early[1, 0] == pytest.approx(peat.HILL_K)
    np.testing.assert_allclose(k_today, peat.HILL_K)
    per_clog_bog, lost_pc = peat.bogs(steep, _air, every=1000, years=4, side_k=peat.HILL_K, clogs=per_place)
    assert lost_pc < 1e-7 and per_clog_bog[-1, 0, 1] >= per_clog_bog[-1, 0, 0]
    # Validation guards
    with pytest.raises(ValueError, match="clogs"):
        peat.bogs(steep, _air, clogs=peat.CLOG_YR)
    with pytest.raises(ValueError, match="clogs"):
        peat.bogs(steep, _air, side_k=peat.HILL_K, clogs=np.array([peat.CLOG_YR, -1.0]))
    with pytest.raises(ValueError, match="clogs"):
        peat.bogs(steep, _air, side_k=peat.HILL_K, clogs=np.array([peat.CLOG_YR, 0.0, 0.0]))
    with pytest.raises(ValueError, match="side_k"):
        peat.bogs(steep, _air, side_k=0.0)
    with pytest.raises(ValueError, match="slab_k"):
        Engine(_hill(tight=np.ones((2, 1), bool), slab_k=np.zeros((2, 1))), ["detailed"], ["simple"], ["off"])


def test_the_cool_rules_reach_a_national_run(tmp_path):
    from wold.history import nation

    n, one = 2, np.ones((2, 1))
    k, at = _air(0), np.array([[600, 300], [600, 301]])
    p = dict(area=one, soil_depth=0.5 * one, height=5 * one, wetness=0 * one, to_channel=np.full(n, 280.0), slope=0.02 * one, tight=np.ones((n, 1), bool), texture=np.full((n, 1), "sandy_loam"))
    change = np.stack([np.zeros((13, 12, 63, 34)), *np.ones((2, 13, 12, 63, 34))])
    np.savez(tmp_path / "in.npz", at=at, **{f"p_{a}": v for a, v in p.items()}, **{f"k_{a}": v for a, v in k.items()}, k_sun=k["pet"], change=change, floodplain=np.zeros(n))
    grow = lambda rules: nation.whole((tmp_path / "in.npz", np.arange(n), 1, 1, dict(rules, sea=False)))[1][-1, 0]  # noqa: E731
    usual, cool = grow(peat.RULES["standard"]), grow(peat.RULES["cool"])
    assert cool[0] == usual[0] > peat.BOG_M and cool[1] == 0 < usual[1]


def test_grown_peat_is_prepared_and_run_on_one_evaporation(tmp_path, monkeypatch):
    """Ground that can carry off the rain left over by warmth may not by the sun. One file, one evaporation, for the water and for the ground."""
    from wold.history import nation, start

    f = {"tas": np.full((1, 1, 12), 8.0), "pr": np.full((1, 1, 12), 100.0), "pet": np.full((1, 1, 12), 60.0), "slope": np.full((1, 1), 2.0), "bedrock_class": np.ones((1, 1)), "superficial_class": np.zeros((1, 1)),
         "site_fraction[class]": np.full((1, 1, 3), 1 / 3), "elevation": np.full((1, 1), 300.0)}  # fmt: skip
    between = (1200 - 660) / 365.25 / 1000  # m a day: over what is left by warmth, 480 mm, under what is left by the sun, 600
    monkeypatch.setattr(start, "before", lambda store: f)
    monkeypatch.setattr(start, "to_channel", lambda lines, at: np.full(len(at), 100.0))
    monkeypatch.setattr(start, "transmissivity", lambda ground: np.full(1, between * 200 / np.tan(np.radians(2.0))))
    monkeypatch.setattr(nation, "fetch", lambda *a: type("T", (), {"fields": f})())
    monkeypatch.setattr(nation.Raw, "default", lambda download: None)
    monkeypatch.setattr(nation, "sunny", lambda *a: np.full((1230, 660, 12), 50.0))
    monkeypatch.setattr(nation, "lattice", lambda *a: np.ones(1))
    a, b = str(tmp_path / "warmth.npz"), str(tmp_path / "sun.npz")
    nation.prepare("store", "lines", a)
    nation.prepare("store", "lines", b, "sun")
    a_, b_ = np.load(a), np.load(b)
    assert not a_["p_tight"].any() and b_["p_tight"].all()
    assert "evaporation" not in a_ and str(b_["evaporation"]) == "sun" and (a_["k_pet"] == 60).all() and (b_["k_pet"] == 50).all() and (a_["k_sun"] == 50).all()
    for path, say in ((a, "reckoned by warmth"), (b, "one evaporation")):
        with pytest.raises(ValueError, match=say):
            nation.run(path, "out.npz", "1", "1", "2")
    with pytest.raises(ValueError, match="warmth, sun"):
        nation.prepare("store", "lines", a, "hargreaves")


def test_asymptotic_clogging_and_lateral_spread():
    # Asymptotic clogging matches side_k at age=0, exceeds it at START, and relaxes faster in mid-Holocene than pure exp
    steep = _hill(tight=np.ones((2, 1), bool))
    k_now = peat._hill_k(steep, peat.HILL_K, peat.CLOG_ASYMP_YR, None, 0, clog_ratio=peat.CLOG_RATIO)
    k_mid = peat._hill_k(steep, peat.HILL_K, peat.CLOG_ASYMP_YR, None, 5000, clog_ratio=peat.CLOG_RATIO)
    k_exp = peat._hill_k(steep, peat.HILL_K, peat.CLOG_YR, None, 5000, clog_ratio=0.0)
    k_start = peat._hill_k(steep, peat.HILL_K, peat.CLOG_ASYMP_YR, None, peat.START, clog_ratio=peat.CLOG_RATIO)
    np.testing.assert_allclose(k_now, peat.HILL_K)
    assert (k_start > k_mid).all() and (k_mid > k_now).all() and (k_mid < k_exp).all()

    # Creep rate slows with steeper slopes and higher latitude, speeds with fines
    assert peat.creep_rate(2.0, 40.0, 56.0) > peat.creep_rate(10.0, 40.0, 56.0) > 0
    assert peat.creep_rate(3.0, 60.0, 56.0) > peat.creep_rate(3.0, 10.0, 56.0)



def _spread_pair():
    # Coupled 2-part spread: wet flat part 0 initiates bog and creeps into steeper/drier part 1 when eligible, conserving water
    one = np.ones((2, 1))
    pair = peat.Places(
        ["wet0", "dry1"],
        ["lower_slope"],
        one,
        0.5 * one,
        20 * one,
        0 * one,
        np.full((2, 1), "sandy_loam"),
        slope=np.array([[0.01], [0.25]]),
        to_channel=np.array([300.0, 60.0]),
        tight=np.array([[True], [True]]),
    )
    cool_air = lambda age: {k: np.tile(v[:1], (2, 1)) for k, v in _air(age).items()}  # noqa: E731
    return pair, cool_air


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_timed_spread_on_a_wet_hollow_and_dry_slope(seed):
    pair, climate = _spread_pair()
    for timed, arrival in [(False, 10), (True, 11)]:
        bog, lost = peat.bogs(
            pair, climate, seed=seed, every=100, years=4, side_k=peat.HILL_K,
            clogs=peat.CLOG_ASYMP_YR, clog_ratio=peat.CLOG_RATIO,
            spread_parts=2, spread_rate=0.05, spread_step=50.,
            spread_once=True, spread_timed=timed,
        )
        assert lost < 1e-7
        assert (bog[:, 0] >= peat.BOG_M).any(axis=0).all()
        before, after = bog[:2, 0, 0]
        assert round(100 * (peat.BOG_M - before) / (after - before)) == [4, 20, 19][seed]
        np.testing.assert_array_equal((bog[:, 0] >= peat.BOG_M).argmax(axis=0), [1, arrival])


def test_spread_waits_for_distance_and_respects_the_mask():
    pair, cool_air = _spread_pair()
    no_spread, lost0 = peat.bogs(pair, cool_air, every=500, years=4, side_k=peat.HILL_K, clogs=peat.CLOG_ASYMP_YR, clog_ratio=peat.CLOG_RATIO)
    options = dict(
        every=500, years=4, side_k=peat.HILL_K, clogs=peat.CLOG_ASYMP_YR,
        clog_ratio=peat.CLOG_RATIO, spread_parts=2,
        spread_rate=np.array([0.05, 0.05]), spread_step=np.array([50.0, 50.0]),
    )
    with_spread, lost1 = peat.bogs(pair, cool_air, **options)
    blocked, lost2 = peat.bogs(pair, cool_air, spread_on=np.array([True, False]), **options)

    def marginal(age):
        air = cool_air(age)
        air["pr"][1] = 520 / 12
        return air

    renewed, lost4 = peat.bogs(pair, marginal, **options)
    once, lost3 = peat.bogs(pair, marginal, spread_once=True, **options)
    assert max(lost3, lost4) < 1e-7
    np.testing.assert_array_equal(once[:2], renewed[:2])
    assert once[1, 0, 1] == peat.BOG_M
    assert once[-1, 0, 1] < peat.BOG_M <= renewed[-1, 0, 1]
    with pytest.raises(ValueError, match="spread_parts"):
        peat.bogs(pair, cool_air, spread_once=True)
    np.testing.assert_array_equal(with_spread[0], no_spread[0])
    assert lost0 < 1e-7 and lost1 < 1e-7 and lost2 < 1e-7
    assert with_spread[-1, 0, 1] >= peat.BOG_M and with_spread[-1, 0, 1] > no_spread[-1, 0, 1]
    np.testing.assert_allclose(blocked, no_spread)

    # Validation guards
    with pytest.raises(ValueError, match="clog_ratio"):
        peat.bogs(pair, cool_air, side_k=peat.HILL_K, clog_ratio=peat.CLOG_RATIO)
    with pytest.raises(ValueError, match="clog_ratio"):
        peat.bogs(pair, cool_air, side_k=peat.HILL_K, clogs=peat.CLOG_ASYMP_YR, clog_ratio=0.5)
    with pytest.raises(ValueError, match="spread_parts"):
        peat.bogs(pair, cool_air, spread_parts=3, spread_rate=np.ones(2), spread_step=np.ones(2))
    with pytest.raises(ValueError, match="spread_parts"):
        peat.bogs(pair, cool_air, spread_rate=np.ones(2))
    with pytest.raises(ValueError, match="raw_k"):
        peat.bogs(pair, cool_air, raw_k=-0.1)
    with pytest.raises(ValueError, match="raw_k"):
        peat.bogs(pair, cool_air, raw_k=peat.SEDGE_K, by_plant=True)


def test_raw_k_slows_mineral_initiation_only_and_spread_carries_leftover_time():
    # raw_k slows accumulation on bare mineral soil (< BOG_M) and stops acting once bog >= BOG_M
    water = np.full((2, 2), 0.05)
    mineral = np.array([0.0, 0.25])
    plain = peat.thicken(mineral, water, 8.0, 100)
    slow = peat.thicken(mineral, water, 8.0, 100, raw_k=peat.SEDGE_K)
    assert slow[0] < plain[0]
    np.testing.assert_allclose(slow[1], plain[1])
    np.testing.assert_allclose(peat.thicken(mineral, water, 8.0, 100, raw_k=0.0), plain)

    # 3-part spread carries only remaining time after part 1 crosses (no free full-interval chaining)
    one = np.ones((3, 1))
    tri = peat.Places(
        ["wet0", "mid1", "dry2"],
        ["lower_slope"],
        one,
        0.5 * one,
        20 * one,
        0 * one,
        np.full((3, 1), "sandy_loam"),
        slope=np.array([[0.005], [0.35], [0.35]]),
        to_channel=np.array([300.0, 50.0, 50.0]),
        tight=np.ones((3, 1), bool),
    )
    cool_air = lambda age: {k: np.tile(v[:1], (3, 1)) for k, v in _air(age).items()}  # noqa: E731
    # Rate 0.06 m/yr over 50 m takes 833.3 yr per fifth -> part 0 initiates in step 0 (0..1000 yr),
    # part 1 crosses at 833.3 yr with 166.7 yr left (10 m into part 2), so part 2 must NOT arrive in step 0;
    # without the leftover-time cap it would chain across both fifths in step 0.
    b1000, lost = peat.bogs(
        tri, cool_air, every=1000, years=4, side_k=peat.HILL_K, clogs=peat.CLOG_ASYMP_YR, clog_ratio=peat.CLOG_RATIO,
        spread_parts=3, spread_rate=np.full(3, 0.06), spread_step=np.full(3, 50.0), spread_once=True,
    )
    assert lost < 1e-7
    assert b1000[0, 0, 0] >= peat.BOG_M and b1000[0, 0, 1] == peat.BOG_M and b1000[0, 0, 2] < peat.BOG_M
    assert b1000[1, 0, 2] >= peat.BOG_M


def test_replenished_middle_part_passes_interval_time_downstream():
    # With spread_once=False, a previously crossed middle fifth that loses its peat below BOG_M
    # and is replenished must still pass `dt` onward so part 2 can receive bog.
    one = np.ones((3, 1))
    tri = peat.Places(
        ["wet0", "marginal1", "dry2"],
        ["lower_slope"],
        one,
        0.5 * one,
        20 * one,
        0 * one,
        np.full((3, 1), "sandy_loam"),
        slope=np.array([[0.01], [0.25], [0.25]]),
        to_channel=np.array([300.0, 60.0, 60.0]),
        tight=np.ones((3, 1), bool),
    )

    def marginal_mid(age):
        air = {k: np.tile(v[:1], (3, 1)) for k, v in _air(age).items()}
        air["pr"][1] = 520 / 12  # pr > pet (510 mm), yet marginal1 loses peat below BOG_M each step
        return air

    opts = dict(
        every=500, years=4, side_k=peat.HILL_K, clogs=peat.CLOG_ASYMP_YR, clog_ratio=peat.CLOG_RATIO,
        spread_parts=3, spread_rate=np.full(3, 0.05), spread_step=np.full(3, 50.0),
    )
    renewed, lost0 = peat.bogs(tri, marginal_mid, spread_once=False, **opts)
    once, lost1 = peat.bogs(tri, marginal_mid, spread_once=True, **opts)
    assert max(lost0, lost1) < 1e-7
    # Step 1 (1,000 yr): part 1 crosses at 50 m exactly (leftover = 0) and arrives at BOG_M.
    assert renewed[1, 0, 1] == peat.BOG_M and renewed[1, 0, 2] < peat.BOG_M
    # Step 2 (1,500 yr): part 1 loses peat without replenishment (proving had_bog[1] is False),
    # while with spread_once=False it is replenished and passes dt=500 yr to part 2 (25 m of 50 m).
    assert once[2, 0, 1] < peat.BOG_M and renewed[2, 0, 1] == peat.BOG_M and renewed[2, 0, 2] < peat.BOG_M
    # Step 3 (2,000 yr): after a second replenished step, part 2 crosses 50 m and receives bog,
    # whereas spread_once=True leaves part 2 without bog.
    assert renewed[3, 0, 2] >= peat.BOG_M and renewed[-1, 0, 2] >= peat.BOG_M
    assert once[3, 0, 2] < peat.BOG_M and once[-1, 0, 2] < peat.BOG_M


@pytest.mark.parametrize("bound", [False, True])
def test_monthly_rot_pairs_exposure_with_its_own_temperature(bound):
    column = np.array([[.2, .2, .0]])
    depths = np.full((2, 1, 3, 12), .1)
    depths[1, 0, 0, :6] = .6
    depths[1, 0, 1:, 6:] = .6
    water, air = peat._exposure(column, depths, monthly=True, bound_peat=bound)
    np.testing.assert_allclose(water[1, 0], [.2, .2, .35] if bound else [.35] * 3)
    np.testing.assert_allclose(air[0, 2], .5)
    months = np.repeat([16., 4.], 6)
    end = peat.thicken(column, water, 10., 1, exposed=air, rot_months=months, gathers=0.)
    wet = peat.ROT * peat.warmth(months).mean()
    extra = (peat.OXIC - peat.ROT) * peat.warmth(np.array([16., 4.])) / 4
    np.testing.assert_allclose(end[0, :2], .2 * np.exp(-wet - extra))
    assert end[0, 0] < end[0, 1]
    with pytest.raises(ValueError, match="twelve"):
        peat.thicken(column, water, 10., 1, rot_months=months)


@pytest.mark.parametrize("bound", [False, True])
def test_monthly_rot_reaches_bogs_without_changing_water_balance(bound):
    options = dict(every=1000, years=2, runs=2, given=.3, bound_peat=bound)
    annual, _ = peat.bogs(_hill(), _air, **options)
    monthly, loss = peat.bogs(_hill(), _air, monthly_rot=True, **options)
    assert loss < 1e-7
    assert np.isfinite(monthly).all() and np.any(monthly != annual)


def test_local_establishment_limits_spread_to_time_after_crossing(monkeypatch):
    # In 100 years the source grows from zero to twice the threshold.
    # At 1 m/year it can reach 50 m exactly, but cannot reach 51 m.
    one = np.ones((3, 1))
    tri = peat.Places(
        ["source", "middle", "end"], ["lower_slope"], one, 0.5 * one,
        20 * one, 0 * one, np.full((3, 1), "sandy_loam"), to_channel=np.full(3, 50.),
    )

    def climate(age):
        return {k: np.tile(v[:1], (3, 1)) for k, v in _air(age).items()}

    def grow(middle, distance, timed=True, band=0, wet=1):
        def local(depth, *args, **kwargs):
            return depth + peat.BOG_M * np.array([2, middle, 0])

        monkeypatch.setattr(peat, "thicken", local)
        bog, lost = peat.bogs(
            tri, climate, every=100, years=1, spread_parts=3, spread_once=True,
            start_band=band, warmest=climate(0)["tas"].max() + 1,
            spread_timed=timed, spread_wet=wet, spread_rate=1., spread_step=[1., 20., distance],
        )
        assert lost < 1e-7
        return bog[0, 0, 2]

    assert grow(0, 31, timed=False) == peat.BOG_M
    # One degree below the limit in a two-degree band halves both speeds.
    # The front has 50 years to cover 25 m, including the first 20 m.
    assert grow(0, 5, band=2) == peat.BOG_M
    assert grow(0, 6, band=2) == 0
    assert grow(0, 30) == peat.BOG_M
    assert grow(0, 31) == 0
    # Local growth in the middle reaches the threshold at year 100 or 50.
    # The incoming front gets there at year 70. The earlier event wins.
    assert grow(1, 30) == peat.BOG_M
    assert grow(1, 31) == 0
    assert grow(2, 50) == peat.BOG_M
    assert grow(2, 51) == 0
    # Twice the progress for all 50 available years, including carry.
    monkeypatch.setattr(peat, "_wet_progress", lambda depths, eligible, factor: factor)
    assert grow(0, 80, wet=2) == peat.BOG_M
    assert grow(0, 81, wet=2) == 0
    with pytest.raises(ValueError, match="spread_parts"):
        peat.bogs(tri, climate, spread_timed=True)


def test_start_band_scales_only_new_bog_litter():
    pair, climate = _spread_pair()
    limit = climate(0)["tas"].max() + 1

    def first(band, given):
        depths, lost = peat.bogs(pair, climate, every=100, years=1, warmest=limit,
                                 start_band=band, given=given)
        assert lost < 1e-7
        return depths[0]

    full = first(0, 0)
    assert full.max() > 0
    np.testing.assert_allclose(first(2, 0), full / 2)
    np.testing.assert_array_equal(first(2, peat.BOG_M), first(0, peat.BOG_M))
    for band in (-1, np.nan, np.inf, 1):
        with pytest.raises(ValueError, match="start_band"):
            peat.bogs(pair, climate, start_band=band)


def test_wet_progress_counts_only_eligible_part_years_within_each_run():
    eligible = np.array([[True, True, False], [False, False, False]])
    depths = np.array([
        [[0, peat.LITTER_M, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0]],
        [[0, 0, 1, 1, 1, 1], [0, 1, 0, 0, 0, 0]],
    ])
    # All four wet in run zero, one of four wet in run one. Empty group is neutral.
    np.testing.assert_array_equal(peat._wet_progress(depths, eligible, 4.), [[4, 1], [.5, 1]])


def test_wet_spread_needs_parts_and_valid_factor():
    pair, climate = _spread_pair()
    for factor in (0.5, np.nan, np.inf, 2):
        with pytest.raises(ValueError, match="spread_wet"):
            peat.bogs(pair, climate, spread_wet=factor)


@pytest.mark.parametrize("retreat", [-1, np.nan, np.inf, 1])
def test_retreat_needs_single_arrival_and_finite_nonnegative_rate(retreat):
    pair, climate = _spread_pair()
    with pytest.raises(ValueError, match="spread_retreat"):
        peat.bogs(pair, climate, spread_parts=2, spread_step=1, spread_rate=1,
                  spread_once=retreat != 1, spread_retreat=retreat)


def test_dry_receiver_loses_distance_without_debt(monkeypatch):
    pair, climate = _spread_pair()
    # 100 m ahead, then two dry centuries at -50 m each, then wet again.
    # The dry source must have no effect on the receiving part's speed.
    original = peat.Engine.year

    def year(engine, weather):
        result = original(engine, weather)
        result["water_depth"][:, 0] = 1
        result["water_depth"][:, 1] = next(receiver, 0)
        return result

    def source_only(depth, *args, **kwargs):
        return np.broadcast_to([peat.BOG_M, 0.], depth.shape).copy()

    monkeypatch.setattr(peat.Engine, "year", year)
    monkeypatch.setattr(peat, "thicken", source_only)
    for retreat, arrival in [(0, 1), (.5, 4), (1, 4)]:
        receiver = iter([0, 1, 1])
        bog, loss = peat.bogs(pair, climate, every=100, years=1, spread_parts=2,
                              spread_step=150, spread_rate=1, spread_once=True,
                              spread_retreat=retreat)
        assert loss < 1e-7
        np.testing.assert_array_equal(np.flatnonzero(bog[:, 0, 1]), [arrival])


def test_retreat_on_dry_slope_with_modelled_water():
    pair, climate = _spread_pair()
    options = dict(every=100, years=4, side_k=peat.HILL_K, clogs=peat.CLOG_ASYMP_YR,
                   clog_ratio=peat.CLOG_RATIO, spread_parts=2, spread_rate=.05,
                   spread_step=50., spread_once=True, spread_timed=True)
    # Count only the receiving slope for spread_wet. The source grows locally.
    for wet, retreat, arrival in [(1, 0, 11), (2, 0, 21), (1, .5, None), (1, 1, None)]:
        bog, lost = peat.bogs(pair, climate, spread_on=[False, True], spread_wet=wet, spread_retreat=retreat, **options)
        assert lost < 1e-7
        assert (bog[:, 0, 0] >= peat.BOG_M).any()
        hits = np.flatnonzero(bog[:, 0, 1] >= peat.BOG_M)
        assert (hits[0] if hits.size else None) == arrival


def test_monthly_retreat_uses_dry_month_fraction_and_validates(monkeypatch):
    pair, climate = _spread_pair()
    with pytest.raises(ValueError, match="spread_retreat_monthly"):
        peat.bogs(pair, climate, spread_parts=2, spread_step=1, spread_rate=1, spread_once=True, spread_retreat_monthly=True)

    # Receiver has 6 months at 0.0 m and 6 months at 0.4 m -> annual mean 0.2 m <= LITTER_M (0.3 m),
    # so annual retreat sees 0 dry years while monthly retreat sees 50% dry months.
    original = peat.Engine.year

    def year(engine, weather):
        result = original(engine, weather)
        result["water_depth"][:, 1, :, :6] = 0.0
        result["water_depth"][:, 1, :, 6:] = 0.4
        return result

    def source_only(depth, *args, **kwargs):
        return np.broadcast_to([peat.BOG_M, 0.0], depth.shape).copy()

    monkeypatch.setattr(peat.Engine, "year", year)
    monkeypatch.setattr(peat, "thicken", source_only)
    opts = dict(every=100, years=1, spread_parts=2, spread_step=150.0, spread_rate=1.0, spread_once=True, spread_retreat=0.5)
    ann, loss_a = peat.bogs(pair, climate, spread_retreat_monthly=False, **opts)
    mon, loss_m = peat.bogs(pair, climate, spread_retreat_monthly=True, **opts)
    assert max(loss_a, loss_m) < 1e-7
    # Annual: net = 1.0 (100 m/century) -> arrives at step 1 (200 m >= 150 m).
    # Monthly: dry=0.5 -> net = 1 - 1.5*0.5 = 0.25 (25 m/century) -> arrives at step 5 (150 m).
    assert np.flatnonzero(ann[:, 0, 1] >= peat.BOG_M)[0] == 1
    assert np.flatnonzero(mon[:, 0, 1] >= peat.BOG_M)[0] == 5


def test_per_place_asymptotic_clogs_and_by_plant_spread():
    pair, climate = _spread_pair()
    per_place = np.array([0.0, peat.CLOG_ASYMP_YR])
    k_early = peat._hill_k(pair, peat.HILL_K, per_place, None, peat.START, clog_ratio=peat.CLOG_RATIO)
    k_today = peat._hill_k(pair, peat.HILL_K, per_place, None, 0, clog_ratio=peat.CLOG_RATIO)
    assert k_early[0, 0] == pytest.approx(peat.HILL_K) and k_early[1, 0] > peat.HILL_K
    np.testing.assert_allclose(k_today, peat.HILL_K)
    bog, lost = peat.bogs(
        pair, climate, every=500, years=4, side_k=peat.HILL_K, clogs=per_place,
        clog_ratio=peat.CLOG_RATIO, by_plant=True, spread_parts=2,
        spread_rate=0.05, spread_step=50.0, spread_once=True, spread_timed=True,
    )
    assert lost < 1e-7 and np.isfinite(bog).all() and (bog[-1, 0] >= peat.BOG_M).all()
