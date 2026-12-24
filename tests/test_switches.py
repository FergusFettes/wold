"""The experiment runner, on made-up places. Needs weald: uv run --with-editable <weald> pytest tests/test_switches.py"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("weald.ground.tiles", reason="needs a weald with a tile reader")
sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import switches  # noqa: E402
from test_engine import PET, PLACES, PR, TAS, record  # noqa: E402
from weald.taxa.library import load  # noqa: E402

from wold.engine import Engine, Weather, draw  # noqa: E402

LIB = load("british15+riparian")
ALPHA = 1 - np.asarray(LIB.arrays(["kdrtol"])["kdrtol"])
CASES = [("off", "simple", "off", "off"), ("simple", "simple", "simple", "on"), ("simple", "detailed", "off", "on")]
YEARS = 40


def ground(places, cases, seeds, patches=2, limits_yearly=False, points=None, **more):
    runs = [(c, s, k) for c in cases for s in seeds for k in range(patches)]
    p = replace(PLACES, **{k: getattr(PLACES, k)[places] for k in ("area", "soil_depth", "height", "wetness", "texture")},
                names=[PLACES.names[j] for j in places])
    rec = record()
    rec = replace(rec, **{k: getattr(rec, k)[:, places] for k in ("tas", "pr", "pet")})
    weather = Weather(TAS[places], PR[places], PET[places], rec, np.stack([draw(s + 1, 76, YEARS) for s in range(max(seeds) + 1)]),
                      np.array([s for _, s, _ in runs]), [c[0] for c, *_ in runs])
    engine = Engine(p, *([c[i] for c, *_ in runs] for i in (1, 2, 3)))
    fields = {"classes": [dict(flood_days=0.0, scour=0.0)] * 4, "base_status[class]": np.full(p.area.shape, 0.5),
              "elevation": np.zeros(len(places)), "cover": ["none"] * len(places), "rock": ["chalk"] * len(places), "hill_lift[class]": np.tile([0.0, 0.0, 0.1, 0.3], (len(places), 1))}
    g = switches.WoldGround(engine, weather, fields, 0.01, places, [s * 100 + k for _, s, k in runs], ALPHA, np.zeros(len(runs), bool), limits_yearly,
                            switches.held([dict(zip(("weather", "soil", "table", "canopy", "hold"), c, strict=False)) | {"seed": s, "patch": k} for c, s, k in runs]), points=points, **more)
    return g, runs


def grow(places, cases, seeds, patches=2, **climate):
    g, runs = ground(places, cases, seeds, patches, bool(climate))
    ba, stopped, stood, opened = switches.grow(g, LIB, YEARS, 0.02, "bins", 20, **climate)
    return g, runs, ba, stopped, stood


@pytest.fixture(scope="module")
def whole():
    return grow([0, 1, 2], CASES, [0, 1])


@pytest.mark.parametrize("places,cases,seeds", [([0, 1, 2], CASES, [1]), ([1], CASES, [0, 1]), ([2, 0], CASES[1:], [0, 1])])
def test_any_subset_grows_the_same_trees(whole, places, cases, seeds):
    g, runs, ba, *_ = whole
    h, some, part, *_ = grow(places, cases, seeds)
    rows = [next(i for i in range(len(g.j)) if (g.j[i], g.h[i]) == (places[j], k)) for j, k in zip(h.j, h.h, strict=True)]
    assert part.max() > 0
    np.testing.assert_array_equal(part, ba[:, rows][:, :, [runs.index(r) for r in some]])


def test_a_drought_counts_only_the_trees_it_met(whole):
    _, _, ba, stopped, stood = whole
    assert np.all(stopped <= stood) and stopped.max() > 0

    class Ground:
        stopped = []

    g, years = Ground(), 20

    class Run:
        """Trees stand in the even years only; droughts come in the years after none stood."""

        def run(self, span, seed, state):
            raw = np.zeros((len(span), 1, 1, 1, 1, len(switches.RAW)))
            raw[::2, ..., switches.RAW.index("ba")] = 1.0
            g.stopped += [np.full((1, 1, 1), y % 2 == 0) for y in span]
            return state, raw, np.ones((len(span), 1, 1, 1))

    old, switches.runner = switches.runner, lambda *a, **k: Run()
    try:
        _, stopped, stood, _ = switches.grow(g, None, years, 0.0, "bins", years)
    finally:
        switches.runner = old
    assert stopped.item() == 0 and stood.item() == pytest.approx(1e4 * years / 2)


def test_settling_needs_the_last_century_and_a_band_that_does_not_widen():
    late = np.array([10.0] * 70 + [100.0])
    assert np.isnan(switches.settling(late[:, None], np.array([10.0]), 0.05)[0])
    shift = np.array([10.0] * 60 + [30.0] * 11)
    assert switches.settling(shift[:, None], np.array([30.0]), 0.05)[0] == 600
    assert switches.settling(np.full((71, 1), 10.0), np.array([10.0]), 0.05)[0] == 0


def test_holding_every_signal_gives_the_average_years_trees_and_holding_one_does_not():
    at = ("simple", "off", "off")
    cases = [("off", *at, "none"), ("simple", *at, "none"), ("simple", *at, "drought+degree_days+cold+warm"), *(("simple", *at, k) for k in switches.SIGNALS)]
    _, runs, ba, *_ = grow([0, 1, 2], cases, [0], **switches.LIMITS["yearly"])
    of = lambda c: ba[:, :, [i for i, r in enumerate(runs) if r[0] == c]]  # noqa: E731
    np.testing.assert_array_equal(of(cases[2]), of(cases[0]))
    assert not np.array_equal(of(cases[1]), of(cases[0]))
    for c in cases[3:5]:
        assert not np.array_equal(of(c), of(cases[1]))


@pytest.mark.parametrize("limits", ["average", "yearly"])
def test_weald_refuses_to_run_years_in_bulk(whole, limits):
    from weald.run import runner

    if "yearly" not in Path(runner.__file__).read_text().split("def __init__")[1][:400]:
        pytest.skip("this weald has no guard")
    g = whole[0]
    g.limits_yearly = limits == "yearly"
    for chunk in (10, 2):
        with pytest.raises(ValueError, match="chunk=1"):
            switches.runner("bins", g, lib=LIB, observe="stand", seed_rain=0.02, chunk=chunk)
    switches.runner("bins", g, lib=LIB, observe="stand", seed_rain=0.02, chunk=1)


def test_gusts_reach_the_forest_only_when_asked():
    calm, _ = ground([0, 1], CASES, [0, 1])
    windy, runs = ground([0, 1], CASES, [0, 1], points=[("a", 450_000, 200_000), ("b", 220_000, 820_000)])
    assert "gust" not in calm.forcing(range(0, 1))
    f = windy.forcing(range(0, 1))
    assert f["gust"].shape == f["gust_50"].shape == (1, *windy.shape, 1)
    share = f["gust"][0, ..., 0] / f["gust_50"][0, ..., 0]
    seeds = np.array([s for _, s, _ in runs])
    for s in (0, 1):  # one storm for every place of a seed
        assert np.ptp(share[:, seeds == s]) < 1e-12
    assert (f["gust_50"] == f["gust_50"][:, :, :1]).all()


def test_flood_days_follow_the_winters_and_keep_their_mean():
    g, runs = ground([0, 1], CASES, [0], patches=1, flood_years=True)
    g.fixed["flood_days"] = np.full_like(g.fixed["flood_days"], 2.0)
    days = np.stack([g.forcing(range(y, y + 1))["flood_days"][0, ..., 0] for y in range(YEARS)])
    average = [c[0] == "off" for c, *_ in runs]
    assert (days[:, :, average] == 2).all() and days[:, :, ~np.array(average)].std() > 0.2
    assert g.floods.mean(0) == pytest.approx(1)


def test_flood_years_do_not_depend_on_what_each_run_takes_from_the_stream():
    p, rec = PLACES, record()
    w = Weather(TAS, PR, PET, rec, np.zeros((1, 1), int), np.zeros(1, int), ["simple"])
    by_run = np.full((8, len(p.names)), 0.5)
    np.testing.assert_array_equal(switches.floods(replace(p, near=by_run), w), switches.floods(p, w))


def test_flood_days_follow_the_stream_beside_a_place_unless_told_not_to():
    flows = np.random.default_rng(1).gamma(2.0, 100.0, (len(record().tas) + 1, 2, 12))
    a, _ = ground([0, 1], CASES, [0], flood_years=True, flows=flows)
    b, _ = ground([0, 1], CASES, [0], flood_years=True, flows=flows, flood_river=False)
    c, _ = ground([0, 1], CASES, [0], flood_years=True)
    assert a.flood_river and not b.flood_river and not c.flood_river
    np.testing.assert_allclose(a.floods, switches.flood_months(flows[:-1]).sum(-1))
    np.testing.assert_array_equal(b.floods, c.floods)
    assert a.floods.mean(0) == pytest.approx(1)


def test_flood_years_on_a_bog_are_those_of_its_ground_under_trees():
    w = Weather(TAS, PR, PET, record(), np.zeros((1, 1), int), np.zeros(1, int), ["simple"])
    bog = replace(PLACES, bog=np.array([False, True, False]))
    np.testing.assert_array_equal(switches.floods(bog, w), switches.floods(PLACES, w))


def test_the_trees_drought_index_can_come_from_the_old_evaporation():
    """Two engines under one stand of trees: the index is the second's, the water the first's. With the same weather in both nothing changes."""
    def run(first, second):
        g, _ = ground([0, 1], CASES[1:], [0])
        def pair(pet):
            w = g.w
            return Weather(w.tas, w.pr, pet, w.record, w.picks, w.sequence, w.level)
        g.w = pair(PET[[0, 1]] * first)
        if second is not None:
            twin, _ = ground([0, 1], CASES[1:], [0])
            g.dry = (twin.e, pair(PET[[0, 1]] * second))
        ba, *_ = switches.grow(g, LIB, 12, 0.02, "bins", 20)
        return ba, np.stack(g.index), np.stack(g.wetness)

    plain, same = run(1.0, None), run(1.0, 1.0)
    for a, b in zip(plain, same, strict=True):
        np.testing.assert_array_equal(a, b)
    split, both = run(0.8, 1.0), run(0.8, None)
    assert split[1].mean() < both[1].mean()  # the old form asks for more, so its index is the drier
    np.testing.assert_allclose(split[2][0], both[2][0])  # the first year, before the trees differ


def test_an_open_floor_feeds_a_plain_from_the_ground_below_and_only_where_it_is_open():
    flows = np.full((len(record().tas) + 1, 2, 12), 100.0)
    head = np.full(flows.shape, np.inf)
    head[:, 0] = 0.2
    h = 1

    def wet(head, open_):
        g, _ = ground([0, 1], CASES[1:2], [0], flows=flows, head=head)
        g.e = Engine(replace(g.e.places, habitats=["water", "floodplain", "mid_slope", "steep"], through=np.where(np.arange(4) == h, 150.0, 0.0) * np.array([[open_], [0.0]])),
                     ["simple"] * g.e.runs, ["limited"] * g.e.runs, ["on"] * g.e.runs, held_floodplain=True)
        for y in range(6):
            now = g.forcing(range(y, y + 1))
            g.accept(range(y, y + 1), {"crown_cover": np.zeros((*g.shape, 1))})
        assert np.abs(g.e.residual()).max() < 1e-6
        return {j: now["water_depth"][0][(g.j == j) & (g.h == h)] for j in (0, 1)}

    shut, open_ = wet(np.full(flows.shape, np.inf), 0.0), wet(head, 1.0)
    np.testing.assert_array_equal(shut[1], open_[1])
    assert np.abs(open_[0] - 0.2).mean() < 0.5 * np.abs(shut[0] - 0.2).mean()


def test_high_ground_on_a_plain_floods_in_fewer_years():
    days = {}
    for place in (None, 0.2, 0.5, 0.95):
        g, _ = ground([0, 1], [CASES[1]], [0], patches=1, flood_years=True, dry=None)
        g.fixed["flood_days"] = np.full_like(g.fixed["flood_days"], 2.0)
        if place is not None:
            g.stand_at(place)
            g.on_plain = np.arange(len(g.j)) == 0
        days[place] = np.stack([g.forcing(range(y, y + 1))["flood_days"][0, :, 0, 0] for y in range(YEARS)])
    for place in (0.2, 0.5, 0.95):
        np.testing.assert_array_equal(days[place][:, 1:], days[None][:, 1:])  # only the plain is told
    plain = {k: v[:, 0] for k, v in days.items()}
    np.testing.assert_array_equal(plain[0.2], plain[None])  # under its bank, so wet whenever the river is out; here it never is in the driest third of years
    for a, b in ((0.2, 0.5), (0.5, 0.95)):
        assert (plain[b] <= plain[a]).all() and plain[b].sum() < plain[a].sum()
    kept = plain[0.5] > 0
    np.testing.assert_array_equal(plain[0.5][kept], plain[None][kept])  # and for as long as the river is out
    assert plain[0.95].max() == 0
