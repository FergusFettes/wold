"""The scorer of wet ground, on a made map whose answer is worked out by hand."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from wet_pixels import land_of, lift, tally  # noqa: E402


def made():
    """100 pixels: 15 of lake, 10 of sea, 10 missing, 3 of stream, 2 of peat, and 60 of land to be judged."""
    n = 100
    kind, z, hand = np.full(n, 4, "uint8"), np.full(n, 20.0), np.full(n, 8.0, "float32")
    channel, peat = np.zeros(n, bool), np.zeros(n, bool)
    kind[60:85] = 0  # lake and sea, at no height over the stream
    hand[60:85], z[75:85] = 0.0, -1.0
    kind[85:90], z[90:95], hand[85:95] = 255, np.nan, -9999.0  # missing in the habitats, and in the heights
    channel[95:98], peat[98:] = True, True
    hand[95:] = 0.0
    hand[:12] = 0.02  # the lowest fifth of the land
    fen = np.zeros(n, bool)
    fen[[0, 1, 20, 21, 22, 50]] = True  # six pixels: two on the lowest ground
    fen[[61, 76, 86, 91, 96, 99]] = True  # drawn on lake, sea, missing ground, stream and peat: not to count
    wet = np.zeros(n, bool)
    wet[20:32] = True  # a fifth of the land, with three of the six
    wet[60:] = True  # and all that is not land
    return (z, kind, channel, peat), {"rule": wet, "everywhere": np.ones(n, bool)}, {"fen": fen}, hand


def test_the_scorer_of_wet_ground_gives_the_answer_worked_by_hand():
    ground, rules, truth, hand = made()
    on = land_of(*ground)
    total = tally(on, rules, truth, hand)
    assert on.sum() == 60 and on[:60].all()
    assert total["land"][:3].tolist() == [60, 12, 60] and total["fen"][:3].tolist() == [6, 3, 6]
    assert total["land"][3:].sum() == 60 and total["fen"][3:].sum() == 6  # none lost at either end of the heights
    np.testing.assert_allclose(lift(total, "fen", 0, 2), ((3 / 6) / (12 / 60), (2 / 6) / (12 / 60)))
    np.testing.assert_allclose(lift(total, "fen", 1, 2), (1, 1))  # all land wet: no skill in either


def test_water_and_missing_ground_change_no_score():
    """The same land alone gives the same figures."""
    ground, rules, truth, hand = made()
    whole = tally(land_of(*ground), rules, truth, hand)
    some = slice(0, 60)
    alone = tally(land_of(*(v[some] for v in ground)), {k: v[some] for k, v in rules.items()}, {k: v[some] for k, v in truth.items()}, hand[some])
    for k in whole:
        np.testing.assert_array_equal(whole[k], alone[k])


def test_random_wet_land_has_no_lift():
    rng = np.random.default_rng(0)
    n = 400_000
    truth, wet = {"fen": rng.random(n) < 0.05}, {"rule": rng.random(n) < 0.1}
    total = tally(np.ones(n, bool), wet, truth, rng.random(n) * 10)
    np.testing.assert_allclose(lift(total, "fen", 0, 1), (1, 1), atol=0.05)
