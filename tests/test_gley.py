"""Likely gleyed ground (engine/gley.py), on made-up country."""

import numpy as np
import pytest

import wold
from wold.engine import gley
from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS


@pytest.fixture
def country():
    rng = np.random.default_rng(0)
    drift = rng.choice([DRIFT_UNITS.index(k) for k in ("none_mapped", "till", "peat", "alluvium")], (40, 50)).astype(float)
    rock = rng.choice([ROCK_UNITS.index(k) for k in ("mudstone_shale", "tertiary_clay")], (40, 50)).astype(float)
    pr = np.repeat(rng.uniform(40, 250, (40, 50, 1)), 12, 2)
    return drift, rock, pr, np.full(pr.shape, 20.0), np.sort(rng.lognormal(0.5, 1, (40, 50, 10)), -1)


def test_ranks_kept_thin_are_the_whole_ranks(country):
    drift, rock, pr, pet, slope = country
    got = gley.GleyRanks.of(drift, rock, pr, pet, slope, np.ones(drift.shape))
    held = wold.held_up(drift, rock, pr, pet)
    ok = drift != DRIFT_UNITS.index("peat")
    for all_, line in ((held[ok], got.tight), (gley.sheds(pr, pet, slope)[ok].ravel(), got.sheds)):
        v, i, n = np.unique(all_, return_inverse=True, return_counts=True)
        whole = ((np.cumsum(n) - n / 2) / n.sum())[i]
        assert np.abs(np.interp(all_, *line) - whole).max() < 1.5 / gley.KNOTS and len(line[0]) <= 2 * gley.KNOTS + 2
    ties = np.r_[np.zeros(600), np.linspace(1, 2, 400)]
    assert np.interp(0.0, *gley._among(ties)) == pytest.approx(0.3)


def test_flat_tight_wet_ground_is_called_and_the_rest_is_not(country, tmp_path):
    drift, rock, pr, pet, slope = country
    ranks = gley.GleyRanks.of(drift, rock, pr, pet, slope, np.ones(drift.shape))
    ranks.save(tmp_path / "ranks.npz")
    ranks = gley.GleyRanks.read(tmp_path / "ranks.npz")
    share = gley.likely_gleyed(ranks, drift, rock, pr, pet, slope)
    peat = drift == DRIFT_UNITS.index("peat")
    assert np.isnan(share[peat]).all() and ((share[~peat] >= 0) & (share[~peat] <= 1)).all() and 0 < np.nanmean(share) < 1
    flat, steep = (gley.likely_gleyed(ranks, drift, rock, pr, pet, np.full(drift.shape, v)) for v in (0.1, 30.0))
    assert np.nanmean(flat) > np.nanmean(steep) and (flat[~peat] >= steep[~peat]).all()
    some = slope.copy()
    some[0, 0], some[0, 1, 5:] = np.nan, np.nan
    got = gley.likely_gleyed(ranks, np.where(peat, 0, drift), rock, pr, pet, some)
    assert np.isnan(got[0, 0]) and got[0, 1] * 5 == pytest.approx(round(got[0, 1] * 5))


def test_wrong_files_and_shapes_are_refused(country, tmp_path):
    drift, rock, pr, pet, slope = country
    np.savez(tmp_path / "a.npz", x=1)
    with pytest.raises(ValueError, match="not ranks"):
        gley.GleyRanks.read(tmp_path / "a.npz")
    ranks = gley.GleyRanks.of(drift, rock, pr, pet, slope, np.ones(drift.shape))
    with pytest.raises(ValueError, match="slopes of"):
        gley.likely_gleyed(ranks, drift, rock, pr, pet, slope[:5])
    with pytest.raises(ValueError, match="no mineral"):
        gley.GleyRanks.of(drift, rock, pr, pet, slope, np.zeros(drift.shape))


def test_store_slopes_and_store_gleyed_fall_back_to_cell_slope(country):
    drift, rock, pr, pet, slope = country
    part_slope = np.tan(np.radians(slope[..., :5])).copy()
    cell_slope = np.full(drift.shape, 0.2)
    part_slope[0, 0, :] = np.nan
    fields = {"drift_unit": drift, "rock_unit": rock, "pr": pr, "pet": pet, "part_slope": part_slope, "slope": cell_slope, "land_fraction": np.ones(drift.shape)}
    deg = gley.store_slopes(fields)
    assert deg.shape == part_slope.shape
    np.testing.assert_allclose(deg[0, 0], 0.2)
    np.testing.assert_allclose(deg[1, 1], slope[1, 1, :5])
    ranks = gley.GleyRanks.from_fields(fields)
    share = gley.store_gleyed(ranks, fields)
    peat = drift == DRIFT_UNITS.index("peat")
    assert np.isnan(share[peat]).all()
    assert np.isfinite(share[~peat]).all()
    assert np.isfinite(share[0, 0]) or peat[0, 0]
    with pytest.raises(ValueError, match="part_slope"):
        gley.store_slopes({"slope": cell_slope})
    with pytest.raises(ValueError, match="land_fraction"):
        gley.GleyRanks.from_fields({k: v for k, v in fields.items() if k != "land_fraction"})
