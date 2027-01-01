"""A pit on gravel can be compared with one on silt."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from plain_sourced import mixed_rank


def test_two_correct_orders_can_disagree_across_floors():
    # Only the gleyed pit on silt against the other on gravel loses.
    assert mixed_rank([0.1, 0.2], [0.8, 0.9], [True, False], 0.65) == pytest.approx(0.7725)


@pytest.mark.parametrize("share", [0, 0.5, 0.65, 0.75, 1])
def test_rank_matches_all_pairs_including_ties(share):
    gleyed = np.array([True, False, False, True, False])
    gravel = np.array([2, 1, 3, 2, 2])
    shut = np.array([1, 3, 4, 3, 5])
    # Expand the area shares in twentieths, then compare every pair.
    depths = np.repeat([gravel, shut], [round(20 * share), round(20 * (1 - share))], axis=0)
    differences = depths[:, ~gleyed].ravel() - depths[:, gleyed].reshape(-1, 1)
    expected = (differences > 0).mean() + 0.5 * (differences == 0).mean()
    assert mixed_rank(gravel, shut, gleyed, share) == pytest.approx(expected)


def test_missing_pit_depth_cannot_change_the_pairs():
    with pytest.raises(ValueError, match="finite pit depths"):
        mixed_rank([0.1, np.nan], [0.8, 0.9], [True, False], 0.65)
