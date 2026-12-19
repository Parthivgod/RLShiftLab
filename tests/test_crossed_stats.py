"""Two-axis bootstrap inference for frozen trained-policy groups."""

import numpy as np
import pytest

from rlshiftlab.stats import (
    bootstrap_mean_ci,
    crossed_independent_group_diff_ci,
    crossed_mean_ci,
    crossed_paired_diff_ci,
)


def test_crossed_mean_and_paired_drop_have_known_points_and_signs():
    nominal = np.array([[10.0, 14.0], [20.0, 24.0]])
    shifted = nominal - np.array([[1.0, 3.0], [5.0, 7.0]])
    mean, low, high = crossed_mean_ci(nominal, n_boot=500, seed=8)
    assert mean == 17.0
    assert low < mean < high

    drop, drop_low, drop_high = crossed_paired_diff_ci(nominal, shifted, n_boot=500, seed=8)
    assert drop == 4.0
    assert drop_low < drop < drop_high
    reverse = crossed_paired_diff_ci(shifted, nominal, n_boot=500, seed=8)
    assert reverse == pytest.approx((-drop, -drop_high, -drop_low))


def test_constant_cells_collapse_after_parameter_validation():
    assert crossed_mean_ci([[4.5, 4.5], [4.5, 4.5]]) == (4.5, 4.5, 4.5)
    assert crossed_paired_diff_ci([[10, 13], [17, 20]], [[7, 10], [14, 17]]) == (
        3.0,
        3.0,
        3.0,
    )
    assert crossed_independent_group_diff_ci([[8, 8], [8, 8]], [[5, 5]]) == (
        3.0,
        3.0,
        3.0,
    )
    with pytest.raises(ValueError, match="n_boot"):
        crossed_mean_ci([[4, 4]], n_boot=0)
    with pytest.raises(ValueError, match="alpha"):
        crossed_paired_diff_ci([[4, 4]], [[1, 1]], alpha=1)
    with pytest.raises(ValueError, match="seed"):
        crossed_independent_group_diff_ci([[4, 4]], [[1, 1]], seed=-1)


def test_crossed_bootstrap_is_seed_deterministic_and_does_not_mutate_inputs():
    left = np.array([[0.0, 4.0, 8.0], [3.0, 7.0, 11.0]])
    right = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    before_left, before_right = left.copy(), right.copy()
    for operation, args in [
        (crossed_mean_ci, (left,)),
        (crossed_paired_diff_ci, (left, left + 2)),
        (crossed_independent_group_diff_ci, (left, right)),
    ]:
        first = operation(*args, n_boot=401, seed=19)
        assert first == operation(*args, n_boot=401, seed=19)
        assert first[1] <= first[2]
    assert np.array_equal(left, before_left)
    assert np.array_equal(right, before_right)


def test_group_comparison_shares_episode_draws_across_unequal_group_sizes():
    # Member rows are identical within each group. With the same episode draw,
    # the left-right difference stays 3 despite large variation by episode.
    left = np.tile(np.array([1.0, 8.0, -5.0, 20.0]), (2, 1))
    right = np.tile(np.array([-2.0, 5.0, -8.0, 17.0]), (3, 1))
    assert crossed_independent_group_diff_ci(left, right, n_boot=500, seed=21) == (
        3.0,
        3.0,
        3.0,
    )


def test_group_comparison_resamples_members_independently():
    # If member rows were zipped as training-seed pairs, this would collapse.
    left = np.array([[0.0] * 8, [10.0] * 8])
    right = np.array([[0.0] * 8, [10.0] * 8])
    diff, low, high = crossed_independent_group_diff_ci(left, right, n_boot=1000, seed=4)
    assert diff == 0.0
    assert low < 0 < high


def test_crossed_interval_retains_member_uncertainty_that_flattening_loses():
    # Many duplicated evaluation episodes cannot create extra training runs.
    panel = np.array([[-10.0] * 200, [10.0] * 200])
    _, crossed_low, crossed_high = crossed_mean_ci(panel, n_boot=1000, seed=2)
    _, flat_low, flat_high = bootstrap_mean_ci(panel.ravel(), n_boot=1000, seed=2)
    assert crossed_high - crossed_low > 3 * (flat_high - flat_low)


@pytest.mark.parametrize("bad", [[], [[]], [[], []], [1, 2], [[1, float("nan")]], [[1, float("inf")]], [[[1]]]])
def test_crossed_helpers_reject_nonrectangular_nonfinite_or_nonmatrix_values(bad):
    with pytest.raises(ValueError):
        crossed_mean_ci(bad)
    with pytest.raises(ValueError):
        crossed_paired_diff_ci(bad, [[1, 2]])
    with pytest.raises(ValueError):
        crossed_independent_group_diff_ci(bad, [[1, 2]])


def test_crossed_helpers_reject_shape_and_sampling_mismatches():
    with pytest.raises(ValueError, match="identical"):
        crossed_paired_diff_ci([[1, 2], [3, 4]], [[1, 2]])
    with pytest.raises(ValueError, match="episode columns"):
        crossed_independent_group_diff_ci([[1, 2]], [[1, 2, 3]])
    for arguments in [
        {"n_boot": True},
        {"n_boot": -1},
        {"alpha": float("nan")},
        {"alpha": 0},
        {"alpha": 1},
        {"seed": True},
        {"seed": -1},
    ]:
        with pytest.raises(ValueError):
            crossed_mean_ci([[1, 2]], **arguments)
        with pytest.raises(ValueError):
            crossed_paired_diff_ci([[1, 2]], [[0, 1]], **arguments)
        with pytest.raises(ValueError):
            crossed_independent_group_diff_ci([[1, 2]], [[0, 1]], **arguments)
