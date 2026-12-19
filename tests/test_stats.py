"""Confidence interval and success-rate calculations."""

import numpy as np
import pytest

from rlshiftlab.stats import bootstrap_mean_ci, paired_diff_ci, wilson_interval


def test_constant_sample_has_collapsed_bootstrap_interval():
    assert bootstrap_mean_ci([4.5] * 10, seed=7) == (4.5, 4.5, 4.5)


def test_bootstrap_is_deterministic_for_seed():
    sample = np.array([-2.0, 1.0, 3.0, 8.0, 10.0])
    first = bootstrap_mean_ci(sample, n_boot=400, seed=41)
    second = bootstrap_mean_ci(sample, n_boot=400, seed=41)
    assert first == second
    assert first[0] == pytest.approx(4.0)


def test_bootstrap_interval_contains_mean_for_simple_sample():
    mean, low, high = bootstrap_mean_ci([1, 2, 3, 4, 5], n_boot=2000, seed=0)
    assert mean == 3.0
    assert low < mean < high
    assert 1 <= low <= high <= 5


def test_paired_difference_is_nominal_minus_shifted_and_collapses():
    nominal = np.array([10.0, 15.0, -2.0, 30.0])
    shifted = np.array([7.0, 12.0, -5.0, 27.0])
    # Episode returns vary, but each paired degradation is exactly 3.
    assert paired_diff_ci(nominal, shifted, seed=3) == (3.0, 3.0, 3.0)
    assert paired_diff_ci(shifted, nominal, seed=3) == (-3.0, -3.0, -3.0)


def test_paired_bootstrap_is_deterministic_for_seed():
    nominal = [7, 8, 9, 10, 11]
    shifted = [3, 8, 5, 8, 10]
    first = paired_diff_ci(nominal, shifted, n_boot=500, seed=23)
    assert first == paired_diff_ci(nominal, shifted, n_boot=500, seed=23)
    assert first[0] == pytest.approx(2.2)
    assert first[1] <= first[2]


@pytest.mark.parametrize("bad", [[], [1.0, float("nan")], [1.0, float("inf")], [[1, 2]]])
def test_bootstrap_rejects_empty_nonfinite_or_nonvector_samples(bad):
    with pytest.raises(ValueError):
        bootstrap_mean_ci(bad)


@pytest.mark.parametrize("bad", [[], [1.0, float("nan")], [1.0, float("-inf")], [[1, 2]]])
def test_paired_rejects_empty_nonfinite_or_nonvector_samples(bad):
    with pytest.raises(ValueError):
        paired_diff_ci(bad, [1.0] * len(bad))


def test_paired_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_diff_ci([1, 2], [1])


@pytest.mark.parametrize("n_boot", [0, -1])
def test_bootstrap_rejects_invalid_resample_count(n_boot):
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1, 2], n_boot=n_boot)
    with pytest.raises(ValueError):
        paired_diff_ci([1, 2], [0, 1], n_boot=n_boot)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1, float("nan")])
def test_bootstrap_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1, 2], alpha=alpha)
    with pytest.raises(ValueError):
        paired_diff_ci([1, 2], [0, 1], alpha=alpha)


def test_wilson_boundary_counts():
    zero = wilson_interval(0, 10)
    all_success = wilson_interval(10, 10)
    assert zero[0] == 0.0
    assert zero[1] == pytest.approx(0.0, abs=1e-15)
    assert zero[2] == pytest.approx(0.27754017, abs=1e-8)
    assert all_success[0] == 1.0
    assert all_success[1] == pytest.approx(1 - zero[2], abs=1e-12)
    assert all_success[2] == pytest.approx(1.0, abs=1e-15)


def test_wilson_large_boundary_counts_are_exact():
    assert wilson_interval(0, 100)[1] == 0.0
    assert wilson_interval(100, 100)[2] == 1.0


def test_wilson_textbook_symmetric_case():
    rate, low, high = wilson_interval(5, 10)
    assert rate == 0.5
    assert low == pytest.approx(0.23658959, abs=1e-8)
    assert high == pytest.approx(0.76341041, abs=1e-8)


@pytest.mark.parametrize(("k", "n"), [(0, 0), (-1, 10), (11, 10), (2, -1)])
def test_wilson_rejects_invalid_counts(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)
