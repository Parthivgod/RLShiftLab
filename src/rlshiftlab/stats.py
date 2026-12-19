"""Bootstrap confidence intervals and success-rate statistics."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np


def _sample(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    try:
        sample = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if sample.ndim != 1 or sample.size == 0 or not np.all(np.isfinite(sample)):
        raise ValueError(f"{name} must be a nonempty 1D array of finite values")
    return sample


def _finite_float(value: float, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def bootstrap_mean_ci(
    x: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return the sample mean and percentile bootstrap confidence interval."""
    values = _sample(x, "x")
    if isinstance(n_boot, bool) or not isinstance(n_boot, Integral) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    alpha = _finite_float(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1")

    mean = float(values.mean())
    if np.all(values == values[0]):
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    indices = rng.integers(values.size, size=(n_boot, values.size))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(low), float(high)


def paired_diff_ci(
    nominal: Sequence[float] | np.ndarray,
    shifted: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap paired nominal-minus-shifted returns; positive means a drop."""
    nominal_values = _sample(nominal, "nominal")
    shifted_values = _sample(shifted, "shifted")
    if nominal_values.size != shifted_values.size:
        raise ValueError("nominal and shifted must have equal lengths")
    return bootstrap_mean_ci(nominal_values - shifted_values, n_boot, alpha, seed)


def _matrix(values: Sequence[Sequence[float]] | np.ndarray, name: str) -> np.ndarray:
    """Validate a complete member-by-evaluation-episode panel."""
    try:
        matrix = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if matrix.ndim != 2 or 0 in matrix.shape or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a nonempty 2D array of finite values")
    return matrix


def _crossed_options(n_boot: int, alpha: float, seed: int) -> float:
    if isinstance(n_boot, bool) or not isinstance(n_boot, Integral) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")
    alpha = _finite_float(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return alpha


def _crossed_bounds(
    values: np.ndarray, n_boot: int, alpha: float, seed: int
) -> tuple[float, float, float]:
    """Resample rows and shared columns without materializing all replicates."""
    mean = float(values.mean())
    if np.all(values == values[0, 0]):
        return mean, mean, mean
    n_members, n_episodes = values.shape
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        members = rng.integers(n_members, size=n_members)
        episodes = rng.integers(n_episodes, size=n_episodes)
        # A single episode draw is shared by every sampled training member.
        boot_means[index] = values[np.ix_(members, episodes)].mean()
    low, high = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return mean, float(low), float(high)


def crossed_mean_ci(
    values: Sequence[Sequence[float]] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate a member-mean with a crossed member/episode percentile CI."""
    matrix = _matrix(values, "values")
    alpha = _crossed_options(n_boot, alpha, seed)
    return _crossed_bounds(matrix, n_boot, alpha, seed)


def crossed_paired_diff_ci(
    nominal: Sequence[Sequence[float]] | np.ndarray,
    shifted: Sequence[Sequence[float]] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate nominal minus shifted on matched member and episode cells."""
    nominal_matrix = _matrix(nominal, "nominal")
    shifted_matrix = _matrix(shifted, "shifted")
    if nominal_matrix.shape != shifted_matrix.shape:
        raise ValueError("nominal and shifted must have identical member/episode shapes")
    alpha = _crossed_options(n_boot, alpha, seed)
    return _crossed_bounds(nominal_matrix - shifted_matrix, n_boot, alpha, seed)


def crossed_independent_group_diff_ci(
    left: Sequence[Sequence[float]] | np.ndarray,
    right: Sequence[Sequence[float]] | np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate left minus right with independent members, shared episodes."""
    left_matrix = _matrix(left, "left")
    right_matrix = _matrix(right, "right")
    if left_matrix.shape[1] != right_matrix.shape[1]:
        raise ValueError("left and right must have the same evaluation episode columns")
    alpha = _crossed_options(n_boot, alpha, seed)
    mean = float(left_matrix.mean() - right_matrix.mean())
    if np.all(left_matrix == left_matrix[0, 0]) and np.all(
        right_matrix == right_matrix[0, 0]
    ):
        return mean, mean, mean

    left_count, n_episodes = left_matrix.shape
    right_count = right_matrix.shape[0]
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        left_members = rng.integers(left_count, size=left_count)
        right_members = rng.integers(right_count, size=right_count)
        episodes = rng.integers(n_episodes, size=n_episodes)
        # The same episode keys couple the groups; their members are independent.
        boot_diffs[index] = (
            left_matrix[np.ix_(left_members, episodes)].mean()
            - right_matrix[np.ix_(right_members, episodes)].mean()
        )
    low, high = np.quantile(boot_diffs, [alpha / 2, 1 - alpha / 2])
    return mean, float(low), float(high)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return the observed rate and its Wilson score confidence interval."""
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, Integral)
        or not isinstance(n, Integral)
        or n <= 0
        or not 0 <= k <= n
    ):
        raise ValueError("counts must satisfy n > 0 and 0 <= k <= n")
    z = _finite_float(z, "z")
    if z <= 0:
        raise ValueError("z must be finite and greater than 0")

    p = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denominator
    radius = z / denominator * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    low = 0.0 if k == 0 else max(0.0, center - radius)
    high = 1.0 if k == n else min(1.0, center + radius)
    return float(p), float(low), float(high)


__all__ = [
    "bootstrap_mean_ci",
    "crossed_independent_group_diff_ci",
    "crossed_mean_ci",
    "crossed_paired_diff_ci",
    "paired_diff_ci",
    "wilson_interval",
]
