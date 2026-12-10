"""Group-aware uncertainty estimates for regression evaluation."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike


def grouped_rmse_interval(
    observed: ArrayLike,
    predicted: ArrayLike,
    groups: ArrayLike,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    random_state: int = 438,
) -> tuple[float, float]:
    """Estimate a percentile bootstrap interval for row-weighted RMSE.

    Parameters
    ----------
    observed
        One-dimensional measured target values.
    predicted
        Predictions aligned with the observed values.
    groups
        One integer mixture identifier per observation.
    n_resamples
        Positive number of bootstrap samples.
    confidence
        Interval confidence level, strictly between zero and one.
    random_state
        Seed for reproducible group resampling.

    Returns
    -------
    tuple of float
        Lower and upper RMSE interval bounds.

    Raises
    ------
    ValueError
        If inputs, group identifiers, or settings are invalid.

    Notes
    -----
    Each sample draws mixture groups with replacement and retains all
    observations within each sampled group. Predictions remain fixed.
    The interval does not include training or model-selection uncertainty.
    """
    y = np.asarray(observed, dtype=float)
    prediction = np.asarray(predicted, dtype=float)
    group_ids = np.asarray(groups)

    if y.ndim != 1 or len(y) == 0:
        raise ValueError("observed must be a nonempty one-dimensional array")
    if prediction.shape != y.shape or group_ids.shape != y.shape:
        raise ValueError("observed, predicted, and groups must have matching shapes")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Observed and predicted values must be finite")
    if not np.issubdtype(group_ids.dtype, np.integer):
        raise ValueError("Group identifiers must be integers")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, Integral)
        or n_resamples <= 0
    ):
        raise ValueError("n_resamples must be a positive integer")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")

    unique_groups, inverse = np.unique(group_ids, return_inverse=True)
    group_count = len(unique_groups)
    if group_count < 2:
        raise ValueError("At least two groups are required")

    squared_errors = (y - prediction) ** 2
    group_error_sums = np.bincount(inverse, weights=squared_errors)
    group_sizes = np.bincount(inverse)

    rng = np.random.default_rng(random_state)
    scores = np.empty(n_resamples)

    for index in range(n_resamples):
        sampled = rng.integers(0, group_count, size=group_count)
        scores[index] = np.sqrt(
            group_error_sums[sampled].sum() / group_sizes[sampled].sum()
        )

    tail = (1 - confidence) / 2
    lower, upper = np.quantile(scores, [tail, 1 - tail])
    return float(lower), float(upper)