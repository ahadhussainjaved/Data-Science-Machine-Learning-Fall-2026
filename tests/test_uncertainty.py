"""Check group-aware bootstrap calculations on constructed examples."""

import numpy as np
import pytest

from dsm_project.evaluation.uncertainty import grouped_rmse_interval


def test_perfect_predictions_have_zero_interval():
    """Zero errors must produce zero RMSE in every resample."""
    lower, upper = grouped_rmse_interval(
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [0, 0, 1, 1],
        n_resamples=100,
    )

    assert lower == 0
    assert upper == 0


def test_constant_absolute_errors_have_known_interval():
    """Constant absolute error must produce that exact RMSE."""
    lower, upper = grouped_rmse_interval(
        [2, 2, 2],
        [0, 0, 0],
        [0, 0, 1],
        n_resamples=100,
    )

    assert lower == pytest.approx(2)
    assert upper == pytest.approx(2)


def test_groups_are_resampled_as_complete_units():
    """Match an explicit bootstrap that copies complete groups."""
    observed = np.array([1.0, 3.0, 8.0])
    predicted = np.zeros(3)
    groups = np.array([0, 0, 1])
    rng = np.random.default_rng(438)
    scores = []

    for _ in range(100):
        sampled_groups = rng.integers(0, 2, size=2)
        positions = np.concatenate(
            [np.flatnonzero(groups == group) for group in sampled_groups]
        )
        errors = observed[positions] - predicted[positions]
        scores.append(np.sqrt(np.mean(errors**2)))

    expected = np.quantile(scores, [0.025, 0.975])
    actual = grouped_rmse_interval(
        observed,
        predicted,
        groups,
        n_resamples=100,
        random_state=438,
    )

    np.testing.assert_allclose(actual, expected)


def test_bootstrap_is_reproducible():
    """The same seed must produce the same interval."""
    arguments = ([1, 3, 8], [0, 0, 0], [0, 0, 1])

    first = grouped_rmse_interval(*arguments, n_resamples=100)
    second = grouped_rmse_interval(*arguments, n_resamples=100)

    assert first == second


@pytest.mark.parametrize(
    ("observed", "predicted", "groups"),
    [
        ([], [], []),
        ([1, 2], [1], [0, 1]),
        ([1, np.nan], [0, 0], [0, 1]),
        ([1, 2], [0, 0], [0, 0]),
        ([1, 2], [0, 0], [0.5, 1.5]),
    ],
)
def test_invalid_inputs_are_rejected(observed, predicted, groups):
    """Reject unusable arrays and group identifiers."""
    with pytest.raises(ValueError):
        grouped_rmse_interval(observed, predicted, groups)


@pytest.mark.parametrize(
    "settings",
    [
        {"n_resamples": 0},
        {"n_resamples": 1.5},
        {"confidence": 0},
        {"confidence": 1},
    ],
)
def test_invalid_settings_are_rejected(settings):
    """Reject invalid resampling settings."""
    with pytest.raises(ValueError):
        grouped_rmse_interval([1, 2], [0, 0], [0, 1], **settings)