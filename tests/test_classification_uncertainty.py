"""Verify Wilson intervals against known values and boundary cases."""

import numpy as np
import pytest

from dsm_project.evaluation.classification_uncertainty import wilson_interval


def test_known_balanced_example() -> None:
    """Check the standard 95% Wilson interval for 50 successes in 100."""
    lower, upper = wilson_interval(50, 100)

    assert lower == pytest.approx(0.40383153, abs=1e-8)
    assert upper == pytest.approx(0.59616847, abs=1e-8)


def test_zero_successes_have_positive_upper_bound() -> None:
    """No observed successes must not imply a population rate of zero."""
    lower, upper = wilson_interval(0, 10)

    assert lower == pytest.approx(0, abs=1e-12)
    assert upper == pytest.approx(0.27753280, abs=1e-8)


def test_all_successes_have_lower_bound_below_one() -> None:
    """Perfect observed performance must retain uncertainty."""
    lower, upper = wilson_interval(10, 10)

    assert lower == pytest.approx(0.72246720, abs=1e-8)
    assert upper == pytest.approx(1, abs=1e-12)


def test_complementary_counts_have_symmetric_intervals() -> None:
    """Exchanging successes and failures should reflect the bounds."""
    lower, upper = wilson_interval(3, 20)
    complement_lower, complement_upper = wilson_interval(17, 20)

    assert lower == pytest.approx(1 - complement_upper)
    assert upper == pytest.approx(1 - complement_lower)


def test_higher_confidence_produces_wider_interval() -> None:
    """A 99% interval should contain the corresponding 90% interval."""
    lower_90, upper_90 = wilson_interval(39, 43, confidence=0.90)
    lower_99, upper_99 = wilson_interval(39, 43, confidence=0.99)

    assert lower_99 < lower_90
    assert upper_99 > upper_90


def test_numpy_integer_counts_are_accepted() -> None:
    """Counts produced by numerical arrays should be supported."""
    actual = wilson_interval(np.int64(39), np.int64(43))
    expected = wilson_interval(39, 43)

    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(
    ("successes", "total"),
    [
        (0, 0),
        (0, -1),
        (-1, 10),
        (11, 10),
        (1.5, 10),
        (1, 10.5),
        (True, 10),
        (1, True),
    ],
)
def test_invalid_counts_are_rejected(successes, total) -> None:
    """Reject impossible counts and noninteger inputs."""
    with pytest.raises(ValueError):
        wilson_interval(successes, total)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, np.nan])
def test_invalid_confidence_is_rejected(confidence) -> None:
    """Reject invalid confidence levels."""
    with pytest.raises(ValueError):
        wilson_interval(5, 10, confidence=confidence)