"""Binomial uncertainty intervals for classification success counts."""

from __future__ import annotations

from math import sqrt
from numbers import Integral
from statistics import NormalDist


def wilson_interval(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculate a two-sided Wilson score interval for a proportion.

    Parameters
    ----------
    successes
        Number of successful outcomes, between zero and total.
    total
        Positive number of observations.
    confidence
        Confidence level, strictly between zero and one.

    Returns
    -------
    tuple of float
        Lower and upper proportion bounds, between zero and one.

    Raises
    ------
    ValueError
        If counts or confidence are invalid.

    Notes
    -----
    The binomial interpretation assumes independent observations with a
    common success probability. The interval holds the fitted classifier
    and threshold fixed. It excludes training and model-selection
    uncertainty and does not establish patient-level independence.
    """
    if (
        isinstance(total, bool)
        or not isinstance(total, Integral)
        or total <= 0
    ):
        raise ValueError("total must be a positive integer")

    if (
        isinstance(successes, bool)
        or not isinstance(successes, Integral)
        or successes < 0
        or successes > total
    ):
        raise ValueError("successes must be an integer between zero and total")

    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")

    proportion = successes / total
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    z_squared = z**2

    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    margin = (
        z
        * sqrt(
            proportion * (1 - proportion) / total
            + z_squared / (4 * total**2)
        )
        / denominator
    )

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return float(lower), float(upper)