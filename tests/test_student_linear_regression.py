"""Verify the student linear regressor on constructed examples."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from dsm_project.algorithms.student.linear_regression import (
    ConcreteLinearRegressor,
)


def test_recovers_known_line():
    """Recover the exact rule y = 2x + 3."""
    x = np.linspace(-1, 1, 50).reshape(-1, 1)
    y = 2 * x[:, 0] + 3

    model = ConcreteLinearRegressor(
        learning_rate=0.1,
        tolerance=1e-10,
    ).fit(x, y)

    np.testing.assert_allclose(model.coef_, [2], atol=1e-6)
    assert model.intercept_ == pytest.approx(3, abs=1e-6)
    assert model.converged_


def test_one_update_matches_hand_calculation():
    """Check gradients and the objective after exactly one update."""
    x = np.array([[0.0], [1.0]])
    y = np.array([1.0, 3.0])

    model = ConcreteLinearRegressor(
        learning_rate=0.1,
        max_iterations=1,
        tolerance=0,
    ).fit(x, y)

    np.testing.assert_allclose(model.coef_, [0.15])
    assert model.intercept_ == pytest.approx(0.2)
    np.testing.assert_allclose(model.loss_history_, [2.5, 1.915625])
    assert model.n_iter_ == 1


def test_matches_trusted_least_squares():
    """Compare predictions with a trusted unregularized solver."""
    rng = np.random.default_rng(438)
    x = rng.normal(size=(100, 3))
    y = x @ np.array([1.5, -2.0, 0.5]) + 4
    y += rng.normal(scale=0.1, size=len(x))

    student = ConcreteLinearRegressor(
        learning_rate=0.1,
        tolerance=1e-10,
    ).fit(x, y)
    reference = LinearRegression().fit(x, y)

    np.testing.assert_allclose(
        student.predict(x),
        reference.predict(x),
        atol=1e-6,
    )


def test_predict_requires_fit():
    """Reject prediction before fitting."""
    with pytest.raises(RuntimeError, match="fit must be called"):
        ConcreteLinearRegressor().predict([[1.0]])


@pytest.mark.parametrize(
    "parameters",
    [
        {"learning_rate": 0},
        {"learning_rate": np.nan},
        {"max_iterations": 0},
        {"max_iterations": 1.5},
        {"tolerance": -1},
    ],
)
def test_rejects_invalid_parameters(parameters):
    """Reject invalid optimization settings."""
    with pytest.raises(ValueError):
        ConcreteLinearRegressor(**parameters).fit([[1.0]], [2.0])


@pytest.mark.parametrize(
    ("features", "targets"),
    [
        ([1.0, 2.0], [1.0, 2.0]),
        ([[1.0], [2.0]], [1.0]),
        ([[np.nan]], [1.0]),
        ([[1.0]], [np.inf]),
        ([], []),
    ],
)
def test_rejects_invalid_training_data(features, targets):
    """Reject invalid shapes and nonfinite training values."""
    with pytest.raises(ValueError):
        ConcreteLinearRegressor().fit(features, targets)


def test_prediction_contract():
    """Check output shape and prediction-input validation."""
    model = ConcreteLinearRegressor().fit([[0.0], [1.0]], [1.0, 3.0])

    assert model.predict([[0.5], [0.75]]).shape == (2,)

    with pytest.raises(ValueError, match="wrong shape"):
        model.predict([[1.0, 2.0]])

    with pytest.raises(ValueError, match="finite"):
        model.predict([[np.nan]])


def test_fitting_is_deterministic():
    """Identical data and parameters must produce identical fitted state."""
    x = np.array([[0.0], [0.5], [1.0]])
    y = np.array([1.0, 2.0, 3.0])

    first = ConcreteLinearRegressor().fit(x, y)
    second = ConcreteLinearRegressor().fit(x, y)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_array_equal(first.loss_history_, second.loss_history_)
    assert first.intercept_ == second.intercept_