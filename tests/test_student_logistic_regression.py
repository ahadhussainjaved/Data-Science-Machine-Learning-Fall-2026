"""Check logistic regression mathematics, stability, and input contracts."""

import numpy as np
import pytest

from dsm_project.algorithms.student.logistic_regression import (
    BatchLogisticClassifier,
    _loss_and_gradient,
    _sigmoid,
)


def test_sigmoid_handles_extreme_scores() -> None:
    """Extreme scores must not overflow."""
    with np.errstate(over="raise", invalid="raise"):
        probabilities = _sigmoid(np.array([-1000.0, 0.0, 1000.0]))

    np.testing.assert_allclose(probabilities, [0.0, 0.5, 1.0])


def test_one_update_matches_hand_calculation() -> None:
    """At zero initialization, the weight gradient is -0.25."""
    model = BatchLogisticClassifier(
        learning_rate=0.1,
        max_iterations=1,
        tolerance=0,
        l2_strength=0,
    ).fit([[0.0], [1.0]], [0, 1])

    np.testing.assert_allclose(model.coef_, [[0.025]])
    np.testing.assert_allclose(model.intercept_, [0.0])
    assert model.loss_history_[0] == pytest.approx(np.log(2))
    assert model.n_iter_ == 1
    assert len(model.loss_history_) == 2
    assert not model.converged_


def test_gradients_match_finite_differences() -> None:
    """Independently differentiate the penalized objective numerically."""
    x = np.array([[0.2, -0.4], [1.0, 0.3], [-0.5, 0.8]])
    y = np.array([0.0, 1.0, 1.0])
    weights = np.array([0.3, -0.2])
    bias = 0.1
    penalty = 0.2
    step = 1e-6

    def objective(w, b):
        scores = x @ w + b
        data_loss = np.mean(np.logaddexp(0, scores) - y * scores)
        return data_loss + penalty * np.sum(w**2) / 2

    loss, gradient_w, gradient_b = _loss_and_gradient(
        x, y, weights, bias, penalty
    )
    numerical_gradient = np.empty_like(weights)

    for index in range(len(weights)):
        offset = np.zeros_like(weights)
        offset[index] = step
        numerical_gradient[index] = (
            objective(weights + offset, bias)
            - objective(weights - offset, bias)
        ) / (2 * step)

    numerical_bias = (
        objective(weights, bias + step) - objective(weights, bias - step)
    ) / (2 * step)

    assert loss == pytest.approx(objective(weights, bias))
    np.testing.assert_allclose(gradient_w, numerical_gradient, atol=1e-7)
    assert gradient_b == pytest.approx(numerical_bias, abs=1e-7)


def test_intercept_recovers_known_class_probability() -> None:
    """With constant-zero inputs, the optimum probability is 1/4."""
    x = np.zeros((4, 1))
    y = np.array([0, 0, 0, 1])
    model = BatchLogisticClassifier(tolerance=1e-10).fit(x, y)

    assert model.converged_
    np.testing.assert_allclose(model.coef_, [[0.0]], atol=1e-10)
    np.testing.assert_allclose(
        model.intercept_,
        [np.log(1 / 3)],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        model.predict_proba(x)[:, 1],
        0.25,
        atol=1e-8,
    )


def test_probability_and_prediction_contracts() -> None:
    """Check class order, probability bounds, and output shapes."""
    model = BatchLogisticClassifier().fit([[-1.0], [1.0]], [0, 1])
    x = [[-2.0], [0.0], [2.0]]
    probabilities = model.predict_proba(x)

    assert probabilities.shape == (3, 2)
    assert model.predict(x).shape == (3,)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(
        model.predict(x),
        (probabilities[:, 1] >= 0.5).astype(int),
    )


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_prediction_requires_fit(method) -> None:
    """Reject both prediction methods before fitting."""
    with pytest.raises(RuntimeError, match="fit must be called"):
        getattr(BatchLogisticClassifier(), method)([[1.0]])


@pytest.mark.parametrize(
    "parameters",
    [
        {"learning_rate": 0},
        {"learning_rate": np.nan},
        {"max_iterations": 0},
        {"max_iterations": 1.5},
        {"tolerance": -1},
        {"l2_strength": -0.1},
        {"l2_strength": np.inf},
    ],
)
def test_invalid_parameters_are_rejected(parameters) -> None:
    """Reject invalid optimization settings."""
    with pytest.raises(ValueError):
        BatchLogisticClassifier(**parameters).fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize(
    ("features", "targets"),
    [
        ([0.0, 1.0], [0, 1]),
        ([[0.0], [1.0]], [0]),
        ([[0.0], [np.nan]], [0, 1]),
        ([[0.0], [1.0]], [0, np.inf]),
        ([[0.0], [1.0]], [0, 2]),
        ([[0.0], [1.0]], [1, 1]),
        ([], []),
    ],
)
def test_invalid_training_inputs_are_rejected(features, targets) -> None:
    """Reject invalid shapes, values, and labels."""
    with pytest.raises(ValueError):
        BatchLogisticClassifier().fit(features, targets)


def test_invalid_prediction_inputs_are_rejected() -> None:
    """Reject wrong feature counts and nonfinite inputs."""
    model = BatchLogisticClassifier().fit([[0.0], [1.0]], [0, 1])

    with pytest.raises(ValueError, match="wrong shape"):
        model.predict_proba([[1.0, 2.0]])

    with pytest.raises(ValueError, match="finite"):
        model.predict_proba([[np.nan]])


def test_fitting_is_deterministic() -> None:
    """Fixed inputs and settings must reproduce the fitted state."""
    x = np.array([[-1.0], [0.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    first = BatchLogisticClassifier().fit(x, y)
    second = BatchLogisticClassifier().fit(x, y)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_array_equal(first.intercept_, second.intercept_)
    np.testing.assert_array_equal(first.loss_history_, second.loss_history_)