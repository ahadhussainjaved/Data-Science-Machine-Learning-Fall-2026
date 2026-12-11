"""Verify neural-network mathematics using analytic and numerical checks."""

import numpy as np
import pytest

from dsm_project.algorithms.student.neural_network_math import (
    _forward_pass,
    _loss_and_gradients,
)


@pytest.fixture
def small_network():
    """Construct a network with two hidden layers, away from ReLU kinks."""
    features = np.array([[0.2, -0.4], [1.0, 0.3], [-0.5, 0.8]])
    targets = np.array([0, 1, 2], dtype=np.int64)

    weights = [
        np.array([[0.3, -0.2, 0.4], [-0.1, 0.5, 0.2]]),
        np.array([[0.2, -0.3], [-0.4, 0.1], [0.3, 0.2]]),
        np.array([[0.4, -0.2, 0.1], [-0.3, 0.5, 0.2]]),
    ]
    biases = [
        np.array([0.4, -0.1, 0.2]),
        np.array([0.2, 0.3]),
        np.array([0.1, -0.2, 0.05]),
    ]
    return features, targets, weights, biases


def test_forward_pass_matches_hand_calculation() -> None:
    """Check ReLU and softmax on a single hand-computable observation."""
    features = np.array([[-1.0, 2.0]])
    weights = [
        np.eye(2),
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    ]
    biases = [np.zeros(2), np.zeros(3)]

    activations, log_probabilities = _forward_pass(
        features, weights, biases
    )
    expected = np.array([[1.0, np.exp(2.0), 1.0]])
    expected /= expected.sum(axis=1, keepdims=True)

    np.testing.assert_array_equal(activations[1], [[0.0, 2.0]])
    np.testing.assert_allclose(np.exp(log_probabilities), expected)
    np.testing.assert_allclose(np.exp(log_probabilities).sum(axis=1), 1)


def test_zero_parameters_have_known_loss_and_gradients() -> None:
    """Uniform three-class predictions give loss log(3)."""
    features = np.array([[2.0, -1.0], [0.0, 1.0]])
    targets = np.array([0, 0], dtype=np.int64)
    weights = [np.zeros((2, 3))]
    biases = [np.zeros(3)]

    loss, gradient_w, gradient_b = _loss_and_gradients(
        features, targets, weights, biases
    )

    assert loss == pytest.approx(np.log(3))
    np.testing.assert_allclose(
        gradient_w[0],
        [[-2 / 3, 1 / 3, 1 / 3], [0, 0, 0]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        gradient_b[0],
        [-2 / 3, 1 / 3, 1 / 3],
        atol=1e-12,
    )


def test_extreme_scores_have_finite_loss_and_gradients() -> None:
    """Confidently wrong predictions must not cause exponential overflow."""
    features = np.eye(2)
    targets = np.array([1, 2], dtype=np.int64)
    weights = [
        np.array([[1000.0, -1000.0, 0.0], [0.0, 1000.0, -1000.0]])
    ]
    biases = [np.zeros(3)]

    with np.errstate(over="raise", invalid="raise"):
        loss, gradient_w, gradient_b = _loss_and_gradients(
            features, targets, weights, biases
        )

    assert loss == pytest.approx(2000)
    assert np.isfinite(gradient_w[0]).all()
    assert np.isfinite(gradient_b[0]).all()


def test_softmax_is_invariant_to_common_score_shift(small_network) -> None:
    """Adding the same constant to all output scores changes no probability."""
    features, _, weights, biases = small_network
    shifted_biases = [bias.copy() for bias in biases]
    shifted_biases[-1] += 50

    _, original = _forward_pass(features, weights, biases)
    _, shifted = _forward_pass(features, weights, shifted_biases)

    np.testing.assert_allclose(original, shifted, atol=1e-12)


def test_l2_penalizes_weights_but_not_biases(small_network) -> None:
    """Check the exact penalty contribution to loss and gradients."""
    features, targets, weights, biases = small_network
    strength = 0.2

    loss_zero, weights_zero, biases_zero = _loss_and_gradients(
        features, targets, weights, biases, l2_strength=0
    )
    loss_l2, weights_l2, biases_l2 = _loss_and_gradients(
        features, targets, weights, biases, l2_strength=strength
    )

    expected_penalty = strength * sum(
        np.sum(weight**2) for weight in weights
    ) / 2
    assert loss_l2 - loss_zero == pytest.approx(expected_penalty)

    for index in range(len(weights)):
        np.testing.assert_allclose(
            weights_l2[index] - weights_zero[index],
            strength * weights[index],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            biases_l2[index],
            biases_zero[index],
            atol=1e-12,
        )


@pytest.mark.parametrize("strength", [0.0, 0.1])
def test_all_gradients_match_finite_differences(
    small_network,
    strength,
) -> None:
    """Numerically check every weight and bias across both hidden layers."""
    features, targets, weights, biases = small_network
    step = 1e-6

    _, weight_gradients, bias_gradients = _loss_and_gradients(
        features, targets, weights, biases, l2_strength=strength
    )

    for parameters, gradients in [
        (weights, weight_gradients),
        (biases, bias_gradients),
    ]:
        for parameter, gradient in zip(parameters, gradients, strict=True):
            numerical = np.empty_like(parameter)

            for index in np.ndindex(parameter.shape):
                original = parameter[index]

                parameter[index] = original + step
                plus = _loss_and_gradients(
                    features, targets, weights, biases, strength
                )[0]

                parameter[index] = original - step
                minus = _loss_and_gradients(
                    features, targets, weights, biases, strength
                )[0]

                parameter[index] = original
                numerical[index] = (plus - minus) / (2 * step)

            np.testing.assert_allclose(
                gradient,
                numerical,
                rtol=1e-5,
                atol=1e-7,
            )