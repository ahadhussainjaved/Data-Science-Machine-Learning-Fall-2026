"""Forward propagation and backpropagation for a multiclass neural network."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _forward_pass(
    features: FloatArray,
    weights: list[FloatArray],
    biases: list[FloatArray],
) -> tuple[list[FloatArray], FloatArray]:
    """Return hidden activations and stable output log probabilities.

    Hidden layers use ReLU. The output uses softmax. Weight matrices
    have shape (input_width, output_width), and biases have shape
    (output_width,).

    Inputs and parameter shapes are validated by the estimator.
    """
    activations = [features]

    for weight, bias in zip(weights[:-1], biases[:-1], strict=True):
        scores = activations[-1] @ weight + bias
        activations.append(np.maximum(scores, 0.0))

    output_scores = activations[-1] @ weights[-1] + biases[-1]

    # Subtract each row's maximum before exponentiation.
    shifted_scores = output_scores - output_scores.max(axis=1, keepdims=True)
    log_normalizer = np.log(
        np.exp(shifted_scores).sum(axis=1, keepdims=True)
    )
    log_probabilities = shifted_scores - log_normalizer

    return activations, log_probabilities


def _loss_and_gradients(
    features: FloatArray,
    targets: NDArray[np.int64],
    weights: list[FloatArray],
    biases: list[FloatArray],
    l2_strength: float = 0.0,
) -> tuple[float, list[FloatArray], list[FloatArray]]:
    """Compute mean cross-entropy, an optional L2 penalty, and gradients.

    Targets are integer column indices into the output probabilities.

    The objective is mean multiclass cross-entropy plus
    l2_strength * sum(||weight||²) / 2. Biases are not penalized.
    """
    activations, log_probabilities = _forward_pass(
        features,
        weights,
        biases,
    )
    sample_count = len(features)
    positions = np.arange(sample_count)

    loss = -float(np.mean(log_probabilities[positions, targets]))
    loss += 0.5 * l2_strength * sum(
        float(np.sum(weight**2)) for weight in weights
    )

    # Softmax combined with cross-entropy gives (probability - target) / n.
    delta = np.exp(log_probabilities)
    delta[positions, targets] -= 1.0
    delta /= sample_count

    weight_gradients = [np.zeros_like(weight) for weight in weights]
    bias_gradients = [np.zeros_like(bias) for bias in biases]

    for layer in range(len(weights) - 1, -1, -1):
        weight_gradients[layer] = (
            activations[layer].T @ delta
            + l2_strength * weights[layer]
        )
        bias_gradients[layer] = delta.sum(axis=0)

        if layer > 0:
            delta = delta @ weights[layer].T

            # ReLU derivative is one above zero and zero otherwise.
            # At exactly zero, we use the conventional zero subgradient.
            delta *= activations[layer] > 0

    return float(loss), weight_gradients, bias_gradients