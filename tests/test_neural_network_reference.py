"""Compare our network calculations with a trusted implementation."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

from dsm_project.algorithms.student.neural_network_math import (
    _forward_pass,
    _loss_and_gradients,
)


@pytest.mark.parametrize("architecture", [(4,), (5, 3)])
def test_forward_pass_and_objective_match_reference(architecture) -> None:
    """Compare identical weights rather than different training outcomes."""
    rng = np.random.default_rng(438)
    features = rng.normal(size=(18, 3))
    targets = np.tile([2, 7, 11], 6)

    reference = MLPClassifier(
        hidden_layer_sizes=architecture,
        activation="relu",
        solver="sgd",
        learning_rate_init=0.01,
        batch_size=6,
        max_iter=1,
        random_state=438,
    )

    # One epoch provides fitted parameters for a forward-calculation check.
    # We deliberately do not require this reference fit to converge.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        reference.fit(features, targets)

    _, log_probabilities = _forward_pass(
        features,
        reference.coefs_,
        reference.intercepts_,
    )
    our_probabilities = np.exp(log_probabilities)
    reference_probabilities = reference.predict_proba(features)

    np.testing.assert_allclose(
        our_probabilities,
        reference_probabilities,
        rtol=1e-12,
        atol=1e-12,
    )

    encoded_targets = np.searchsorted(reference.classes_, targets)
    strength = 0.03

    our_loss, _, _ = _loss_and_gradients(
        features,
        encoded_targets,
        reference.coefs_,
        reference.intercepts_,
        l2_strength=strength,
    )

    expected_loss = log_loss(
        targets,
        reference_probabilities,
        labels=reference.classes_,
    )
    expected_loss += strength * sum(
        np.sum(weight**2) for weight in reference.coefs_
    ) / 2

    assert our_loss == pytest.approx(expected_loss, abs=1e-12)