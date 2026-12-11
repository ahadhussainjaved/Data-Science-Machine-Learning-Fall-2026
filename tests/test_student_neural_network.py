"""Verify the NumPy neural-network estimator on constructed examples."""

import numpy as np
import pytest
from sklearn.base import clone

from dsm_project.algorithms.student.neural_network import NumpyMLPClassifier
from dsm_project.algorithms.student.neural_network_math import (
    _loss_and_gradients,
)


@pytest.fixture(scope="module")
def toy_data():
    """Construct three clearly separated classes with nonconsecutive labels."""
    rng = np.random.default_rng(438)
    centers = np.array([[-2.0, -2.0], [2.0, -2.0], [0.0, 2.0]])
    features = np.vstack(
        [rng.normal(loc=center, scale=0.15, size=(30, 2)) for center in centers]
    )
    targets = np.repeat([2, 7, 11], 30)
    return features, targets


@pytest.fixture(scope="module")
def trained_model(toy_data):
    """Train a small network without external files."""
    features, targets = toy_data
    return NumpyMLPClassifier(
        hidden_layer_sizes=(8,),
        learning_rate=0.1,
        max_epochs=150,
        batch_size=30,
        l2_strength=0.001,
        tolerance=0,
        random_state=438,
    ).fit(features, targets)


def test_learns_separated_classes(toy_data, trained_model):
    """The network should learn this deliberately simple classification task."""
    features, targets = toy_data

    assert np.mean(trained_model.predict(features) == targets) >= 0.98
    assert trained_model.loss_curve_[-1] < trained_model.loss_curve_[0]


def test_probability_and_class_contracts(toy_data, trained_model):
    """Check probability normalization and original-label mapping."""
    features, _ = toy_data
    probabilities = trained_model.predict_proba(features)

    assert probabilities.shape == (90, 3)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    np.testing.assert_array_equal(trained_model.classes_, [2, 7, 11])
    np.testing.assert_array_equal(
        trained_model.predict(features),
        trained_model.classes_[probabilities.argmax(axis=1)],
    )


def test_fitted_state_and_epoch_accounting(trained_model):
    """Check parameter shapes and recorded training progress."""
    assert trained_model.n_features_in_ == 2
    assert trained_model.n_outputs_ == 3
    assert trained_model.n_layers_ == 3
    assert trained_model.coefs_[0].shape == (2, 8)
    assert trained_model.coefs_[1].shape == (8, 3)
    assert trained_model.intercepts_[0].shape == (8,)
    assert trained_model.intercepts_[1].shape == (3,)
    assert trained_model.n_iter_ == 150
    assert trained_model.n_updates_ == 450
    assert len(trained_model.loss_curve_) == 151
    assert len(trained_model.gradient_norm_history_) == 151
    assert np.isfinite(trained_model.loss_curve_).all()


def test_clone_preserves_settings_without_fitted_state(trained_model):
    """Support standard estimator cloning without retaining learned weights."""
    copied = clone(trained_model)

    assert copied.get_params() == trained_model.get_params()
    assert not hasattr(copied, "coefs_")


def test_same_seed_reproduces_training(toy_data):
    """Initialization and mini-batch shuffling must be reproducible."""
    features, targets = toy_data
    parameters = {
        "hidden_layer_sizes": (5,),
        "max_epochs": 3,
        "batch_size": 17,
        "random_state": 438,
        "tolerance": 0,
    }
    first = NumpyMLPClassifier(**parameters).fit(features, targets)
    second = NumpyMLPClassifier(**parameters).fit(features, targets)

    for left, right in zip(first.coefs_, second.coefs_, strict=True):
        np.testing.assert_array_equal(left, right)
    for left, right in zip(first.intercepts_, second.intercepts_, strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(first.loss_curve_, second.loss_curve_)

    # The final incomplete batch must also receive an update.
    assert first.n_updates_ == 3 * 6


def test_one_full_batch_update_matches_verified_gradients(toy_data):
    """Check the optimizer against the separately tested mathematical core."""
    features, targets = toy_data
    common = {
        "hidden_layer_sizes": (3,),
        "learning_rate": 0.05,
        "max_epochs": 1,
        "batch_size": len(features),
        "l2_strength": 0.1,
        "random_state": 438,
    }

    initial = NumpyMLPClassifier(
        **common, tolerance=1e10
    ).fit(features, targets)
    assert initial.n_iter_ == 0
    assert initial.n_updates_ == 0
    assert initial.converged_

    encoded = np.searchsorted(initial.classes_, targets)
    _, gradient_w, gradient_b = _loss_and_gradients(
        features,
        encoded,
        initial.coefs_,
        initial.intercepts_,
        l2_strength=0.1,
    )
    updated = NumpyMLPClassifier(
        **common, tolerance=0
    ).fit(features, targets)

    assert updated.n_iter_ == 1
    assert updated.n_updates_ == 1

    for index in range(len(initial.coefs_)):
        np.testing.assert_allclose(
            updated.coefs_[index],
            initial.coefs_[index] - 0.05 * gradient_w[index],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            updated.intercepts_[index],
            initial.intercepts_[index] - 0.05 * gradient_b[index],
            atol=1e-12,
        )


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_prediction_requires_fit(method):
    """Reject both prediction methods before fitting."""
    with pytest.raises(RuntimeError, match="fit must be called"):
        getattr(NumpyMLPClassifier(), method)([[0.0, 1.0]])


@pytest.mark.parametrize(
    "parameters",
    [
        {"hidden_layer_sizes": ()},
        {"hidden_layer_sizes": (0,)},
        {"hidden_layer_sizes": (2.5,)},
        {"hidden_layer_sizes": (True,)},
        {"learning_rate": 0},
        {"learning_rate": np.nan},
        {"max_epochs": 0},
        {"max_epochs": 1.5},
        {"batch_size": 0},
        {"l2_strength": -1},
        {"tolerance": -1},
        {"random_state": -1},
        {"random_state": True},
    ],
)
def test_invalid_parameters_are_rejected(toy_data, parameters):
    """Reject invalid architecture and optimization settings."""
    features, targets = toy_data

    with pytest.raises(ValueError):
        NumpyMLPClassifier(**parameters).fit(features, targets)


@pytest.mark.parametrize(
    ("features", "targets"),
    [
        ([0.0, 1.0], [0, 1]),
        ([[0.0], [1.0]], [0]),
        ([[0.0], [np.nan]], [0, 1]),
        ([[0.0], [np.inf]], [0, 1]),
        ([[0.0], [1.0]], [0.0, 1.0]),
        ([[0.0], [1.0]], [1, 1]),
        ([], []),
    ],
)
def test_invalid_training_data_are_rejected(features, targets):
    """Reject unsuitable shapes, feature values, and target encodings."""
    with pytest.raises(ValueError):
        NumpyMLPClassifier().fit(features, targets)


def test_invalid_prediction_inputs_are_rejected(trained_model):
    """Reject mismatched feature counts and nonfinite values."""
    with pytest.raises(ValueError, match="wrong shape"):
        trained_model.predict_proba([[1.0]])

    with pytest.raises(ValueError, match="finite"):
        trained_model.predict_proba([[np.nan, 1.0]])