"""A NumPy multilayer classifier trained with mini-batch gradient descent."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.neural_network_math import (
    _forward_pass,
    _loss_and_gradients,
)


class NumpyMLPClassifier(ClassifierMixin, BaseEstimator):
    """Fit a multiclass neural network with ReLU and softmax.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(64, 32)
        Positive widths of one or more hidden layers.
    learning_rate : float, default=0.05
        Positive mini-batch gradient-descent step size.
    max_epochs : int, default=20
        Maximum number of complete passes through training observations.
    batch_size : int, default=128
        Maximum number of observations per parameter update.
    l2_strength : float, default=0.0001
        Nonnegative weight penalty. Biases are not penalized.
    tolerance : float, default=1e-5
        Nonnegative full-training gradient-norm stopping threshold.
    random_state : int, default=438
        Seed controlling initialization and training-order shuffling.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Sorted integer class labels corresponding to probability columns.
    coefs_ : list of ndarray
        Fitted weight matrices, ordered from input to output.
    intercepts_ : list of ndarray
        Fitted bias vectors.
    n_features_in_ : int
        Number of input features.
    n_outputs_ : int
        Number of classes.
    n_layers_ : int
        Number of layers including input and output.
    n_iter_ : int
        Number of completed training epochs.
    n_updates_ : int
        Number of completed mini-batch parameter updates.
    loss_curve_ : ndarray
        Full-training objective before training and after each epoch.
    gradient_norm_history_ : ndarray
        Full-training gradient norms corresponding to loss_curve_.
    converged_ : bool
        Whether the gradient norm reached the tolerance.

    Notes
    -----
    The objective is mean multiclass cross-entropy plus
    l2_strength * sum(||weight||²) / 2.

    Initialization uses He scaling for hidden layers and inverse-input-width
    scaling for the output layer. Biases start at zero.

    Reaching max_epochs does not by itself indicate convergence.
    Validation and test observations are not used by fit.
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        learning_rate: float = 0.05,
        max_epochs: int = 20,
        batch_size: int = 128,
        l2_strength: float = 0.0001,
        tolerance: float = 1e-5,
        random_state: int = 438,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.l2_strength = l2_strength
        self.tolerance = tolerance
        self.random_state = random_state

    def _validate_parameters(self) -> None:
        """Reject unsupported architecture and optimization settings."""
        if (
            not isinstance(self.hidden_layer_sizes, tuple)
            or not self.hidden_layer_sizes
            or any(
                isinstance(width, bool)
                or not isinstance(width, Integral)
                or width <= 0
                for width in self.hidden_layer_sizes
            )
        ):
            raise ValueError("hidden_layer_sizes must be a nonempty positive tuple")

        for name in ("max_epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be a positive integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

        for name in ("l2_strength", "tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

        if (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or not 0 <= self.random_state < 2**32
        ):
            raise ValueError("random_state must be an integer from 0 to 2**32 - 1")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the network using finite features and integer class labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features. Scale them appropriately before fitting.
        targets : array-like of shape (n_samples,)
            Integer labels containing at least two distinct classes.

        Returns
        -------
        self
            Fitted classifier.

        Raises
        ------
        ValueError
            If parameters or training inputs are invalid.
        FloatingPointError
            If optimization produces nonfinite values.
        """
        self._validate_parameters()

        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets)

        if x.ndim != 2 or 0 in x.shape:
            raise ValueError("features must be a nonempty two-dimensional array")
        if y.shape != (len(x),):
            raise ValueError("targets must have one label per observation")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        if not np.issubdtype(y.dtype, np.integer):
            raise ValueError("targets must contain integer class labels")

        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Training requires at least two distinct classes")

        rng = np.random.default_rng(int(self.random_state))
        widths = (x.shape[1], *self.hidden_layer_sizes, len(classes))
        weights = []
        biases = []

        for layer in range(len(widths) - 1):
            input_width = widths[layer]
            output_width = widths[layer + 1]
            scale = np.sqrt(
                (2.0 if layer < len(widths) - 2 else 1.0) / input_width
            )
            weights.append(
                rng.normal(
                    scale=scale,
                    size=(input_width, output_width),
                )
            )
            biases.append(np.zeros(output_width, dtype=float))

        losses = []
        gradient_norms = []
        updates = 0
        converged = False

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for epoch in range(self.max_epochs + 1):
                loss, gradient_w, gradient_b = _loss_and_gradients(
                    x,
                    encoded,
                    weights,
                    biases,
                    self.l2_strength,
                )
                norm = float(
                    np.sqrt(
                        sum(
                            float(np.sum(gradient**2))
                            for gradient in [*gradient_w, *gradient_b]
                        )
                    )
                )

                if not np.isfinite(loss) or not np.isfinite(norm):
                    raise FloatingPointError("Optimization became nonfinite")

                losses.append(loss)
                gradient_norms.append(norm)
                converged = norm <= self.tolerance

                if converged or epoch == self.max_epochs:
                    break

                order = rng.permutation(len(x))
                for start in range(0, len(x), self.batch_size):
                    positions = order[start : start + self.batch_size]
                    _, gradient_w, gradient_b = _loss_and_gradients(
                        x[positions],
                        encoded[positions],
                        weights,
                        biases,
                        self.l2_strength,
                    )

                    weights = [
                        weight - self.learning_rate * gradient
                        for weight, gradient in zip(
                            weights, gradient_w, strict=True
                        )
                    ]
                    biases = [
                        bias - self.learning_rate * gradient
                        for bias, gradient in zip(
                            biases, gradient_b, strict=True
                        )
                    ]
                    updates += 1

        self.classes_ = classes
        self.coefs_ = weights
        self.intercepts_ = biases
        self.n_features_in_ = x.shape[1]
        self.n_outputs_ = len(classes)
        self.n_layers_ = len(widths)
        self.n_iter_ = epoch
        self.n_updates_ = updates
        self.loss_curve_ = np.asarray(losses, dtype=float)
        self.gradient_norm_history_ = np.asarray(gradient_norms, dtype=float)
        self.converged_ = converged
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities in classes_ order.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Inputs with the training feature order and preprocessing.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probability rows summing to one.

        Raises
        ------
        RuntimeError
            If the classifier has not been fitted.
        ValueError
            If feature shape or values are invalid.
        FloatingPointError
            If prediction calculations overflow.
        """
        if not hasattr(self, "coefs_"):
            raise RuntimeError("fit must be called before predict_proba")

        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            _, log_probabilities = _forward_pass(
                x, self.coefs_, self.intercepts_
            )
            probabilities = np.exp(log_probabilities)

        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Predicted probabilities became nonfinite")
        return probabilities

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict labels by selecting the largest class probability.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Inputs accepted by predict_proba.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels from classes_. Ties select the first class in that order.
        """
        positions = self.predict_proba(features).argmax(axis=1)
        return self.classes_[positions]