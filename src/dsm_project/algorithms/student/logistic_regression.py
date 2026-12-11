"""Binary logistic regression using stable batch gradient descent."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


def _sigmoid(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute sigmoid probabilities without overflowing exponentials."""
    probabilities = np.empty_like(scores, dtype=float)
    positive = scores >= 0

    probabilities[positive] = 1 / (1 + np.exp(-scores[positive]))
    exponentials = np.exp(scores[~positive])
    probabilities[~positive] = exponentials / (1 + exponentials)
    return probabilities


def _loss_and_gradient(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    bias: float,
    l2_strength: float,
) -> tuple[float, NDArray[np.float64], float]:
    """Compute mean log loss plus L2 penalty and its gradients."""
    scores = features @ weights + bias
    probabilities = _sigmoid(scores)

    loss = np.mean(np.logaddexp(0, scores) - targets * scores)
    loss += 0.5 * l2_strength * (weights @ weights)

    residuals = probabilities - targets
    gradient_w = features.T @ residuals / len(features)
    gradient_w += l2_strength * weights
    gradient_b = float(residuals.mean())

    return float(loss), gradient_w, gradient_b


class BatchLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Fit binary logistic regression with optional L2 regularization.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Positive gradient-descent step size. Scale features before fitting.
    max_iterations : int, default=20000
        Maximum number of gradient updates.
    tolerance : float, default=1e-7
        Nonnegative gradient-norm stopping threshold.
    l2_strength : float, default=0.01
        Nonnegative weight penalty. The intercept is not penalized.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Class order, always [0, 1].
    coef_ : ndarray of shape (1, n_features)
        Fitted feature weights.
    intercept_ : ndarray of shape (1,)
        Fitted intercept.
    n_features_in_ : int
        Number of training features.
    n_iter_ : int
        Number of completed gradient updates.
    loss_history_ : ndarray
        Initial objective and objective after each update.
    converged_ : bool
        Whether the gradient norm reached the tolerance.

    Notes
    -----
    The objective is mean binary log loss plus
    l2_strength * ||weights||² / 2. Initialization is zero and deterministic.
    Both classes must be present during fitting.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 20_000,
        tolerance: float = 1e-7,
        l2_strength: float = 0.01,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l2_strength = l2_strength

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the classifier on finite inputs and binary labels.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Labels containing both zero and one.

        Returns
        -------
        self
            Fitted classifier.

        Raises
        ------
        ValueError
            If parameters, shapes, or values are invalid.
        FloatingPointError
            If optimization produces nonfinite values.
        """
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if (
            isinstance(self.max_iterations, bool)
            or not isinstance(self.max_iterations, Integral)
            or self.max_iterations <= 0
        ):
            raise ValueError("max_iterations must be a positive integer")
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if not np.isfinite(self.l2_strength) or self.l2_strength < 0:
            raise ValueError("l2_strength must be finite and nonnegative")

        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)

        if x.ndim != 2 or 0 in x.shape:
            raise ValueError("features must be a nonempty two-dimensional array")
        if y.shape != (len(x),):
            raise ValueError("targets must have one label per observation")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features and targets must be finite")
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("targets must contain both binary classes zero and one")

        weights = np.zeros(x.shape[1], dtype=float)
        bias = 0.0
        losses = []
        converged = False

        for iteration in range(self.max_iterations + 1):
            with np.errstate(over="raise", invalid="raise"):
                loss, gradient_w, gradient_b = _loss_and_gradient(
                    x, y, weights, bias, self.l2_strength
                )
                gradient_norm = float(
                    np.sqrt(gradient_w @ gradient_w + gradient_b**2)
                )

            if not np.isfinite(loss) or not np.isfinite(gradient_norm):
                raise FloatingPointError("Optimization produced nonfinite values")
            losses.append(loss)

            if gradient_norm <= self.tolerance:
                converged = True
                break
            if iteration == self.max_iterations:
                break

            with np.errstate(over="raise", invalid="raise"):
                weights -= self.learning_rate * gradient_w
                bias -= self.learning_rate * gradient_b

        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.coef_ = weights.reshape(1, -1)
        self.intercept_ = np.array([bias], dtype=float)
        self.n_features_in_ = x.shape[1]
        self.n_iter_ = iteration
        self.loss_history_ = np.asarray(losses, dtype=float)
        self.converged_ = converged
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return probabilities in class order [0, 1].

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Inputs in the same feature order used during fitting.

        Returns
        -------
        ndarray of shape (n_samples, 2)
            Class-zero and class-one probabilities.

        Raises
        ------
        RuntimeError
            If fitting has not completed.
        ValueError
            If prediction inputs are invalid.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict_proba")

        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")

        with np.errstate(over="raise", invalid="raise"):
            scores = x @ self.coef_[0] + self.intercept_[0]
        if not np.isfinite(scores).all():
            raise ValueError("Prediction scores must be finite")

        positive_probability = _sigmoid(scores)
        return np.column_stack(
            [1 - positive_probability, positive_probability]
        )

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Predict binary labels using a probability threshold of 0.5.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Inputs accepted by predict_proba.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels, with ties assigned to class one.
        """
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int64)