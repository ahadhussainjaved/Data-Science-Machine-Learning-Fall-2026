"""Affine linear regression using batch gradient descent."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class ConcreteLinearRegressor(RegressorMixin, BaseEstimator):
    """Minimize half the mean squared error using batch gradient descent.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Positive step size. Features should be scaled before fitting.
    max_iterations : int, default=10000
        Maximum number of gradient updates.
    tolerance : float, default=1e-8
        Nonnegative gradient-norm threshold for convergence.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted feature weights.
    intercept_ : float
        Fitted bias.
    n_features_in_ : int
        Number of features seen during fitting.
    n_iter_ : int
        Number of completed gradient updates.
    loss_history_ : ndarray
        Initial objective and objective after each update.
    converged_ : bool
        Whether the final gradient norm satisfies the tolerance.

    Notes
    -----
    The objective is J(w, b) = ||Xw + b - y||² / (2n).
    Weights and bias start at zero, making fitting deterministic.
    No regularization is applied.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.01,
        max_iterations: int = 10_000,
        tolerance: float = 1e-8,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit weights and bias from finite, aligned training arrays.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Continuous training targets.

        Returns
        -------
        self
            Fitted estimator.

        Raises
        ------
        ValueError
            If parameters, shapes, or numeric values are invalid.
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

        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if x.ndim != 2 or 0 in x.shape:
            raise ValueError("features must be a nonempty two-dimensional array")
        if y.shape != (len(x),):
            raise ValueError("targets must have one value per observation")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("features and targets must be finite")

        weights = np.zeros(x.shape[1], dtype=float)
        bias = 0.0
        losses = []
        converged = False

        # Evaluate the initial state and every state after an update.
        for iteration in range(self.max_iterations + 1):
            with np.errstate(over="raise", invalid="raise"):
                residual = x @ weights + bias - y
                loss = float(0.5 * np.mean(residual**2))
                gradient_w = x.T @ residual / len(x)
                gradient_b = float(residual.mean())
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

        self.coef_ = weights
        self.intercept_ = bias
        self.n_features_in_ = x.shape[1]
        self.n_iter_ = iteration
        self.loss_history_ = np.asarray(losses, dtype=float)
        self.converged_ = converged
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict one continuous value per row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Inputs in the same feature order used during fitting.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted target values.

        Raises
        ------
        RuntimeError
            If the estimator has not been fitted.
        ValueError
            If input shape or numeric values are invalid.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")

        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        return x @ self.coef_ + self.intercept_