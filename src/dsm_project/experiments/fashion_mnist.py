"""Reproducible Fashion-MNIST development comparisons."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from dsm_project.algorithms import create_student_algorithm
from dsm_project.data.fashion_mnist import (
    CLASS_NAMES,
    FashionMNISTData,
    flatten_and_scale,
)
from dsm_project.data.fashion_mnist_splitting import (
    FashionMNISTPartitions,
    split_fashion_mnist_training,
)


@dataclass(frozen=True)
class FashionMNISTDevelopmentResult:
    """Development evidence, selected positions, and training-fitted models."""

    metrics: pd.DataFrame
    models: dict[str, Any]
    full_partitions: FashionMNISTPartitions
    selected_partitions: FashionMNISTPartitions
    observed: NDArray[np.int64]
    predictions: dict[str, NDArray]
    probabilities: dict[str, NDArray]
    configuration: dict[str, Any]
    fit_warnings: dict[str, list[str]]


def _select_positions(
    labels: NDArray[np.int64],
    positions: NDArray[np.int64],
    limit: int | None,
    seed: int,
) -> NDArray[np.int64]:
    """Select a stratified subset strictly within supplied positions."""
    if limit is None:
        return positions.copy()

    if (
        isinstance(limit, bool)
        or not isinstance(limit, Integral)
        or limit <= 0
        or limit > len(positions)
    ):
        raise ValueError("Subset limit must be positive and within partition size")

    if limit == len(positions):
        return positions.copy()

    selected, _ = train_test_split(
        positions,
        train_size=int(limit),
        random_state=seed,
        stratify=labels[positions],
    )

    if not np.array_equal(
        np.unique(labels[selected]),
        np.arange(len(CLASS_NAMES)),
    ):
        raise ValueError("The selected subset must contain all ten categories")

    return np.asarray(selected, dtype=np.int64)


def evaluate_fashion_mnist_development(
    data: FashionMNISTData,
    *,
    training_limit: int | None = 6000,
    validation_limit: int | None = 2000,
    hidden_layer_sizes: tuple[int, ...] = (64, 32),
    learning_rate: float = 0.05,
    max_epochs: int = 10,
    batch_size: int = 128,
    random_state: int = 438,
) -> FashionMNISTDevelopmentResult:
    """Compare classifiers on a reproducible development subset.

    Parameters
    ----------
    data
        Official training data. Official test data are rejected.
    training_limit
        Number of training observations, or None for the full partition.
    validation_limit
        Number of validation observations, or None for the full partition.
    hidden_layer_sizes
        Hidden-layer widths shared by both neural networks.
    learning_rate
        Constant SGD step size shared by both networks.
    max_epochs
        Training epoch budget shared by both networks.
    batch_size
        Mini-batch size shared by both networks.
    random_state
        Seed for partitioning, subset selection, and model randomness.

    Returns
    -------
    FashionMNISTDevelopmentResult
        Metrics, models, selected positions, settings, and fitting warnings.

    Raises
    ------
    ValueError
        If data or experiment settings are invalid.

    Notes
    -----
    The complete official training set is first split into 80% training
    and 20% validation. Subsets are selected within those boundaries.

    Both networks use unregularized cross-entropy for this initial comparison.
    Their initialization differs, so identical training outcomes are not
    expected. Neither uses validation-based early stopping.

    CPU numerical threads are limited to one. Runtime measurements depend
    on the machine and are not a universal performance benchmark.
    """
    full_partitions = split_fashion_mnist_training(
        data,
        validation_fraction=0.20,
        random_state=random_state,
    )

    train_positions = _select_positions(
        data.labels,
        full_partitions.train,
        training_limit,
        (int(random_state) + 1) % 2**32,
    )
    validation_positions = _select_positions(
        data.labels,
        full_partitions.validation,
        validation_limit,
        (int(random_state) + 2) % 2**32,
    )

    # Fixed scaling estimates no statistics from either partition.
    train_x = flatten_and_scale(
        data.images[train_positions]
    ).astype(np.float64)
    train_y = data.labels[train_positions]

    validation_x = flatten_and_scale(
        data.images[validation_positions]
    ).astype(np.float64)
    validation_y = data.labels[validation_positions]

    models: dict[str, Any] = {
        "baseline:training_prior": DummyClassifier(strategy="prior"),
        "student:neural_network": create_student_algorithm(
            "neural_network",
            hidden_layer_sizes=hidden_layer_sizes,
            learning_rate=learning_rate,
            max_epochs=max_epochs,
            batch_size=batch_size,
            l2_strength=0.0,
            tolerance=0.0,
            random_state=random_state,
        ),
        "reference:neural_network": MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="sgd",
            alpha=0.0,
            learning_rate="constant",
            learning_rate_init=learning_rate,
            batch_size=batch_size,
            max_iter=max_epochs,
            momentum=0.0,
            nesterovs_momentum=False,
            early_stopping=False,
            tol=0.0,
            n_iter_no_change=max_epochs + 1,
            random_state=random_state,
        ),
    }

    records = []
    predictions = {}
    probabilities = {}
    fit_warnings = {}
    expected_classes = np.arange(len(CLASS_NAMES))

    with threadpool_limits(limits=1):
        for name, model in models.items():
            started = perf_counter()
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always")
                model.fit(train_x, train_y)
            fit_seconds = perf_counter() - started

            fit_warnings[name] = [
                f"{type(item.message).__name__}: {item.message}"
                for item in recorded
            ]

            if not np.array_equal(model.classes_, expected_classes):
                raise ValueError(f"Unexpected probability class order for {name}")

            started = perf_counter()
            probability = model.predict_proba(validation_x)
            prediction_seconds = perf_counter() - started

            if probability.shape != (len(validation_y), len(CLASS_NAMES)):
                raise ValueError(f"Unexpected probability shape from {name}")
            if not np.isfinite(probability).all():
                raise ValueError(f"Nonfinite probabilities from {name}")
            if ((probability < 0) | (probability > 1)).any():
                raise ValueError(f"Invalid probability range from {name}")
            if not np.allclose(probability.sum(axis=1), 1.0):
                raise ValueError(f"Probability rows do not sum to one for {name}")

            predicted = model.classes_[probability.argmax(axis=1)]
            probabilities[name] = probability
            predictions[name] = predicted

            records.append(
                {
                    "model": name,
                    "accuracy": accuracy_score(validation_y, predicted),
                    "balanced_accuracy": balanced_accuracy_score(
                        validation_y, predicted
                    ),
                    "macro_f1": f1_score(
                        validation_y,
                        predicted,
                        labels=expected_classes,
                        average="macro",
                        zero_division=0,
                    ),
                    "log_loss": log_loss(
                        validation_y, probability, labels=expected_classes
                    ),
                    "fit_seconds": fit_seconds,
                    "prediction_seconds": prediction_seconds,
                    "training_rows": len(train_y),
                    "validation_rows": len(validation_y),
                }
            )

    return FashionMNISTDevelopmentResult(
        metrics=pd.DataFrame(records),
        models=models,
        full_partitions=full_partitions,
        selected_partitions=FashionMNISTPartitions(
            train=train_positions,
            validation=validation_positions,
        ),
        observed=validation_y.copy(),
        predictions=predictions,
        probabilities=probabilities,
        configuration={
            "random_state": int(random_state),
            "validation_fraction": 0.20,
            "training_limit": training_limit,
            "validation_limit": validation_limit,
            "hidden_layer_sizes": hidden_layer_sizes,
            "learning_rate": learning_rate,
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "l2_strength": 0.0,
            "numerical_threads": 1,
            "pixel_scaling": "fixed division by 255",
        },
        fit_warnings=fit_warnings,
    )