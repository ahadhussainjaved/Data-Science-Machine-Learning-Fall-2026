"""Evaluate breast cancer classifiers without scoring final-test rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind
from dsm_project.data.stratified_splitting import (
    StratifiedPartitions,
    split_stratified_dataset,
)


@dataclass(frozen=True)
class BreastCancerDevelopmentResult:
    """Validation evidence and models fitted using training rows only."""

    metrics: pd.DataFrame
    models: dict[str, Any]
    partitions: StratifiedPartitions
    observed: np.ndarray
    predictions: dict[str, np.ndarray]
    probabilities: dict[str, np.ndarray]


def evaluate_breast_cancer_development(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    learning_rate: float = 0.1,
    max_iterations: int = 20_000,
    l2_strength: float = 0.01,
    threshold: float = 0.5,
) -> BreastCancerDevelopmentResult:
    """Compare a baseline, student classifier, and matched reference.

    Parameters
    ----------
    dataset
        Validated observations with malignant encoded as class one.
    config
        Task and stratified partition configuration.
    learning_rate
        Student gradient-descent step size.
    max_iterations
        Maximum number of student gradient updates.
    l2_strength
        Nonnegative penalty added to the mean training log loss.
    threshold
        Probability threshold for class-one predictions, strictly
        between zero and one. Default 0.5 is a development convention,
        not an established clinical operating threshold.

    Returns
    -------
    BreastCancerDevelopmentResult
        Validation metrics, probabilities, predictions, and fitted models.

    Raises
    ------
    ValueError
        If task semantics, labels, settings, or probabilities are invalid.

    Notes
    -----
    Preprocessing and models use training rows only. Final-test rows
    are reserved but are not fitted or scored. ROC AUC and average
    precision use probabilities rather than thresholded predictions.
    """
    task = dataset.tasks.get("classification")
    if (
        task is None
        or task.kind is not TaskKind.CLASSIFICATION
        or task.target_column != "is_malignant"
    ):
        raise ValueError("Classification target must be is_malignant")
    if config.tasks["classification"].get("positive_event") != "malignant":
        raise ValueError("The positive event must be malignant")
    if not np.isfinite(l2_strength) or l2_strength < 0:
        raise ValueError("l2_strength must be finite and nonnegative")
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")

    partitions = split_stratified_dataset(dataset, config)
    frame = dataset.observations
    features = list(task.feature_columns)

    training = frame.iloc[partitions.train]
    validation = frame.iloc[partitions.validation]

    train_x = training.loc[:, features]
    train_y = training.loc[:, task.target_column]
    validation_x = validation.loc[:, features]
    validation_y = validation.loc[:, task.target_column]

    if not np.array_equal(np.unique(train_y), [0, 1]):
        raise ValueError("Training labels must contain both zero and one")
    if not np.array_equal(np.unique(validation_y), [0, 1]):
        raise ValueError("Validation labels must contain both zero and one")

    # Match mean log loss + l2_strength * ||w||² / 2.
    reference_c = (
        np.inf if l2_strength == 0 else 1 / (len(training) * l2_strength)
    )

    models: dict[str, Any] = {
        "baseline:training_prior": DummyClassifier(strategy="prior"),
        "student:logistic_regression": make_pipeline(
            StandardScaler(),
            create_student_algorithm(
                "logistic_regression",
                learning_rate=learning_rate,
                max_iterations=max_iterations,
                l2_strength=l2_strength,
            ),
        ),
        "reference:logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=reference_c,
                l1_ratio=0,
                solver="newton-cholesky",
                tol=1e-10,
                max_iter=1000,
            ),
        ),
    }

    records = []
    predictions = {}
    probabilities = {}

    for name, model in models.items():
        model.fit(train_x, train_y)

        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError(f"Unexpected probability class order for {name}")

        probability = np.asarray(
            model.predict_proba(validation_x)[:, 1],
            dtype=float,
        )
        if not np.isfinite(probability).all():
            raise ValueError(f"Nonfinite probabilities from {name}")
        if ((probability < 0) | (probability > 1)).any():
            raise ValueError(f"Invalid probability range from {name}")

        predicted = (probability >= threshold).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(
            validation_y, predicted, labels=[0, 1]
        ).ravel()

        probabilities[name] = probability
        predictions[name] = predicted
        records.append(
            {
                "model": name,
                "balanced_accuracy": balanced_accuracy_score(
                    validation_y, predicted
                ),
                "accuracy": accuracy_score(validation_y, predicted),
                "malignant_recall": recall_score(
                    validation_y, predicted, pos_label=1
                ),
                "benign_recall": recall_score(
                    validation_y, predicted, pos_label=0
                ),
                "malignant_precision": precision_score(
                    validation_y, predicted, zero_division=0
                ),
                "roc_auc": roc_auc_score(validation_y, probability),
                "average_precision": average_precision_score(
                    validation_y, probability
                ),
                "log_loss": log_loss(
                    validation_y, probability, labels=[0, 1]
                ),
                "brier_score": brier_score_loss(
                    validation_y, probability
                ),
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
                "threshold": threshold,
                "training_rows": len(training),
                "validation_rows": len(validation),
            }
        )

    return BreastCancerDevelopmentResult(
        metrics=pd.DataFrame(records),
        models=models,
        partitions=partitions,
        observed=validation_y.to_numpy(dtype=np.int64),
        predictions=predictions,
        probabilities=probabilities,
    )