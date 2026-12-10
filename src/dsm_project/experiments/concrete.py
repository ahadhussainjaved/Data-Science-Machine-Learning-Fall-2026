"""Compare concrete regression models without evaluating the final test set."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind
from dsm_project.data.splitting import GroupedPartitions, split_grouped_dataset


@dataclass(frozen=True)
class ConcreteDevelopmentResult:
    """Validation evidence and training-fitted models."""

    metrics: pd.DataFrame
    models: dict[str, Any]
    partitions: GroupedPartitions
    observed: np.ndarray
    predictions: dict[str, np.ndarray]


def evaluate_concrete_development(
    dataset: ProjectDataset,
    config: ProjectConfig,
    *,
    learning_rate: float = 0.05,
    max_iterations: int = 20_000,
) -> ConcreteDevelopmentResult:
    """Fit candidates on training rows and evaluate validation rows only.

    Parameters
    ----------
    dataset
        Validated concrete measurements.
    config
        Configuration specifying tasks and grouped partition boundaries.
    learning_rate
        Student model gradient-descent step size.
    max_iterations
        Maximum number of student model updates.

    Returns
    -------
    ConcreteDevelopmentResult
        Validation metrics, fitted models, and diagnostic predictions.

    Raises
    ------
    ValueError
        If the declared task is not regression.

    Notes
    -----
    Each scaler learns from training rows only. Final-test rows are
    reserved by the splitter but are not used for fitting or scoring.
    """
    task = dataset.tasks["regression"]
    if task.kind is not TaskKind.REGRESSION or task.target_column is None:
        raise ValueError("A regression task with a target is required")

    partitions = split_grouped_dataset(dataset, config)
    frame = dataset.observations
    features = list(task.feature_columns)

    training = frame.iloc[partitions.train]
    validation = frame.iloc[partitions.validation]

    train_x = training.loc[:, features]
    train_y = training.loc[:, task.target_column]
    validation_x = validation.loc[:, features]
    validation_y = validation.loc[:, task.target_column]

    models: dict[str, Any] = {
        "baseline:training_mean": DummyRegressor(strategy="mean"),
        "student:concrete_linear_regression": make_pipeline(
            StandardScaler(),
            create_student_algorithm(
                "concrete_linear_regression",
                learning_rate=learning_rate,
                max_iterations=max_iterations,
            ),
        ),
        "reference:linear_regression": make_pipeline(
            StandardScaler(),
            LinearRegression(),
        ),
    }

    records = []
    predictions = {}

    for name, model in models.items():
        model.fit(train_x, train_y)
        predicted = np.asarray(model.predict(validation_x), dtype=float)
        if not np.isfinite(predicted).all():
            raise ValueError(f"Nonfinite predictions from {name}")

        predictions[name] = predicted
        records.append(
            {
                "model": name,
                "validation_rmse_mpa": root_mean_squared_error(
                    validation_y, predicted
                ),
                "validation_mae_mpa": mean_absolute_error(
                    validation_y, predicted
                ),
                "validation_r2": r2_score(validation_y, predicted),
                "training_rows": len(training),
                "validation_rows": len(validation),
            }
        )

    return ConcreteDevelopmentResult(
        metrics=pd.DataFrame(records),
        models=models,
        partitions=partitions,
        observed=validation_y.to_numpy(dtype=float),
        predictions=predictions,
    )