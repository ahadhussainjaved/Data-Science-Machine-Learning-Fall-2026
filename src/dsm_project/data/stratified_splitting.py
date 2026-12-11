"""Create reproducible stratified classification partitions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset, TaskKind


@dataclass(frozen=True)
class StratifiedPartitions:
    """Row positions for separate training, validation, and test sets."""

    train: NDArray[np.int64]
    validation: NDArray[np.int64]
    test: NDArray[np.int64]


def split_stratified_dataset(
    dataset: ProjectDataset,
    config: ProjectConfig,
) -> StratifiedPartitions:
    """Partition classification rows while preserving class proportions.

    Parameters
    ----------
    dataset
        Validated observations with a classification target.
    config
        Configuration defining split fractions and the random seed.
        Validation and test fractions refer to the complete dataset.

    Returns
    -------
    StratifiedPartitions
        Integer row positions for use with DataFrame.iloc.

    Raises
    ------
    ValueError
        If the task, fractions, labels, or class counts are unsuitable.

    Notes
    -----
    Labels are used only to stratify the partitions. No preprocessing
    or model is fitted. This is a row-level split, not a patient-group split.
    """
    dataset.validate()

    if config.split.get("strategy") != "stratified":
        raise ValueError("The configured split strategy must be stratified")

    task = dataset.tasks.get("classification")
    if (
        task is None
        or task.kind is not TaskKind.CLASSIFICATION
        or task.target_column is None
    ):
        raise ValueError("A classification task with a target is required")

    test_fraction = float(config.split["test_fraction"])
    validation_fraction = float(config.split["validation_fraction"])

    if not (
        0 < test_fraction < 1
        and 0 < validation_fraction < 1
        and test_fraction + validation_fraction < 1
    ):
        raise ValueError("Split fractions must be positive and sum to less than one")

    target = dataset.observations[task.target_column]
    if target.isna().any():
        raise ValueError("Classification labels must not be missing")

    labels = target.to_numpy()
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 2:
        raise ValueError("This splitter requires exactly two classes")
    if counts.min() < 3:
        raise ValueError("Each class requires at least three observations")

    positions = np.arange(len(labels), dtype=np.int64)
    seed = int(config.split["random_state"])

    # Reserve final-test observations before splitting development data.
    development, test = train_test_split(
        positions,
        test_size=test_fraction,
        random_state=seed,
        stratify=labels,
    )

    # Express the total validation fraction relative to development rows.
    train, validation = train_test_split(
        development,
        test_size=validation_fraction / (1 - test_fraction),
        random_state=seed + 1,
        stratify=labels[development],
    )

    return StratifiedPartitions(
        train=np.asarray(train, dtype=np.int64),
        validation=np.asarray(validation, dtype=np.int64),
        test=np.asarray(test, dtype=np.int64),
    )