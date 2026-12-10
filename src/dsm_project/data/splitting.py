"""Create reproducible partitions without separating repeated mixtures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import GroupShuffleSplit

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset


@dataclass(frozen=True)
class GroupedPartitions:
    """Row positions for three partitions with no shared mixture groups."""

    train: NDArray[np.int64]
    validation: NDArray[np.int64]
    test: NDArray[np.int64]


def split_grouped_dataset(
    dataset: ProjectDataset,
    config: ProjectConfig,
) -> GroupedPartitions:
    """Split observations while keeping identical compositions together.

    Parameters
    ----------
    dataset
        Validated observations to partition.
    config
        Configuration defining group columns, fractions, and random seed.
        Validation and test fractions refer to the total number of groups.

    Returns
    -------
    GroupedPartitions
        Integer row positions for use with DataFrame.iloc. Actual row
        fractions may differ because groups have different sizes.

    Raises
    ------
    ValueError
        If fractions, group columns, or available groups are invalid.

    Notes
    -----
    This function does not fit preprocessing or inspect target values.
    """
    dataset.validate()
    frame = dataset.observations

    test_fraction = float(config.split["test_fraction"])
    validation_fraction = float(config.split["validation_fraction"])

    if not (
        0 < test_fraction < 1
        and 0 < validation_fraction < 1
        and test_fraction + validation_fraction < 1
    ):
        raise ValueError("Split fractions must be positive and sum to less than one")

    group_columns = list(config.split.get("group_columns", []))
    if not group_columns:
        raise ValueError("At least one group column must be configured")
    if not set(group_columns).issubset(frame.columns):
        raise ValueError("Configured group columns are missing from the dataset")
    if frame[group_columns].isna().any().any():
        raise ValueError("Group columns must not contain missing values")

    group_keys = pd.MultiIndex.from_frame(frame[group_columns])
    groups, unique_groups = pd.factorize(group_keys, sort=True)
    if len(unique_groups) < 3:
        raise ValueError("At least three distinct groups are required")

    seed = int(config.split["random_state"])

    # Reserve final-test groups before creating development partitions.
    outer_split = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction,
        random_state=seed,
    )
    development, test = next(outer_split.split(frame, groups=groups))

    # Convert the total validation fraction to a development-set fraction.
    inner_split = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction / (1 - test_fraction),
        random_state=seed + 1,
    )
    train_local, validation_local = next(
        inner_split.split(
            frame.iloc[development],
            groups=groups[development],
        )
    )

    return GroupedPartitions(
        train=np.asarray(development[train_local], dtype=np.int64),
        validation=np.asarray(development[validation_local], dtype=np.int64),
        test=np.asarray(test, dtype=np.int64),
    )