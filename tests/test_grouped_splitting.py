"""Test grouped partitions using constructed data, not local raw files."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.splitting import split_grouped_dataset


@pytest.fixture
def grouped_data():
    """Create twelve mixtures, each measured at two ages."""
    config = load_config("configs/concrete.toml")
    columns = config.split["group_columns"]

    frame = pd.DataFrame(
        {
            column: np.repeat(np.arange(12, dtype=float) + offset, 2)
            for offset, column in enumerate(columns)
        }
    )
    frame["age"] = np.tile([7, 28], 12)
    frame["compressive_strength"] = np.arange(24, dtype=float) + 10
    frame.insert(0, "observation_id", np.arange(1, 25))

    dataset = ProjectDataset(
        observations=frame,
        identifier="observation_id",
        tasks={
            "regression": TaskDefinition(
                name="constructed regression",
                kind=TaskKind.REGRESSION,
                feature_columns=tuple(config.dataset["feature_columns"]),
                target_column="compressive_strength",
                metric="root_mean_squared_error",
            )
        },
        provenance=DatasetProvenance(
            name="Constructed test records",
            source="Generated in the test fixture",
            license="Project test fixture",
            observation_unit="one measurement at a specified age",
        ),
    )
    return dataset, config


def test_partitions_cover_every_row_once(grouped_data):
    """Every observation must appear in exactly one nonempty partition."""
    dataset, config = grouped_data
    parts = split_grouped_dataset(dataset, config)

    assert len(parts.train) > 0
    assert len(parts.validation) > 0
    assert len(parts.test) > 0

    assigned = np.concatenate([parts.train, parts.validation, parts.test])
    np.testing.assert_array_equal(
        np.sort(assigned),
        np.arange(len(dataset.observations)),
    )


def test_mixture_groups_never_overlap(grouped_data):
    """Repeated compositions must remain in the same partition."""
    dataset, config = grouped_data
    parts = split_grouped_dataset(dataset, config)
    columns = config.split["group_columns"]

    def groups(positions):
        values = dataset.observations.iloc[positions][columns].to_numpy()
        return set(map(tuple, values))

    train = groups(parts.train)
    validation = groups(parts.validation)
    test = groups(parts.test)

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_same_seed_reproduces_partitions(grouped_data):
    """Repeated calls with the same configuration must agree."""
    dataset, config = grouped_data
    first = split_grouped_dataset(dataset, config)
    second = split_grouped_dataset(dataset, config)

    np.testing.assert_array_equal(first.train, second.train)
    np.testing.assert_array_equal(first.validation, second.validation)
    np.testing.assert_array_equal(first.test, second.test)


def test_invalid_fractions_are_rejected(grouped_data):
    """Training must retain a positive fraction of the groups."""
    dataset, config = grouped_data
    invalid = replace(
        config,
        split={
            **config.split,
            "test_fraction": 0.6,
            "validation_fraction": 0.5,
        },
    )

    with pytest.raises(ValueError, match="fractions"):
        split_grouped_dataset(dataset, invalid)