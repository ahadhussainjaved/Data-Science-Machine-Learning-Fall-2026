"""Verify stratified partitions and their reproducibility."""

from dataclasses import replace

import numpy as np
import pytest

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.stratified_splitting import split_stratified_dataset


@pytest.fixture
def classification_data():
    """Load the packaged dataset and its declared split configuration."""
    config = load_config("configs/breast_cancer.toml")
    dataset = load_project_dataset(config)
    return dataset, config


def test_every_row_appears_exactly_once(classification_data):
    """Verify complete coverage without duplicated row assignments."""
    dataset, config = classification_data
    parts = split_stratified_dataset(dataset, config)

    assigned = np.concatenate([parts.train, parts.validation, parts.test])

    np.testing.assert_array_equal(
        np.sort(assigned),
        np.arange(len(dataset.observations)),
    )
    assert len(parts.train) == 341
    assert len(parts.validation) == 114
    assert len(parts.test) == 114


def test_class_proportions_are_preserved(classification_data):
    """Each partition should approximate the overall malignant fraction."""
    dataset, config = classification_data
    parts = split_stratified_dataset(dataset, config)
    labels = dataset.observations["is_malignant"].to_numpy()
    overall_fraction = labels.mean()

    for positions in (parts.train, parts.validation, parts.test):
        partition_labels = labels[positions]
        assert set(partition_labels) == {0, 1}
        assert abs(partition_labels.mean() - overall_fraction) <= (
            1 / len(positions)
        )


def test_same_seed_reproduces_partitions(classification_data):
    """Repeated calls must return identical row positions."""
    dataset, config = classification_data
    first = split_stratified_dataset(dataset, config)
    second = split_stratified_dataset(dataset, config)

    np.testing.assert_array_equal(first.train, second.train)
    np.testing.assert_array_equal(first.validation, second.validation)
    np.testing.assert_array_equal(first.test, second.test)


@pytest.mark.parametrize(
    "changes",
    [
        {"test_fraction": 0},
        {"validation_fraction": -0.1},
        {"test_fraction": 0.6, "validation_fraction": 0.5},
        {"test_fraction": np.nan},
        {"strategy": "random"},
    ],
)
def test_invalid_settings_are_rejected(classification_data, changes):
    """Reject unsuitable partition settings."""
    dataset, config = classification_data
    invalid = replace(config, split={**config.split, **changes})

    with pytest.raises(ValueError):
        split_stratified_dataset(dataset, invalid)


def test_missing_labels_are_rejected(classification_data):
    """Do not silently assign observations with missing targets."""
    dataset, config = classification_data
    frame = dataset.observations.copy()
    frame["is_malignant"] = frame["is_malignant"].astype(float)
    frame.loc[frame.index[0], "is_malignant"] = np.nan
    invalid = replace(dataset, observations=frame)

    with pytest.raises(ValueError, match="must not be missing"):
        split_stratified_dataset(invalid, config)


def test_single_class_is_rejected(classification_data):
    """Binary stratification requires both classes."""
    dataset, config = classification_data
    frame = dataset.observations.copy()
    frame["is_malignant"] = 0
    invalid = replace(dataset, observations=frame)

    with pytest.raises(ValueError, match="exactly two classes"):
        split_stratified_dataset(invalid, config)