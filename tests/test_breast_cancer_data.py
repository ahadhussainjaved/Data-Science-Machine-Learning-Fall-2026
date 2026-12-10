"""Verify breast cancer data contracts and target-label conversion."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset


def test_dataset_shape_and_feature_boundary() -> None:
    """Keep identifiers and both target representations out of inputs."""
    config = load_config("configs/breast_cancer.toml")
    dataset = load_project_dataset(config)
    task = dataset.tasks["classification"]

    assert len(dataset.observations) == 569
    assert len(task.feature_columns) == 30
    assert task.target_column == "is_malignant"
    assert dataset.observations[dataset.identifier].is_unique

    excluded = {
        dataset.identifier,
        "source_target",
        "is_malignant",
    }
    assert excluded.isdisjoint(task.feature_columns)


def test_malignant_is_positive_for_every_observation() -> None:
    """Check the conversion against original labels row by row."""
    config = load_config("configs/breast_cancer.toml")
    dataset = load_project_dataset(config)
    original = load_breast_cancer()

    expected = (original.target == 0).astype(np.int64)
    actual = dataset.observations["is_malignant"].to_numpy()

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        dataset.observations["source_target"].to_numpy(),
        original.target,
    )
    assert int((actual == 1).sum()) == 212
    assert int((actual == 0).sum()) == 357


def test_adapter_preserves_unscaled_measurements() -> None:
    """Loading must not standardize or otherwise alter source features."""
    config = load_config("configs/breast_cancer.toml")
    dataset = load_project_dataset(config)
    original = load_breast_cancer(as_frame=True)
    features = list(dataset.tasks["classification"].feature_columns)

    np.testing.assert_array_equal(
        dataset.observations[features].to_numpy(),
        original.data[features].to_numpy(),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"target": "incorrect_target"},
        {"positive_event": "benign"},
    ],
)
def test_invalid_target_configuration_is_rejected(changes) -> None:
    """Prevent silently changing the meaning of the positive event."""
    config = load_config("configs/breast_cancer.toml")
    config = replace(
        config,
        tasks={
            "classification": {
                **config.tasks["classification"],
                **changes,
            }
        },
    )

    with pytest.raises(ValueError):
        load_project_dataset(config)


@pytest.mark.parametrize(
    "features",
    [
        [],
        ["mean radius", "mean radius"],
        ["nonexistent feature"],
        ["source_target"],
        ["is_malignant"],
    ],
)
def test_invalid_features_are_rejected(features) -> None:
    """Reject empty, duplicate, missing, and target-derived inputs."""
    config = load_config("configs/breast_cancer.toml")
    config = replace(
        config,
        dataset={**config.dataset, "feature_columns": features},
    )

    with pytest.raises(ValueError):
        load_project_dataset(config)