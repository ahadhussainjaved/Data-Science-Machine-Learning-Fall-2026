"""Test concrete data loading without requiring the downloaded dataset."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.concrete_adapter import COLUMN_NAMES


@pytest.fixture
def concrete_input(tmp_path: Path, monkeypatch):
    """Provide constructed measurements and a temporary file boundary."""
    source = tmp_path / "concrete.xls"
    source.touch()

    config = load_config("configs/concrete.toml")
    config = replace(
        config,
        dataset={**config.dataset, "path": str(source)},
    )

    # Constructed records follow the original Excel column order.
    frame = pd.DataFrame(
        [
            [300, 0, 50, 180, 5, 1000, 800, 28, 35],
            [350, 20, 0, 170, 4, 950, 850, 56, 45],
        ],
        columns=list(COLUMN_NAMES),
    )

    # Keep tests independent of local data and Excel-reading dependencies.
    monkeypatch.setattr(
        pd,
        "read_excel",
        lambda *args, **kwargs: frame.copy(),
    )
    return config, frame


def test_concrete_loader_returns_expected_contract(concrete_input):
    """Check row identity, feature order, and target separation."""
    config, _ = concrete_input
    dataset = load_project_dataset(config)
    task = dataset.tasks["regression"]

    assert dataset.observations.shape == (2, 10)
    assert dataset.observations["observation_id"].tolist() == [1, 2]
    assert task.feature_columns == tuple(config.dataset["feature_columns"])
    assert task.target_column == "compressive_strength"
    assert task.target_column not in task.feature_columns
    assert dataset.observations["compressive_strength"].tolist() == [35, 45]


@pytest.mark.parametrize(
    ("column", "value"),
    [(0, -1), (7, 0), (8, np.nan)],
)
def test_concrete_loader_rejects_invalid_values(concrete_input, column, value):
    """Reject negative ingredients, zero age, and missing strength."""
    config, frame = concrete_input
    frame[frame.columns[column]] = frame.iloc[:, column].astype(float)
    frame.iloc[0, column] = value

    with pytest.raises(ValueError):
        load_project_dataset(config)


def test_concrete_loader_rejects_missing_columns(concrete_input):
    """Reject an incomplete source schema."""
    config, frame = concrete_input
    frame.drop(columns=frame.columns[0], inplace=True)

    with pytest.raises(ValueError, match="expected schema"):
        load_project_dataset(config)