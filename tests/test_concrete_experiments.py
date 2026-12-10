"""Check development evaluation using constructed concrete measurements."""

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
from dsm_project.experiments.concrete import evaluate_concrete_development


@pytest.fixture
def development_data():
    """Construct thirty mixtures, each measured at two ages."""
    config = load_config("configs/concrete.toml")
    rng = np.random.default_rng(438)
    ingredients = rng.uniform(1, 10, size=(30, 7))

    frame = pd.DataFrame(
        np.repeat(ingredients, 2, axis=0),
        columns=config.split["group_columns"],
    )
    frame["age"] = np.tile([7, 28], 30)
    frame["compressive_strength"] = (
        10 + 2 * frame["cement"] + 0.3 * frame["age"]
    )
    frame.insert(0, "observation_id", np.arange(1, len(frame) + 1))

    dataset = ProjectDataset(
        observations=frame,
        identifier="observation_id",
        tasks={
            "regression": TaskDefinition(
                name="constructed strength prediction",
                kind=TaskKind.REGRESSION,
                feature_columns=tuple(config.dataset["feature_columns"]),
                target_column="compressive_strength",
                metric="root_mean_squared_error",
            )
        },
        provenance=DatasetProvenance(
            name="Constructed measurements",
            source="Generated in the test fixture",
            license="Project test fixture",
            observation_unit="one measurement at a specified age",
        ),
    )
    return dataset, config


def test_student_matches_reference_on_validation(development_data):
    """Compare predictions and verify validation output contracts."""
    dataset, config = development_data
    result = evaluate_concrete_development(dataset, config)

    student = result.predictions["student:concrete_linear_regression"]
    reference = result.predictions["reference:linear_regression"]

    assert student.shape == result.observed.shape
    assert len(student) == len(result.partitions.validation)
    np.testing.assert_allclose(student, reference, atol=1e-5)
    assert np.isfinite(result.metrics["validation_rmse_mpa"]).all()


def test_preprocessing_and_baseline_use_training_only(development_data):
    """Check fitted summaries against training rows directly."""
    dataset, config = development_data
    result = evaluate_concrete_development(dataset, config)
    training = dataset.observations.iloc[result.partitions.train]
    features = list(dataset.tasks["regression"].feature_columns)

    pipeline = result.models["student:concrete_linear_regression"]
    scaler = pipeline.named_steps["standardscaler"]
    np.testing.assert_allclose(
        scaler.mean_,
        training[features].mean().to_numpy(),
    )
    assert scaler.n_samples_seen_ == len(training)

    baseline = result.predictions["baseline:training_mean"]
    np.testing.assert_allclose(
        baseline,
        training["compressive_strength"].mean(),
    )


def test_final_test_targets_do_not_affect_development(development_data):
    """Changing reserved targets must not change development evidence."""
    dataset, config = development_data
    original = evaluate_concrete_development(dataset, config)

    changed_frame = dataset.observations.copy()
    target_position = changed_frame.columns.get_loc("compressive_strength")
    changed_frame.iloc[original.partitions.test, target_position] = 1_000_000
    changed_dataset = replace(dataset, observations=changed_frame)

    changed = evaluate_concrete_development(changed_dataset, config)

    pd.testing.assert_frame_equal(original.metrics, changed.metrics)
    for name in original.predictions:
        np.testing.assert_array_equal(
            original.predictions[name],
            changed.predictions[name],
        )