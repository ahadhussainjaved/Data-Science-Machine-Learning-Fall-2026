"""Verify classification evaluation and training-only preprocessing."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.breast_cancer import (
    evaluate_breast_cancer_development,
)


@pytest.fixture(scope="module")
def development():
    """Evaluate the packaged dataset using the declared development split."""
    config = load_config("configs/breast_cancer.toml")
    dataset = load_project_dataset(config)
    result = evaluate_breast_cancer_development(dataset, config)
    return dataset, config, result


def test_student_matches_reference_probabilities(development) -> None:
    """Compare probabilities directly rather than rounded metrics."""
    _, _, result = development
    student = result.probabilities["student:logistic_regression"]
    reference = result.probabilities["reference:logistic_regression"]
    optimizer = result.models["student:logistic_regression"].named_steps[
        "batchlogisticclassifier"
    ]

    assert optimizer.converged_
    assert student.shape == result.observed.shape
    assert np.isfinite(student).all()
    assert ((student >= 0) & (student <= 1)).all()

    np.testing.assert_allclose(
        student,
        reference,
        rtol=0,
        atol=1e-5,
    )


def test_error_counts_use_malignant_as_positive(development) -> None:
    """Ensure malignant false negatives have the intended meaning."""
    _, _, result = development
    name = "student:logistic_regression"
    predicted = result.predictions[name]
    observed = result.observed
    metrics = result.metrics.set_index("model").loc[name]

    malignant = observed == 1
    benign = observed == 0

    assert metrics["false_negatives"] == np.sum(malignant & (predicted == 0))
    assert metrics["true_positives"] == np.sum(malignant & (predicted == 1))
    assert metrics["false_positives"] == np.sum(benign & (predicted == 1))
    assert metrics["true_negatives"] == np.sum(benign & (predicted == 0))
    assert metrics["malignant_recall"] == pytest.approx(
        np.mean(predicted[malignant] == 1)
    )


def test_scaling_and_baseline_use_training_only(development) -> None:
    """Check fitted summaries against the actual training observations."""
    dataset, _, result = development
    training = dataset.observations.iloc[result.partitions.train]
    features = list(dataset.tasks["classification"].feature_columns)
    pipeline = result.models["student:logistic_regression"]
    scaler = pipeline.named_steps["standardscaler"]

    np.testing.assert_allclose(
        scaler.mean_,
        training[features].mean().to_numpy(),
    )
    assert scaler.n_samples_seen_ == len(training)

    baseline = result.probabilities["baseline:training_prior"]
    np.testing.assert_allclose(
        baseline,
        training["is_malignant"].mean(),
    )


def test_final_test_features_do_not_affect_development(development) -> None:
    """Changing reserved inputs must not change fitting or validation."""
    dataset, config, original = development
    frame = dataset.observations.copy()
    features = list(dataset.tasks["classification"].feature_columns)
    columns = frame.columns.get_indexer(features)
    positions = original.partitions.test

    frame.iloc[positions, columns] = (
        frame.iloc[positions, columns].to_numpy() * 1_000_000
    )
    changed_dataset = replace(dataset, observations=frame)
    changed = evaluate_breast_cancer_development(changed_dataset, config)

    pd.testing.assert_frame_equal(original.metrics, changed.metrics)
    for name in original.probabilities:
        np.testing.assert_array_equal(
            original.probabilities[name],
            changed.probabilities[name],
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"threshold": 0},
        {"threshold": 1},
        {"threshold": np.nan},
        {"l2_strength": -0.1},
        {"l2_strength": np.inf},
    ],
)
def test_invalid_evaluation_settings_are_rejected(
    development,
    settings,
) -> None:
    """Reject invalid thresholds and regularization strengths."""
    dataset, config, _ = development

    with pytest.raises(ValueError):
        evaluate_breast_cancer_development(dataset, config, **settings)