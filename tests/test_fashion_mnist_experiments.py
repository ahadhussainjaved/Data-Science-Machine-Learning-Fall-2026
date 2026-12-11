"""Verify Fashion-MNIST evaluation using constructed images."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dsm_project.data.fashion_mnist import FashionMNISTData
from dsm_project.experiments.fashion_mnist import (
    evaluate_fashion_mnist_development,
)


@pytest.fixture(scope="module")
def development():
    """Create a small, reproducible experiment without downloaded files."""
    rng = np.random.default_rng(438)
    data = FashionMNISTData(
        images=rng.integers(
            0, 256, size=(200, 28, 28), dtype=np.uint8
        ),
        labels=np.repeat(np.arange(10, dtype=np.int64), 20),
        partition="train",
    )
    settings = {
        "training_limit": 100,
        "validation_limit": 20,
        "hidden_layer_sizes": (8,),
        "max_epochs": 2,
        "batch_size": 25,
        "random_state": 438,
    }
    result = evaluate_fashion_mnist_development(data, **settings)
    return data, settings, result


def test_subsets_stay_inside_their_original_partitions(development):
    """Subsampling must never cross the train-validation boundary."""
    data, _, result = development
    selected = result.selected_partitions

    assert len(selected.train) == 100
    assert len(selected.validation) == 20
    assert set(selected.train).issubset(set(result.full_partitions.train))
    assert set(selected.validation).issubset(
        set(result.full_partitions.validation)
    )
    assert set(selected.train).isdisjoint(selected.validation)

    np.testing.assert_array_equal(
        np.bincount(data.labels[selected.train], minlength=10),
        np.full(10, 10),
    )
    np.testing.assert_array_equal(
        np.bincount(data.labels[selected.validation], minlength=10),
        np.full(10, 2),
    )
    np.testing.assert_array_equal(
        result.observed,
        data.labels[selected.validation],
    )


def test_probability_and_metric_contracts(development):
    """Check output alignment, normalization, and finite metrics."""
    _, _, result = development

    for name, probability in result.probabilities.items():
        assert probability.shape == (20, 10)
        assert result.predictions[name].shape == (20,)
        assert np.isfinite(probability).all()
        assert ((probability >= 0) & (probability <= 1)).all()
        np.testing.assert_allclose(probability.sum(axis=1), 1)

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "log_loss",
    ]
    assert np.isfinite(result.metrics[metric_columns].to_numpy()).all()
    assert (result.metrics["fit_seconds"] >= 0).all()
    assert (result.metrics["prediction_seconds"] >= 0).all()


def test_baseline_uses_training_class_proportions(development):
    """Balanced training labels should produce a uniform prior baseline."""
    _, _, result = development
    baseline = result.probabilities["baseline:training_prior"]
    metrics = result.metrics.set_index("model").loc[
        "baseline:training_prior"
    ]

    np.testing.assert_allclose(baseline, 0.1)
    assert metrics["accuracy"] == pytest.approx(0.1)
    assert metrics["log_loss"] == pytest.approx(np.log(10))


def test_experiment_is_reproducible_except_timing(development):
    """Repeated settings must reproduce selections and predictions."""
    data, settings, original = development
    repeated = evaluate_fashion_mnist_development(data, **settings)
    timing = ["fit_seconds", "prediction_seconds"]

    pd.testing.assert_frame_equal(
        original.metrics.drop(columns=timing),
        repeated.metrics.drop(columns=timing),
    )
    np.testing.assert_array_equal(
        original.selected_partitions.train,
        repeated.selected_partitions.train,
    )
    np.testing.assert_array_equal(
        original.selected_partitions.validation,
        repeated.selected_partitions.validation,
    )

    for name in original.probabilities:
        np.testing.assert_array_equal(
            original.probabilities[name],
            repeated.probabilities[name],
        )


def test_validation_images_do_not_change_fitted_weights(development):
    """Validation images must not participate in model fitting."""
    data, settings, original = development
    images = data.images.copy()
    positions = original.selected_partitions.validation
    images[positions] = 255 - images[positions]

    changed = evaluate_fashion_mnist_development(
        replace(data, images=images),
        **settings,
    )

    for name in ("student:neural_network", "reference:neural_network"):
        original_model = original.models[name]
        changed_model = changed.models[name]

        for left, right in zip(
            original_model.coefs_, changed_model.coefs_, strict=True
        ):
            np.testing.assert_array_equal(left, right)

        for left, right in zip(
            original_model.intercepts_,
            changed_model.intercepts_,
            strict=True,
        ):
            np.testing.assert_array_equal(left, right)


def test_unselected_images_do_not_change_results(development):
    """Observations outside both selected subsets must not affect scoring."""
    data, settings, original = development
    selected = np.concatenate(
        [
            original.selected_partitions.train,
            original.selected_partitions.validation,
        ]
    )
    unused = np.setdiff1d(np.arange(len(data.labels)), selected)
    images = data.images.copy()
    images[unused] = 0

    changed = evaluate_fashion_mnist_development(
        replace(data, images=images),
        **settings,
    )

    for name in original.probabilities:
        np.testing.assert_array_equal(
            original.probabilities[name],
            changed.probabilities[name],
        )


def test_full_partition_mode_is_available(development):
    """None limits must use complete development partitions."""
    data, settings, _ = development
    full_settings = {
        **settings,
        "training_limit": None,
        "validation_limit": None,
    }
    result = evaluate_fashion_mnist_development(data, **full_settings)

    assert len(result.selected_partitions.train) == 160
    assert len(result.selected_partitions.validation) == 40


def test_official_test_data_are_rejected(development):
    """Prevent evaluation from repurposing the reserved official partition."""
    data, settings, _ = development

    with pytest.raises(ValueError, match="official training"):
        evaluate_fashion_mnist_development(
            replace(data, partition="test"),
            **settings,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"training_limit": 0},
        {"training_limit": 161},
        {"training_limit": True},
        {"training_limit": 5},
        {"validation_limit": 0},
        {"validation_limit": 41},
    ],
)
def test_invalid_subset_limits_are_rejected(development, changes):
    """Reject invalid sizes instead of silently changing the experiment."""
    data, settings, _ = development

    with pytest.raises(ValueError):
        evaluate_fashion_mnist_development(
            data,
            **{**settings, **changes},
        )