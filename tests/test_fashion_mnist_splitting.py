"""Verify Fashion-MNIST development splits using constructed images."""

from dataclasses import replace

import numpy as np
import pytest

from dsm_project.data.fashion_mnist import FashionMNISTData
from dsm_project.data.fashion_mnist_splitting import (
    split_fashion_mnist_training,
)


@pytest.fixture
def training_data():
    """Construct twenty observations for each of the ten categories."""
    labels = np.repeat(np.arange(10, dtype=np.int64), 20)
    images = np.zeros((len(labels), 28, 28), dtype=np.uint8)
    return FashionMNISTData(
        images=images,
        labels=labels,
        partition="train",
    )


def test_every_observation_is_assigned_once(training_data):
    """Verify complete coverage without overlapping assignments."""
    parts = split_fashion_mnist_training(training_data)
    assigned = np.concatenate([parts.train, parts.validation])

    np.testing.assert_array_equal(
        np.sort(assigned),
        np.arange(len(training_data.labels)),
    )
    assert len(parts.train) == 160
    assert len(parts.validation) == 40
    assert len(np.intersect1d(parts.train, parts.validation)) == 0


def test_class_balance_is_preserved(training_data):
    """Balanced constructed data should remain balanced in each partition."""
    parts = split_fashion_mnist_training(training_data)

    np.testing.assert_array_equal(
        np.bincount(training_data.labels[parts.train], minlength=10),
        np.full(10, 16),
    )
    np.testing.assert_array_equal(
        np.bincount(training_data.labels[parts.validation], minlength=10),
        np.full(10, 4),
    )


def test_same_seed_reproduces_partitions(training_data):
    """Repeated calls with the same seed must agree."""
    first = split_fashion_mnist_training(training_data, random_state=438)
    second = split_fashion_mnist_training(training_data, random_state=438)

    np.testing.assert_array_equal(first.train, second.train)
    np.testing.assert_array_equal(first.validation, second.validation)


def test_different_seed_changes_assignments(training_data):
    """Different seeds should change assignments on this constructed dataset."""
    first = split_fashion_mnist_training(training_data, random_state=438)
    second = split_fashion_mnist_training(training_data, random_state=439)

    assert set(first.validation) != set(second.validation)


def test_official_test_partition_is_rejected(training_data):
    """Prevent treating official test observations as development data."""
    reserved = replace(training_data, partition="test")

    with pytest.raises(ValueError, match="official training"):
        split_fashion_mnist_training(reserved)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, np.nan])
def test_invalid_validation_fraction_is_rejected(training_data, fraction):
    """Reject invalid development split fractions."""
    with pytest.raises(ValueError, match="validation_fraction"):
        split_fashion_mnist_training(
            training_data,
            validation_fraction=fraction,
        )


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True])
def test_invalid_seed_is_rejected(training_data, seed):
    """Require a supported integer random seed."""
    with pytest.raises(ValueError, match="random_state"):
        split_fashion_mnist_training(training_data, random_state=seed)


def test_missing_categories_are_rejected(training_data):
    """The Fashion-MNIST split requires all ten categories."""
    invalid = replace(
        training_data,
        labels=np.zeros(len(training_data.labels), dtype=np.int64),
    )

    with pytest.raises(ValueError, match="all ten"):
        split_fashion_mnist_training(invalid)


def test_noninteger_labels_are_rejected(training_data):
    """Reject floating-point category encodings."""
    invalid = replace(
        training_data,
        labels=training_data.labels.astype(float),
    )

    with pytest.raises(ValueError, match="integers"):
        split_fashion_mnist_training(invalid)


def test_image_label_misalignment_is_rejected(training_data):
    """Images and labels must describe the same observations."""
    invalid = replace(training_data, labels=training_data.labels[:-1])

    with pytest.raises(ValueError, match="align"):
        split_fashion_mnist_training(invalid)


def test_invalid_image_shape_is_rejected(training_data):
    """Require the original image dimensions."""
    invalid = replace(
        training_data,
        images=training_data.images.reshape(200, 784),
    )

    with pytest.raises(ValueError, match="shape"):
        split_fashion_mnist_training(invalid)


def test_insufficient_category_counts_are_rejected():
    """Each category needs enough observations for development separation."""
    data = FashionMNISTData(
        images=np.zeros((10, 28, 28), dtype=np.uint8),
        labels=np.arange(10, dtype=np.int64),
        partition="train",
    )

    with pytest.raises(ValueError, match="at least two"):
        split_fashion_mnist_training(data)