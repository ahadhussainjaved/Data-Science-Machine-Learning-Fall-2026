"""Create stratified development partitions from Fashion-MNIST training data."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from dsm_project.data.fashion_mnist import CLASS_NAMES, FashionMNISTData


@dataclass(frozen=True)
class FashionMNISTPartitions:
    """Image positions for separate training and validation sets."""

    train: NDArray[np.int64]
    validation: NDArray[np.int64]


def split_fashion_mnist_training(
    data: FashionMNISTData,
    *,
    validation_fraction: float = 0.20,
    random_state: int = 438,
) -> FashionMNISTPartitions:
    """Split official training observations while preserving class balance.

    Parameters
    ----------
    data
        Loaded official training images and labels.
    validation_fraction
        Fraction of the official training observations reserved for validation.
    random_state
        Integer seed for reproducible partitioning.

    Returns
    -------
    FashionMNISTPartitions
        Integer positions for indexing the original images and labels.

    Raises
    ------
    ValueError
        If the partition, shapes, labels, or split settings are invalid.

    Notes
    -----
    Official test observations must not be passed to this function.
    No preprocessing or model is fitted. Stratification uses category labels
    only to preserve approximate class proportions.
    """
    if data.partition != "train":
        raise ValueError("Only the official training partition may be split")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must lie between zero and one")

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or not 0 <= random_state < 2**32
    ):
        raise ValueError("random_state must be an integer from 0 to 2**32 - 1")

    images = np.asarray(data.images)
    labels = np.asarray(data.labels)

    if (
        images.ndim != 3
        or images.shape[1:] != (28, 28)
        or len(images) == 0
    ):
        raise ValueError("Images must have nonempty shape (n_samples, 28, 28)")

    if labels.shape != (len(images),):
        raise ValueError("Labels must align with the image observations")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Category labels must be integers")

    classes, counts = np.unique(labels, return_counts=True)
    expected_classes = np.arange(len(CLASS_NAMES))
    if not np.array_equal(classes, expected_classes):
        raise ValueError("Training data must contain all ten category labels")
    if counts.min() < 2:
        raise ValueError("Each category requires at least two observations")

    positions = np.arange(len(labels), dtype=np.int64)
    train, validation = train_test_split(
        positions,
        test_size=validation_fraction,
        random_state=int(random_state),
        stratify=labels,
    )

    for selected in (train, validation):
        if not np.array_equal(np.unique(labels[selected]), expected_classes):
            raise ValueError("Both partitions must contain all ten categories")

    return FashionMNISTPartitions(
        train=np.asarray(train, dtype=np.int64),
        validation=np.asarray(validation, dtype=np.int64),
    )