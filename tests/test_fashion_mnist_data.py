"""Verify Fashion-MNIST decoding using constructed gzip files."""

import gzip
import struct

import numpy as np
import pytest

from dsm_project.data.fashion_mnist import (
    flatten_and_scale,
    load_fashion_mnist,
)


@pytest.fixture
def image_files(tmp_path):
    """Create three synthetic images and aligned labels."""
    images = np.zeros((3, 28, 28), dtype=np.uint8)
    images[0, 0, 0] = 255
    images[1, 10, 5] = 128
    images[2] = 255
    labels = np.array([0, 4, 9], dtype=np.uint8)

    image_contents = struct.pack(">IIII", 2051, 3, 28, 28)
    image_contents += images.tobytes()
    label_contents = struct.pack(">II", 2049, 3) + labels.tobytes()

    (tmp_path / "train-images-idx3-ubyte.gz").write_bytes(
        gzip.compress(image_contents)
    )
    (tmp_path / "train-labels-idx1-ubyte.gz").write_bytes(
        gzip.compress(label_contents)
    )
    return tmp_path, images, labels


def test_default_load_preserves_images_and_labels(image_files):
    """Default loading must use training files and preserve alignment."""
    directory, images, labels = image_files
    data = load_fashion_mnist(directory)

    assert data.partition == "train"
    assert data.images.dtype == np.uint8
    assert data.labels.dtype == np.int64
    np.testing.assert_array_equal(data.images, images)
    np.testing.assert_array_equal(data.labels, labels)
    assert data.class_names[9] == "Ankle boot"


def test_flattening_preserves_pixel_order_and_scale(image_files):
    """Check feature order, output dtype, and known pixel values."""
    _, images, _ = image_files
    features = flatten_and_scale(images)

    assert features.shape == (3, 784)
    assert features.dtype == np.float32
    assert features[0, 0] == 1
    assert features[0, 1] == 0
    assert features[1, 10 * 28 + 5] == pytest.approx(128 / 255)
    np.testing.assert_array_equal(features[2], np.ones(784))
    assert ((features >= 0) & (features <= 1)).all()


@pytest.mark.parametrize("partition", ["validation", "training", ""])
def test_invalid_partition_is_rejected(image_files, partition):
    """Reject ambiguous or unsupported partition names."""
    directory, _, _ = image_files

    with pytest.raises(ValueError, match="partition"):
        load_fashion_mnist(directory, partition=partition)


@pytest.mark.parametrize(
    "filename",
    ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"],
)
def test_missing_file_is_rejected(image_files, filename):
    """Both matching files must exist."""
    directory, _, _ = image_files
    (directory / filename).unlink()

    with pytest.raises(FileNotFoundError):
        load_fashion_mnist(directory)


@pytest.mark.parametrize(
    "contents",
    [
        b"short",
        struct.pack(">IIII", 0, 1, 28, 28) + bytes(784),
        struct.pack(">IIII", 2051, 1, 14, 28) + bytes(392),
        struct.pack(">IIII", 2051, 1, 28, 28) + bytes(783),
    ],
)
def test_malformed_images_are_rejected(image_files, contents):
    """Reject incomplete headers, invalid magic, dimensions, and length."""
    directory, _, _ = image_files
    (directory / "train-images-idx3-ubyte.gz").write_bytes(
        gzip.compress(contents)
    )

    with pytest.raises(ValueError):
        load_fashion_mnist(directory)


@pytest.mark.parametrize(
    "contents",
    [
        b"short",
        struct.pack(">II", 0, 3) + bytes([0, 4, 9]),
        struct.pack(">II", 2049, 3) + bytes([0, 4]),
        struct.pack(">II", 2049, 3) + bytes([0, 4, 10]),
    ],
)
def test_malformed_labels_are_rejected(image_files, contents):
    """Reject invalid label headers, lengths, and category values."""
    directory, _, _ = image_files
    (directory / "train-labels-idx1-ubyte.gz").write_bytes(
        gzip.compress(contents)
    )

    with pytest.raises(ValueError):
        load_fashion_mnist(directory)


def test_image_label_count_mismatch_is_rejected(image_files):
    """Individually valid files must still have matching counts."""
    directory, _, _ = image_files
    contents = struct.pack(">II", 2049, 2) + bytes([0, 4])
    (directory / "train-labels-idx1-ubyte.gz").write_bytes(
        gzip.compress(contents)
    )

    with pytest.raises(ValueError, match="counts must match"):
        load_fashion_mnist(directory)


@pytest.mark.parametrize(
    "images",
    [
        np.zeros((2, 784), dtype=np.uint8),
        np.zeros((0, 28, 28), dtype=np.uint8),
        np.zeros((2, 28, 27), dtype=np.uint8),
        np.zeros((2, 28, 28), dtype=float),
    ],
)
def test_invalid_scaling_inputs_are_rejected(images):
    """Require nonempty raw images with the expected shape and dtype."""
    with pytest.raises(ValueError):
        flatten_and_scale(images)


def test_explicit_test_partition_uses_matching_filenames(image_files):
    """Check test-file selection using synthetic records only."""
    directory, images, labels = image_files

    for suffix in ("images-idx3-ubyte.gz", "labels-idx1-ubyte.gz"):
        contents = (directory / f"train-{suffix}").read_bytes()
        (directory / f"t10k-{suffix}").write_bytes(contents)

    data = load_fashion_mnist(directory, partition="test")

    assert data.partition == "test"
    np.testing.assert_array_equal(data.images, images)
    np.testing.assert_array_equal(data.labels, labels)