"""Load Fashion-MNIST images without fitting preprocessing or a model."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


@dataclass(frozen=True)
class FashionMNISTData:
    """Images, integer category labels, and official partition identity."""

    images: NDArray[np.uint8]
    labels: NDArray[np.int64]
    partition: str
    class_names: tuple[str, ...] = CLASS_NAMES


def _read_images(path: Path) -> NDArray[np.uint8]:
    """Decode an IDX image file and reject malformed dimensions or length."""
    contents = gzip.decompress(path.read_bytes())
    if len(contents) < 16:
        raise ValueError("Image file header is incomplete")

    magic, count, rows, columns = struct.unpack(">IIII", contents[:16])
    if magic != 2051:
        raise ValueError("Image file has an invalid magic number")
    if count == 0 or (rows, columns) != (28, 28):
        raise ValueError("Images must be nonempty and have shape 28 by 28")
    if len(contents) != 16 + count * rows * columns:
        raise ValueError("Image file length does not match its header")

    return np.frombuffer(
        contents,
        dtype=np.uint8,
        offset=16,
    ).reshape(count, rows, columns)


def _read_labels(path: Path) -> NDArray[np.int64]:
    """Decode an IDX label file and validate category values."""
    contents = gzip.decompress(path.read_bytes())
    if len(contents) < 8:
        raise ValueError("Label file header is incomplete")

    magic, count = struct.unpack(">II", contents[:8])
    if magic != 2049:
        raise ValueError("Label file has an invalid magic number")
    if count == 0 or len(contents) != 8 + count:
        raise ValueError("Label file length does not match its header")

    labels = np.frombuffer(contents, dtype=np.uint8, offset=8)
    if not np.isin(labels, np.arange(len(CLASS_NAMES))).all():
        raise ValueError("Category labels must be between zero and nine")

    return labels.astype(np.int64)


def load_fashion_mnist(
    directory: str | Path,
    *,
    partition: str = "train",
) -> FashionMNISTData:
    """Load one official Fashion-MNIST partition.

    Parameters
    ----------
    directory
        Directory containing downloaded, checksum-verified gzip files.
    partition
        Either "train" or "test". Test loading requires an explicit choice.

    Returns
    -------
    FashionMNISTData
        Unscaled images of shape (n_samples, 28, 28), aligned labels,
        class names, and the selected partition.

    Raises
    ------
    FileNotFoundError
        If either required file is missing.
    ValueError
        If the partition, file structure, labels, or counts are invalid.

    Notes
    -----
    This loader does not download files, split observations, or fit
    preprocessing. Obtain verified files using the download script.
    """
    if partition not in {"train", "test"}:
        raise ValueError("partition must be train or test")

    directory = Path(directory)
    prefix = "train" if partition == "train" else "t10k"
    image_path = directory / f"{prefix}-images-idx3-ubyte.gz"
    label_path = directory / f"{prefix}-labels-idx1-ubyte.gz"

    for path in (image_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Fashion-MNIST file not found: {path}")

    images = _read_images(image_path)
    labels = _read_labels(label_path)
    if len(images) != len(labels):
        raise ValueError("Image and label counts must match")

    return FashionMNISTData(
        images=images,
        labels=labels,
        partition=partition,
    )


def flatten_and_scale(
    images: NDArray[np.uint8],
) -> NDArray[np.float32]:
    """Flatten raw images and apply fixed division by 255.

    Parameters
    ----------
    images
        Nonempty uint8 array of shape (n_samples, 28, 28).

    Returns
    -------
    ndarray of shape (n_samples, 784)
        Float32 pixel features between zero and one.

    Raises
    ------
    ValueError
        If shape or dtype differs from the raw image contract.

    Notes
    -----
    This transformation estimates no statistics from the data.
    """
    array = np.asarray(images)
    if array.ndim != 3 or array.shape[1:] != (28, 28) or len(array) == 0:
        raise ValueError("images must have nonempty shape (n_samples, 28, 28)")
    if array.dtype != np.uint8:
        raise ValueError("Raw images must have dtype uint8")

    return array.reshape(len(array), 784).astype(np.float32) / np.float32(255)