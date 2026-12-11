"""Download Fashion-MNIST files and verify the published checksums."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

BASE_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/"
    "fashion-mnist/master/data/fashion/"
)

FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "local" / "fashion_mnist"


def verify_checksum(contents: bytes, expected: str) -> None:
    """Check file identity against the upstream published MD5 value."""
    actual = hashlib.md5(contents, usedforsecurity=False).hexdigest()
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch: expected {expected}, received {actual}"
        )


def download_file(filename: str, expected: str) -> None:
    """Download a verified file or verify an existing local copy."""
    destination = OUTPUT_DIRECTORY / filename

    if destination.is_file():
        verify_checksum(destination.read_bytes(), expected)
        print(f"Existing file verified: {filename}")
        return

    print(f"Downloading: {filename}", flush=True)
    with urlopen(BASE_URL + filename, timeout=60) as response:
        contents = response.read()

    # Verify before writing so incomplete downloads are not accepted.
    verify_checksum(contents, expected)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(contents)
    print(f"Downloaded and verified: {filename}")


def main() -> None:
    """Fetch training files; fetch official test files only on request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also download the reserved official test files.",
    )
    arguments = parser.parse_args()

    for filename, checksum in FILES.items():
        if filename.startswith("t10k") and not arguments.include_test:
            continue
        download_file(filename, checksum)

    print("Download checks completed. No model was fitted or evaluated.")


if __name__ == "__main__":
    main()