"""Download the public UCI concrete data and verify its identity."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE_URL = (
    "https://archive.ics.uci.edu/static/public/165/"
    "concrete%2Bcompressive%2Bstrength.zip"
)
EXPECTED_SHA256 = (
    "710076c66b9ca3f8050e7942f3dcbdb"
    "e04013534daeb0077ffd3079a52d8e0c4"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = PROJECT_ROOT / "data" / "local" / "Concrete_Data.xls"


def verify_checksum(contents: bytes) -> None:
    """Reject data that differ from the documented original file."""
    actual = hashlib.sha256(contents).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError(
            f"Concrete checksum mismatch: expected {EXPECTED_SHA256}, "
            f"received {actual}"
        )


def main() -> None:
    """Obtain the verified dataset without committing raw data."""
    if DESTINATION.is_file():
        verify_checksum(DESTINATION.read_bytes())
        print("Existing concrete dataset checksum verified.")
        return

    # Source: UCI dataset 165, contributed by I-Cheng Yeh.
    # Citation: https://doi.org/10.24432/C5PK67
    # License: CC BY 4.0.
    with urlopen(SOURCE_URL, timeout=60) as response:
        archive_contents = response.read()

    with ZipFile(BytesIO(archive_contents)) as archive:
        candidates = [
            name
            for name in archive.namelist()
            if Path(name).name.lower() == "concrete_data.xls"
        ]
        if len(candidates) != 1:
            raise ValueError("Archive must contain exactly one Concrete_Data.xls")
        contents = archive.read(candidates[0])

    # Verify before writing the downloaded file.
    verify_checksum(contents)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_bytes(contents)
    print("Concrete dataset downloaded and checksum verified.")


if __name__ == "__main__":
    main()