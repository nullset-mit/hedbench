"""Fetch the MFHHD dataset and check it is the version HedBench was built on.

MFHHD (Shen et al., Findings of EMNLP 2024) is not redistributed here: its
authors publish it in a Google Drive folder, linked from the paper as
https://bit.ly/MFHHD-dataset. This script downloads that folder into
``data/mfhhd/`` with ``gdown`` and checks the files' SHA-256 sums.

    python data/download.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

DATA_URL = "https://drive.google.com/drive/folders/1u_7d6dh6FhVwqz5icgYvzp_ltXUM6SlI"
DEST = Path(__file__).with_name("mfhhd")
FILE_DIGESTS = {
    "all_train.json": "6bad7b6701c378a994a2cee011b7581da37ae7589cbaaedf8b54db5b01a935d1",
    "all_test.json": "49c5fe802f0787c34b1d232ebce8d45cfec4b24886e634180f549cd2027c2241",
}


def get_file_errors(dest: Path = DEST) -> list:
    """Problems with the files in ``dest``, or none."""
    problems = []
    for name, digest in FILE_DIGESTS.items():
        path = dest / name
        if not path.is_file():
            problems.append(f"missing {path}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{path} differs from the version HedBench used")
    return problems


def main() -> int:
    if get_file_errors():
        import gdown

        gdown.download_folder(DATA_URL, output=str(DEST), quiet=True)
    problems = get_file_errors()
    for problem in problems:
        print(problem)
    if not problems:
        print(f"MFHHD ok in {DEST}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
