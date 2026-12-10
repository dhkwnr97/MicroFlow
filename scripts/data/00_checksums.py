"""Record SHA-256 checksums of raw input files (PRD T0.4).  Read-only on raw/.

Usage: python scripts/data/00_checksums.py microflow_data/raw/metalog > CHECKSUMS.sha256
Writes to stdout so that nothing is created inside the read-only raw folder.
"""

import hashlib
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        print(f"{sha256(f)}  {f.relative_to(root).as_posix()}")
