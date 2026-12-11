"""Download the public reference files MicroFlow needs (``microflow setup``).

Files (GTDB release 226 and MetaPhlAn's SGB -> GTDB tables) are written below
``<data root>/raw/`` in the layout the rest of the package expects::

    raw/gtdb/release226/bac120_r226.tree
    raw/gtdb/release226/ar53_r226.tree
    raw/gtdb/release226/sp_clusters_r226.tsv
    raw/gtdb/release226/bac120_metadata_r226.tsv.gz      (optional: NCBI-named inputs)
    raw/MetaPhlAn-master/metaphlan/utils/mpa_*_SGB2GTDB_*.tsv

Existing files are never overwritten (raw data are read-only provenance); a
SHA-256 manifest of what was downloaded is written next to them.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

GTDB_BASE = "https://data.gtdb.ecogenomic.org/releases/release226/226.0"
METAPHLAN_BASE = "https://raw.githubusercontent.com/biobakery/MetaPhlAn/master/metaphlan/utils"

# The reference atlas is published as a release asset (ODbL-1.0, derived from Metalog).
# 2.1: built from all eligible Metalog studies.  The discovery-half atlas of 2.0 (the record of the
# pre-specified analysis) is attached to the same release; select it with
# MICROFLOW_ATLAS_URL=.../releases/download/v2.1.0/microflow_atlas_discovery_v2.0.tar.gz,
# MICROFLOW_ATLAS_SHA256=15fc159252bf9813bd5aa71fa08e9ae748e5e584da847b76033ccf072240109a,
# MICROFLOW_ATLAS_NAME=atlas_discovery_v2.0.
ATLAS_NAME = "atlas_all_v2.1"
ATLAS_ASSET = "microflow_atlas_all_v2.1.tar.gz"
ATLAS_SHA256 = "dfabd3d9890e2cf18dec0f52f9c218fc3d5894cfa92bd174a6b9e2d8f41a8e59"
ATLAS_URL = f"https://github.com/dhkwnr97/MicroFlow/releases/download/v2.1.0/{ATLAS_ASSET}"


@dataclass(frozen=True)
class RemoteFile:
    url: str
    dest: str  # relative to <data root>/raw
    required: bool
    description: str


def reference_files(release: str = "226", *, ncbi: bool = False) -> list[RemoteFile]:
    g = f"gtdb/release{release}"
    files = [
        RemoteFile(
            f"{GTDB_BASE}/bac120_r{release}.tree",
            f"{g}/bac120_r{release}.tree",
            True,
            "GTDB bacterial reference tree",
        ),
        RemoteFile(
            f"{GTDB_BASE}/ar53_r{release}.tree",
            f"{g}/ar53_r{release}.tree",
            True,
            "GTDB archaeal reference tree",
        ),
        RemoteFile(
            f"{GTDB_BASE}/auxillary_files/sp_clusters_r{release}.tsv",
            f"{g}/sp_clusters_r{release}.tsv",
            True,
            "GTDB species clusters (species representatives and lineages)",
        ),
        RemoteFile(
            f"{METAPHLAN_BASE}/mpa_vJan26_CHOCOPhlAnSGB_202611_SGB2GTDB_r226.tsv",
            "MetaPhlAn-master/metaphlan/utils/mpa_vJan26_CHOCOPhlAnSGB_202611_SGB2GTDB_r226.tsv",
            True,
            "MetaPhlAn 4.3 SGB -> GTDB r226 table",
        ),
        RemoteFile(
            f"{METAPHLAN_BASE}/mpa_vJun23_CHOCOPhlAnSGB_202307_SGB2GTDB_r207.tsv",
            "MetaPhlAn-master/metaphlan/utils/mpa_vJun23_CHOCOPhlAnSGB_202307_SGB2GTDB_r207.tsv",
            False,
            "MetaPhlAn 4.0/4.1 SGB -> GTDB r207 table (for older profiles)",
        ),
    ]
    if ncbi:
        files.append(
            RemoteFile(
                f"{GTDB_BASE}/bac120_metadata_r{release}.tsv.gz",
                f"{g}/bac120_metadata_r{release}.tsv.gz",
                True,
                "GTDB genome metadata (NCBI -> GTDB crosswalk; about 240 MB)",
            )
        )
    return files


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(
    files: list[RemoteFile],
    data_root: Path,
    *,
    progress: Callable[[str], None] = print,
    opener: Callable[[str, Path], None] | None = None,
) -> dict:
    """Download missing files; returns {dest: {"status", "sha256"}}.  Failures of optional files are reported, not raised."""
    raw = Path(data_root) / "raw"
    opener = opener or _download
    out = {}
    for f in files:
        dest = raw / f.dest
        if dest.exists() or Path(str(dest) + ".gz").exists():
            out[f.dest] = {"status": "present"}
            progress(f"present   {f.dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            progress(f"download  {f.description}  <- {f.url}")
            opener(f.url, tmp)
            tmp.rename(dest)
            out[f.dest] = {"status": "downloaded", "sha256": _sha256(dest)}
        except Exception as exc:  # noqa: BLE001
            if tmp.exists():
                tmp.unlink()
            out[f.dest] = {"status": f"failed: {exc}"}
            if f.required:
                raise RuntimeError(
                    f"could not download {f.url}: {exc}. Download it manually to {dest}"
                ) from exc
            progress(f"skipped   {f.dest} ({exc})")
    (raw / "DOWNLOADS.json").write_text(
        json.dumps(
            {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": out}, indent=2
        )
    )
    return out


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "microflow-setup"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:  # noqa: S310 (fixed https URLs)
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)


def fetch_atlas(
    data_root: Path,
    *,
    url: str | None = None,
    sha256: str | None = None,
    progress: Callable[[str], None] = print,
    opener: Callable[[str, Path], None] | None = None,
) -> Path:
    """Download, verify (SHA-256) and unpack the reference atlas into ``<data root>/atlas/``.

    Returns the atlas folder. An existing atlas folder is kept. ``url``/``sha256`` default to the
    release asset; the environment variables ``MICROFLOW_ATLAS_URL`` and ``MICROFLOW_ATLAS_SHA256``
    override them (for mirrors).
    """
    import os
    import tarfile

    root = Path(data_root) / "atlas"
    name = os.environ.get("MICROFLOW_ATLAS_NAME") or ATLAS_NAME
    target = root / name
    if (target / "MANIFEST.json").exists():
        progress(f"present   {target}")
        return target
    url = url or os.environ.get("MICROFLOW_ATLAS_URL") or ATLAS_URL
    want = sha256 or os.environ.get("MICROFLOW_ATLAS_SHA256") or ATLAS_SHA256
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (ATLAS_ASSET + ".part")
    progress(f"download  reference atlas (ODbL-1.0)  <- {url}")
    (opener or _download)(url, tmp)
    got = _sha256(tmp)
    if got != want:
        tmp.unlink()
        raise RuntimeError(f"atlas checksum mismatch ({got} != {want}); the download was discarded")
    with tarfile.open(tmp, "r:gz") as tf:
        tf.extractall(root, filter="data")  # refuses absolute paths and links outside the folder
    tmp.unlink()
    if not (target / "MANIFEST.json").exists():
        raise RuntimeError(f"the atlas archive did not contain {name}/MANIFEST.json")
    progress(f"ready     {target}")
    return target
