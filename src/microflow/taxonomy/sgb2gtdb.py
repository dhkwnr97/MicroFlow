"""MetaPhlAn 4 SGB -> GTDB lineage, using the mapping tables shipped with MetaPhlAn.

MetaPhlAn ships ``mpa_<db>_SGB2GTDB_r<rel>.tsv`` (two columns: SGB id, GTDB
lineage).  SGB identifiers are stable across database versions, but the
``_group`` suffix is not (``SGB10115_group`` in vJun23 is ``SGB10115`` in
vJan26), so lookups try the id as given and with the suffix removed.

Resolution order (recorded per feature in ``method``):
  1. primary table (default: vJan26 -> GTDB r226, matching the reference tree)
  2. fallback tables (e.g. vJun23 -> GTDB r207); their names are then matched to
     the reference by rank, so renamed taxa fall back to the deepest shared rank.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_SGB_RE = re.compile(r"(SGB\d+)(_group)?")


def load_sgb_table(path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                out[parts[0]] = parts[1]
    return out


def find_tables(metaphlan_utils_dir: str | Path) -> dict[str, Path]:
    """Map 'vJan26_r226'-style keys to SGB2GTDB files found in a MetaPhlAn checkout."""
    d = Path(metaphlan_utils_dir)
    res = {}
    for p in sorted(d.glob("mpa_*_SGB2GTDB_r*.tsv")):
        m = re.match(r"mpa_(v\w+?)_CHOCOPhlAnSGB_(\d+)_SGB2GTDB_(r\d+)\.tsv", p.name)
        if m:
            res[f"{m.group(1)}_{m.group(2)}_{m.group(3)}"] = p
    return res


def sgb_lineages(
    sgb_ids: list[str],
    primary: dict[str, str],
    fallbacks: list[tuple[str, dict[str, str]]] = (),
    primary_name: str = "sgb2gtdb",
) -> pd.DataFrame:
    """Return feature_id, gtdb_lineage, method for each SGB id (``t__`` prefix optional)."""
    rows = []
    for fid in sgb_ids:
        raw = fid[3:] if fid.startswith("t__") else fid
        m = _SGB_RE.fullmatch(raw)
        keys = [raw] if not m else [raw, m.group(1), m.group(1) + "_group"]
        lin, meth = "", "unmapped"
        for k in keys:
            if k in primary:
                lin, meth = primary[k], primary_name
                break
        if not lin:
            for name, tab in fallbacks:
                for k in keys:
                    if k in tab:
                        lin, meth = tab[k], name
                        break
                if lin:
                    break
        rows.append((fid, lin, meth))
    return pd.DataFrame(rows, columns=["feature_id", "gtdb_lineage", "method"])
