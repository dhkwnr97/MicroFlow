"""GTDB name vocabulary and lineage checks (``microflow names``).

Used to validate tables whose names were converted outside MicroFlow (for example by an LLM
following ``llm_kit/``): every name in a lineage must exist in the GTDB release MicroFlow uses,
otherwise the feature is placed at the deepest rank whose name exists, or not at all.
"""

from __future__ import annotations

import pandas as pd

from microflow.taxonomy.gtdb import RANK_NAMES, parse_lineage

RANK_PREFIX = dict(zip(RANK_NAMES, "dpcofgs", strict=True))


def gtdb_names(ref, rank: str = "genus") -> pd.DataFrame:
    """Every name of one rank in the reference, with its lineage down to that rank."""
    i = RANK_NAMES.index(rank)
    seen: dict[str, str] = {}
    for lin in ref.rep_lineage.values():
        nm = lin[i]
        if nm and nm not in seen:
            seen[nm] = ";".join(x for x in lin[: i + 1] if x)
    out = pd.DataFrame({"name": list(seen), "lineage": list(seen.values())})
    return out.sort_values("lineage", kind="stable").reset_index(drop=True)


def _exists(ref, name: str) -> bool:
    if name.startswith("s__"):
        return name in ref.species_rep
    return bool(ref.taxon_leaves(name).size)


def check_lineages(ref, labels) -> pd.DataFrame:
    """For each lineage string: deepest rank whose name exists in GTDB and the names that do not."""
    rows = []
    for lab in labels:
        lin = parse_lineage(str(lab))
        unknown = [x for x in lin if x and not _exists(ref, x)]
        deepest = next(
            (RANK_NAMES[r] for r in range(6, -1, -1) if lin[r] and _exists(ref, lin[r])), ""
        )
        hit = ref.node_for_lineage(lin)
        rows.append(
            {
                "label": str(lab),
                "placed_at": hit[1] if hit else "not placed",
                "deepest_valid_name": deepest or "none",
                "unknown_names": ", ".join(unknown),
                "ok": bool(hit) and not unknown,
            }
        )
    return pd.DataFrame(rows)
