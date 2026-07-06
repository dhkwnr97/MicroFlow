r"""``db_cmd_hmp`` MCP sub-server: HMP2 IBDMDB paired-omics (baseline visits).

Per v5_04 section 2.3 the "cMD" portion is dropped (rpy2 bridge fiddly) and
this server now exposes ONLY the HMP2 IBDMDB baseline-visit metagenomics
profile. The server name retains "cmd" for compatibility with FINAL_02's
seven-server taxonomy.

Tools:
    list_hmp2_participants - per-Participant disease + baseline visit info.
    fetch_hmp2_genus       - genus-level OTUTable for given External IDs.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from microflow.concepts.tables import OTUTable

__all__ = ["register"]


_DEFAULT_RAW_ROOT = Path("data/raw/hmp2_ibdmdb")
_VALID_DIAGNOSIS = frozenset({"CD", "UC", "nonIBD"})
_METAPHLAN_RE = re.compile(r"(?P<rank>[kpcofgst])__(?P<name>[^|]+)")


class ListParticipantsInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    raw_root: str = Field(default=str(_DEFAULT_RAW_ROOT))


class HMP2ParticipantRow(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    participant_id: str
    diagnosis: str  # CD / UC / nonIBD
    baseline_sample_id: str  # External ID of the baseline metagenomics sample
    site_name: str | None


class ListParticipantsOutput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    participants: tuple[HMP2ParticipantRow, ...]


class FetchHMP2GenusInput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    raw_root: str = Field(default=str(_DEFAULT_RAW_ROOT))
    sample_ids: tuple[str, ...] = Field(..., min_length=1)
    pseudocount_scale: int = Field(default=1_000, gt=0, description="MetaPhlAn percent->int scale.")


class FetchHMP2GenusOutput(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )
    otu_table: OTUTable
    n_samples: int = Field(..., ge=0)
    n_genera: int = Field(..., ge=0)


def _load_baseline_metadata(raw_root: Path) -> pd.DataFrame:
    md_path = raw_root / "metadata" / "hmp2_metadata_2018-08-20.csv"
    if not md_path.exists():
        raise FileNotFoundError(f"HMP2 metadata not found: {md_path}")
    md = pd.read_csv(md_path, low_memory=False)
    mgx = md[md["data_type"] == "metagenomics"].copy()
    diag_clean = mgx["diagnosis"].where(mgx["diagnosis"].isin(_VALID_DIAGNOSIS))
    per_subj = (
        pd.DataFrame({"Participant_ID": mgx["Participant ID"], "diag": diag_clean})
        .dropna()
        .drop_duplicates()
        .groupby("Participant_ID")["diag"]
        .agg(lambda s: s.mode().iat[0] if len(s.mode()) else None)
    )
    mgx["Diagnosis"] = mgx["Participant ID"].map(per_subj)
    mgx = mgx[mgx["Diagnosis"].notna()].copy()
    mgx["week_num_f"] = pd.to_numeric(mgx["week_num"], errors="coerce")
    mgx["visit_num_f"] = pd.to_numeric(mgx["visit_num"], errors="coerce")
    mgx_sorted = mgx.sort_values(
        ["Participant ID", "week_num_f", "visit_num_f"], na_position="last"
    )
    return mgx_sorted.groupby("Participant ID", as_index=False).head(1)


def register(app: Any) -> None:
    r"""Register ``db_cmd_hmp`` tools onto a FastMCP app."""

    @app.tool(
        name="list_hmp2_participants",
        description=(
            "List HMP2 IBDMDB participants with resolved diagnosis (CD/UC/nonIBD) "
            "and the External ID of their baseline metagenomics sample."
        ),
    )
    def _list_participants(input: ListParticipantsInput) -> ListParticipantsOutput:
        baseline = _load_baseline_metadata(Path(input.raw_root))
        rows = tuple(
            HMP2ParticipantRow(
                participant_id=str(r["Participant ID"]),
                diagnosis=str(r["Diagnosis"]),
                baseline_sample_id=str(r["External ID"]),
                site_name=(str(r["site_name"]) if pd.notna(r.get("site_name")) else None),
            )
            for _, r in baseline.iterrows()
        )
        return ListParticipantsOutput(participants=rows)

    @app.tool(
        name="fetch_hmp2_genus",
        description=(
            "Fetch HMP2 IBDMDB MetaPhlAn genus-level profile for the given "
            "External IDs as a long-format OTUTable."
        ),
    )
    def _fetch_hmp2_genus(input: FetchHMP2GenusInput) -> FetchHMP2GenusOutput:
        raw_root = Path(input.raw_root)
        path = raw_root / "mgx" / "merged_taxonomy" / "taxonomic_profiles.tsv.gz"
        if not path.exists():
            raise FileNotFoundError(f"HMP2 MetaPhlAn profile not found: {path}.")

        with gzip.open(path, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(fh, sep="\t")
        df = df.rename(columns={df.columns[0]: "lineage"})
        keep_cols = ["lineage"] + [c for c in df.columns if c in set(input.sample_ids)]
        if len(keep_cols) == 1:
            raise ValueError("None of the requested sample_ids matched MetaPhlAn columns.")
        df = df[keep_cols]

        # Keep only rows whose deepest rank is 'g'.
        def _deepest(lineage: str) -> str | None:
            last = None
            for m in _METAPHLAN_RE.finditer(lineage):
                last = m.group("rank")
            return last

        deepest = df["lineage"].map(_deepest)
        df_g = df[deepest == "g"].copy()
        df_g["feature_id"] = df_g["lineage"].str.extract(r"g__([^|]+)")[0]
        sample_cols = [c for c in df_g.columns if c not in ("lineage", "feature_id")]
        long = df_g.melt(
            id_vars=["feature_id"],
            value_vars=sample_cols,
            var_name="sample_id",
            value_name="rel_pct",
        )
        long = long[long["rel_pct"].fillna(0.0) > 0.0].copy()
        long["count"] = (long["rel_pct"] * input.pseudocount_scale).round().astype("int64")
        long = (
            long[long["count"] > 0]
            .groupby(["sample_id", "feature_id"], as_index=False)["count"]
            .sum()
        )
        return FetchHMP2GenusOutput(
            otu_table=OTUTable(counts=long),
            n_samples=int(long["sample_id"].nunique()),
            n_genera=int(long["feature_id"].nunique()),
        )
