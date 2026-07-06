"""Tests for ``microflow.concepts.tables`` (v5-aligned).

Pin behavior for abundance tables and the feature-entity concept:
    * ``OTUTable`` and ``ASVTable`` are long-format count tables with composite
      primary key ``(sample_id, feature_id)``. The Pandera schema is the only
      gate against three classes of silent bug:
        - negative counts (sequencing pipeline glitch),
        - float-where-int-expected (CSV parser inferred wrong dtype),
        - duplicate (sample_id, feature_id) rows (merge gone wrong).
    * ``Genus`` is the single feature-entity concept retained in v5. MAG/BGC/ARG
      tests were removed when the long-read modality was dropped per v5 critic-2.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from microflow.concepts.tables import (
    ASVTable,
    Genus,
    OTUTable,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _valid_counts_df() -> pd.DataFrame:
    """Return a minimal valid long-format counts DataFrame."""
    return pd.DataFrame(
        {
            "sample_id": ["S1", "S1", "S2", "S2"],
            "feature_id": ["F1", "F2", "F1", "F2"],
            "count": [10, 20, 5, 0],
        }
    )


# ---------------------------------------------------------------------------
# OTUTable / ASVTable - long-format count tables
# ---------------------------------------------------------------------------


class TestOTUTable:
    def test_accepts_valid_long_counts(self) -> None:
        tbl = OTUTable(counts=_valid_counts_df())
        assert tbl.feature_kind == "OTU"
        assert len(tbl.counts) == 4

    def test_feature_kind_locked(self) -> None:
        """``feature_kind`` must be the literal 'OTU' - cannot be overridden."""
        with pytest.raises(ValidationError):
            OTUTable(counts=_valid_counts_df(), feature_kind="ASV")  # type: ignore[arg-type]

    def test_rejects_missing_column(self) -> None:
        df = _valid_counts_df().drop(columns=["count"])
        with pytest.raises(ValidationError, match=r"count|column"):
            OTUTable(counts=df)

    def test_rejects_negative_count(self) -> None:
        # Construct directly with negative count to avoid any pandas-induced
        # dtype promotion that could arise from .loc assignment.
        df = pd.DataFrame(
            {
                "sample_id": ["S1", "S2"],
                "feature_id": ["F1", "F2"],
                "count": [10, -1],
            }
        )
        with pytest.raises(ValidationError, match=r"count|negative|ge"):
            OTUTable(counts=df)

    def test_rejects_float_count(self) -> None:
        df = _valid_counts_df()
        df["count"] = df["count"].astype(float)
        with pytest.raises(ValidationError, match=r"count|int"):
            OTUTable(counts=df)

    def test_rejects_duplicate_primary_key(self) -> None:
        """A duplicate (sample_id, feature_id) row indicates a merge bug."""
        df = pd.DataFrame(
            {
                "sample_id": ["S1", "S1"],
                "feature_id": ["F1", "F1"],
                "count": [10, 20],
            }
        )
        with pytest.raises(ValidationError, match=r"duplicat|unique"):
            OTUTable(counts=df)

    def test_rejects_extra_columns(self) -> None:
        df = _valid_counts_df()
        df["unexpected_column"] = "x"
        with pytest.raises(ValidationError, match=r"unexpected|column"):
            OTUTable(counts=df)

    def test_rejects_null_sample_id(self) -> None:
        df = _valid_counts_df()
        df.loc[0, "sample_id"] = None
        with pytest.raises(ValidationError):
            OTUTable(counts=df)

    def test_is_frozen(self) -> None:
        tbl = OTUTable(counts=_valid_counts_df())
        with pytest.raises(ValidationError):
            tbl.feature_kind = "ASV"  # type: ignore[misc]

    def test_to_wide_returns_sample_by_feature_matrix(self) -> None:
        tbl = OTUTable(counts=_valid_counts_df())
        wide = tbl.to_wide()
        assert wide.shape == (2, 2)  # 2 samples x 2 features
        assert list(wide.index) == ["S1", "S2"]
        assert set(wide.columns) == {"F1", "F2"}
        assert wide.loc["S2", "F2"] == 0

    def test_to_wide_fills_missing_with_zero(self) -> None:
        """Features absent for a sample fill in as zero in the wide form."""
        df = pd.DataFrame(
            {
                "sample_id": ["S1", "S2"],
                "feature_id": ["F1", "F2"],
                "count": [10, 20],
            }
        )
        tbl = OTUTable(counts=df)
        wide = tbl.to_wide()
        # S1 has only F1; F2 should be 0.
        assert wide.loc["S1", "F2"] == 0
        assert wide.loc["S2", "F1"] == 0

    def test_sample_ids_returns_sorted_unique(self) -> None:
        tbl = OTUTable(counts=_valid_counts_df())
        assert tbl.sample_ids == ("S1", "S2")

    def test_feature_ids_returns_sorted_unique(self) -> None:
        tbl = OTUTable(counts=_valid_counts_df())
        assert tbl.feature_ids == ("F1", "F2")

    def test_n_samples_and_n_features(self) -> None:
        tbl = OTUTable(counts=_valid_counts_df())
        assert tbl.n_samples == 2
        assert tbl.n_features == 2


class TestASVTable:
    def test_accepts_valid_long_counts(self) -> None:
        tbl = ASVTable(counts=_valid_counts_df())
        assert tbl.feature_kind == "ASV"

    def test_feature_kind_locked(self) -> None:
        with pytest.raises(ValidationError):
            ASVTable(counts=_valid_counts_df(), feature_kind="OTU")  # type: ignore[arg-type]

    def test_otu_and_asv_are_distinct_types(self) -> None:
        """Type system must distinguish OTUTable from ASVTable.

        A function annotated ``def f(t: OTUTable) -> ...`` must reject an
        ``ASVTable`` argument. We test by isinstance.
        """
        df = _valid_counts_df()
        otu = OTUTable(counts=df)
        asv = ASVTable(counts=df)
        assert isinstance(otu, OTUTable)
        assert not isinstance(otu, ASVTable)
        assert isinstance(asv, ASVTable)
        assert not isinstance(asv, OTUTable)


# ---------------------------------------------------------------------------
# Genus
# ---------------------------------------------------------------------------


class TestGenus:
    def test_minimal_construction(self) -> None:
        g = Genus(name="Bacteroides")
        assert g.name == "Bacteroides"
        assert g.ncbi_taxid is None
        assert g.lineage is None

    def test_full_construction(self) -> None:
        g = Genus(
            name="Bacteroides",
            ncbi_taxid=816,
            lineage="k__Bacteria;p__Bacteroidetes;c__Bacteroidia;"
            "o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides",
        )
        assert g.ncbi_taxid == 816
        assert g.lineage is not None
        assert g.lineage.startswith("k__Bacteria")

    def test_name_required(self) -> None:
        with pytest.raises(ValidationError):
            Genus()  # type: ignore[call-arg]

    def test_name_rejects_empty(self) -> None:
        with pytest.raises(ValidationError):
            Genus(name="")

    def test_ncbi_taxid_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Genus(name="x", ncbi_taxid=0)
        with pytest.raises(ValidationError):
            Genus(name="x", ncbi_taxid=-1)

    def test_is_frozen(self) -> None:
        g = Genus(name="Bacteroides")
        with pytest.raises(ValidationError):
            g.name = "Prevotella"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Note: MAG / BGC / ARG test classes removed in v5 migration
# ---------------------------------------------------------------------------
# Per ``docs/v5_00 critic-2``, the long-read modality (HLRMDB) is no longer
# in scope. The ``MAG``, ``BGC``, and ``ARG`` Pydantic concepts were removed
# from ``microflow.concepts.tables``; their tests are intentionally gone.
# Reintroducing them requires the long-read modality to be re-scoped first.
