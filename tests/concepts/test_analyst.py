"""Tests for ``microflow.concepts.analyst``.

These pin the three Analyst-layer hard invariants:
    1. Quote length cap (15 words per quoted excerpt).
    2. One citation per PMID across the entire AnalystOutput.
    3. Clinical recommendation gated behind research_use_only=False.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from microflow.concepts.analyst import (
    AnalystOutput,
    BiomarkerInterpretation,
    Citation,
    ConfidenceCaveat,
)

# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------


class TestCitation:
    def test_minimal_construction(self) -> None:
        c = Citation(
            pmid=12345,
            title="A study of Bacteroides in IBD",
            year=2021,
            authors=("Smith, J", "Doe, A"),
        )
        assert c.pmid == 12345
        assert c.quote is None

    def test_pmid_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Citation(pmid=0, title="x", year=2020, authors=("a",))
        with pytest.raises(ValidationError):
            Citation(pmid=-1, title="x", year=2020, authors=("a",))

    def test_year_range(self) -> None:
        with pytest.raises(ValidationError):
            Citation(pmid=1, title="x", year=1800, authors=("a",))
        with pytest.raises(ValidationError):
            Citation(pmid=1, title="x", year=2200, authors=("a",))

    def test_authors_must_be_non_empty(self) -> None:
        with pytest.raises(ValidationError):
            Citation(pmid=1, title="x", year=2020, authors=())

    def test_quote_at_fifteen_words_accepted(self) -> None:
        quote = " ".join(["word"] * 15)
        c = Citation(pmid=1, title="x", year=2020, authors=("a",), quote=quote)
        assert c.quote == quote

    def test_quote_above_fifteen_words_rejected(self) -> None:
        quote = " ".join(["word"] * 16)
        with pytest.raises(ValidationError, match=r"15-word|word cap|copyright"):
            Citation(pmid=1, title="x", year=2020, authors=("a",), quote=quote)

    def test_quote_with_unicode_whitespace(self) -> None:
        """Word counting must handle exotic whitespace, not just regular spaces."""
        # Sixteen words separated by em-space (U+2003).
        quote = "\u2003".join(["w"] * 16)
        with pytest.raises(ValidationError, match=r"word"):
            Citation(pmid=1, title="x", year=2020, authors=("a",), quote=quote)

    def test_is_frozen(self) -> None:
        c = Citation(pmid=1, title="x", year=2020, authors=("a",))
        with pytest.raises(ValidationError):
            c.pmid = 2  # type: ignore[misc]


# ---------------------------------------------------------------------------
# BiomarkerInterpretation
# ---------------------------------------------------------------------------


class TestBiomarkerInterpretation:
    def test_with_citation(self) -> None:
        bi = BiomarkerInterpretation(
            feature_id="F1",
            feature_name="Bacteroides",
            direction="up_in_case",
            narrative="Increased in IBD cases.",
            has_literature_support=True,
            citations=(Citation(pmid=1, title="x", year=2021, authors=("a",)),),
        )
        assert len(bi.citations) == 1

    def test_literature_support_requires_citation(self) -> None:
        with pytest.raises(ValidationError, match=r"has_literature_support|citation"):
            BiomarkerInterpretation(
                feature_id="F1",
                feature_name="x",
                direction="up_in_case",
                narrative="claim",
                has_literature_support=True,
                citations=(),
            )

    def test_no_literature_support_allowed_without_citation(self) -> None:
        bi = BiomarkerInterpretation(
            feature_id="F1",
            feature_name="x",
            direction="neutral",
            narrative="Exploratory finding.",
            has_literature_support=False,
        )
        assert bi.citations == ()

    def test_is_frozen(self) -> None:
        bi = BiomarkerInterpretation(
            feature_id="F1",
            feature_name="x",
            direction="neutral",
            narrative="x",
            has_literature_support=False,
        )
        with pytest.raises(ValidationError):
            bi.direction = "up_in_case"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# AnalystOutput
# ---------------------------------------------------------------------------


def _valid_output_kwargs() -> dict[str, object]:
    return {
        "headline": "Headline summary",
        "key_findings": ("F1", "F2", "F3"),
        "llm_model_name": "claude-haiku-4-5",
        "prompt_template_version": "v0.1",
    }


class TestAnalystOutput:
    def test_minimal_construction(self) -> None:
        out = AnalystOutput(**_valid_output_kwargs())  # type: ignore[arg-type]
        assert out.n_biomarkers == 0
        assert out.clinical_recommendation is None
        assert out.research_use_only is True

    def test_key_findings_count_below_three_rejected(self) -> None:
        kwargs = _valid_output_kwargs()
        kwargs["key_findings"] = ("a", "b")
        with pytest.raises(ValidationError, match=r"3-5|FINAL_02"):
            AnalystOutput(**kwargs)  # type: ignore[arg-type]

    def test_key_findings_count_above_five_rejected(self) -> None:
        kwargs = _valid_output_kwargs()
        kwargs["key_findings"] = tuple(f"finding_{i}" for i in range(6))
        with pytest.raises(ValidationError, match=r"3-5|FINAL_02"):
            AnalystOutput(**kwargs)  # type: ignore[arg-type]

    def test_duplicate_pmid_across_biomarkers_rejected(self) -> None:
        """Once-per-source rule applies across the whole AnalystOutput."""
        cite_dup = Citation(pmid=42, title="x", year=2020, authors=("a",))
        bi1 = BiomarkerInterpretation(
            feature_id="F1",
            feature_name="x",
            direction="up_in_case",
            narrative="x",
            has_literature_support=True,
            citations=(cite_dup,),
        )
        bi2 = BiomarkerInterpretation(
            feature_id="F2",
            feature_name="y",
            direction="down_in_case",
            narrative="y",
            has_literature_support=True,
            citations=(cite_dup,),
        )
        kwargs = _valid_output_kwargs()
        kwargs["biomarker_interpretations"] = (bi1, bi2)
        with pytest.raises(ValidationError, match=r"PMID 42|more than once|once-per-source"):
            AnalystOutput(**kwargs)  # type: ignore[arg-type]

    def test_clinical_recommendation_blocked_when_research_only(self) -> None:
        kwargs = _valid_output_kwargs()
        kwargs["clinical_recommendation"] = "Recommend X"
        # research_use_only defaults to True - the recommendation is blocked.
        with pytest.raises(ValidationError, match=r"clinical_recommendation|research_use_only"):
            AnalystOutput(**kwargs)  # type: ignore[arg-type]

    def test_clinical_recommendation_allowed_when_opted_in(self) -> None:
        kwargs = _valid_output_kwargs()
        kwargs["clinical_recommendation"] = "Recommend X"
        kwargs["research_use_only"] = False
        out = AnalystOutput(**kwargs)  # type: ignore[arg-type]
        assert out.clinical_recommendation == "Recommend X"

    def test_all_pmids_dedup_and_sort(self) -> None:
        bi = BiomarkerInterpretation(
            feature_id="F1",
            feature_name="x",
            direction="up_in_case",
            narrative="x",
            has_literature_support=True,
            citations=(Citation(pmid=3, title="a", year=2020, authors=("a",)),),
        )
        kwargs = _valid_output_kwargs()
        kwargs["biomarker_interpretations"] = (bi,)
        out = AnalystOutput(**kwargs)  # type: ignore[arg-type]
        assert out.all_pmids == (3,)

    def test_caveats_field_accepts_per_cohort_warning(self) -> None:
        caveat = ConfidenceCaveat(
            category="conformal_coverage",
            severity="warn",
            message="Per-cohort coverage is a diagnostic, not a guarantee.",
        )
        kwargs = _valid_output_kwargs()
        kwargs["caveats"] = (caveat,)
        out = AnalystOutput(**kwargs)  # type: ignore[arg-type]
        assert len(out.caveats) == 1

    def test_is_frozen(self) -> None:
        out = AnalystOutput(**_valid_output_kwargs())  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            out.headline = "Different"  # type: ignore[misc]
