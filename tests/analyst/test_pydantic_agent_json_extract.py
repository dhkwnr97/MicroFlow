from __future__ import annotations

from microflow.analyst.provider.pydantic_agent import _extract_json


def test_extract_json_from_raw_object() -> None:
    text = '{"candidates": [{"feature_id": "x"}]}'
    parsed = _extract_json(text)
    assert parsed["candidates"][0]["feature_id"] == "x"


def test_extract_json_from_markdown_fence() -> None:
    text = """```json
{
  "interpretations": [
    {
      "feature_id": "ncbi_35832",
      "feature_name": "ncbi_35832",
      "direction": "up_in_case",
      "narrative": "Exploratory finding.",
      "has_literature_support": false,
      "citations": []
    }
  ]
}
```"""
    parsed = _extract_json(text)
    assert parsed["interpretations"][0]["feature_id"] == "ncbi_35832"


def test_extract_json_with_prose_prefix_suffix() -> None:
    text = """Here is the JSON:
{
  "caveats": [
    {
      "category": "cohort_shift",
      "severity": "warn",
      "message": "Coverage is a cohort-shift diagnostic."
    }
  ],
  "headline": "Exploratory microbiome report.",
  "key_findings": ["a", "b", "c"]
}
Done."""
    parsed = _extract_json(text)
    assert parsed["headline"] == "Exploratory microbiome report."
    assert len(parsed["key_findings"]) == 3


def test_extract_json_ignores_braces_inside_strings() -> None:
    text = """```json
{
  "headline": "This string contains braces {like this}.",
  "key_findings": ["a", "b", "c"]
}
```"""
    parsed = _extract_json(text)
    assert parsed["headline"] == "This string contains braces {like this}."
