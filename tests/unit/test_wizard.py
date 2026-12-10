"""Design wizard: suggestions, TOML round trip, scripted interactive session."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from microflow.agent.wizard import (
    interactive_wizard,
    is_control_label,
    read_design_toml,
    suggest_design,
    write_design_toml,
)
from microflow.concepts.design import AnalysisSpec


def samples(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study = np.repeat(["StudyA_2019", "StudyB_2020", "StudyC_2021"], n // 3)
    cond = rng.choice(["CRC", "control", "adenoma"], size=n, p=[0.4, 0.45, 0.15]).astype(object)
    cond[:3] = "rare_subtype"
    bmi = rng.normal(26, 4, n)
    bmi[: n // 2] = np.nan  # known for half of the samples only
    return pd.DataFrame(
        {
            "subject_id": [f"P{i}" for i in range(n)],
            "study_name": study,
            "study_condition": cond,
            "gender": rng.choice(["male", "female"], n),
            "age": rng.normal(60, 10, n).round(),
            "BMI": bmi,
            "number_reads": rng.integers(1_000_000, 50_000_000, n),
            "unclassified_fraction": rng.random(n) * 0.2,
        },
        index=[f"S{i}" for i in range(n)],
    )


def test_control_labels():
    for v in ("control", "Healthy", "CTR", "HC", "non-IBD", "nonIBD", "Healthy control", "normal"):
        assert is_control_label(v), v
    for v in ("CRC", "uncontrolled diabetes", "adenoma"):
        assert not is_control_label(v), v


def test_suggest_design_picks_study_group_covariates():
    sug = suggest_design(samples())
    assert sug["study_column"] == "study_name"
    g = sug["group_candidates"][0]
    assert g["column"] == "study_condition"
    assert g["control_values"] == ["control"]
    assert set(g["case_values"]) == {"CRC", "adenoma"}
    assert g["too_small_values"] == ["rare_subtype"]
    assert set(sug["covariates"]) == {"age", "number_reads"}  # BMI too sparse
    assert any(c["column"] == "BMI" for c in sug["covariate_candidates"])
    spec = AnalysisSpec.model_validate(sug["spec"])
    assert [c.case_values for c in spec.contrasts] == [["CRC"], ["adenoma"]]
    assert all(
        c.stratum == "study_name" and c.control_values == ["control"] for c in spec.contrasts
    )
    text = " ".join(sug["explanations"])
    assert "within each study" in text and "rare_subtype" in text and "BMI" in text


def test_no_control_and_single_study():
    s = pd.DataFrame(
        {"study": ["one"] * 20, "group": ["x"] * 10 + ["y"] * 10},
        index=[f"S{i}" for i in range(20)],
    )
    sug = suggest_design(s)
    assert sug["spec"] is None
    assert sug["study_column"] is None
    assert any("one study" in e for e in sug["explanations"])
    assert any("No column with a control group" in e for e in sug["explanations"])


def test_fallback_batch_column_without_study_name():
    rng = np.random.default_rng(1)
    s = pd.DataFrame(
        {
            "plate": np.repeat(["p1", "p2", "p3", "p4"], 10),
            "sex": rng.choice(["m", "f"], 40),
            "status": np.tile(["healthy", "IBD"], 20),
        },
        index=[f"S{i}" for i in range(40)],
    )
    sug = suggest_design(s)
    assert sug["study_column"] == "plate"
    assert sug["spec"]["contrasts"][0]["control_values"] == ["healthy"]


def test_toml_roundtrip(tmp_path: Path):
    spec = AnalysisSpec.model_validate(suggest_design(samples())["spec"])
    path = write_design_toml(spec, tmp_path / "d" / "design.toml")
    text = path.read_text()
    assert text.startswith("# MicroFlow analysis design.") and "[[contrasts]]" in text
    back = read_design_toml(path)
    assert back == spec
    path.write_text(text.replace('kind = "binary"', 'kind = "nonsense"', 1))
    with pytest.raises(Exception, match="kind"):
        read_design_toml(path)


def test_interactive_wizard_scripted():
    answers = {
        "Which column": "study_condition",
        "Control": "control",
        "Case": "CRC",
        "Study / batch": "none",
        "Covariates": "age",
        "Number of permutations": "199",
    }
    asked = []

    def ask(prompt, default=None, choices=None):
        asked.append((prompt, default))
        return next(v for k, v in answers.items() if prompt.startswith(k))

    con = Console(file=io.StringIO(), width=100)
    spec = interactive_wizard(samples(), ask=ask, console=con)
    assert len(spec.contrasts) == 1
    c = spec.contrasts[0]
    assert (c.variable, c.case_values, c.control_values, c.stratum, c.covariates) == (
        "study_condition",
        ["CRC"],
        ["control"],
        None,
        ["age"],
    )
    assert spec.permutations == 199
    defaults = dict(asked)
    assert defaults["Which column defines the groups to compare?"] == "study_condition"
    assert any(d == "study_name" for p, d in asked if p.startswith("Study"))
