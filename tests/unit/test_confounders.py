import numpy as np
import pandas as pd

from microflow.confounders import atc_flags, load_covariate
from microflow.confounders.medication import parse_atc


def test_parse_atc_tagged_and_bare():
    assert parse_atc("ATC A; ATC A02; ATC A02BC; ATC A02BC01; Omeprazole; vitamin B12") == {
        "A02",
        "A02BC",
        "A02BC01",
    }
    assert parse_atc("A10BA02, C10AA05") == {"A10BA02", "C10AA05"}
    assert parse_atc(np.nan) == set()


def test_atc_flags_recorded_vs_missing():
    meta = pd.DataFrame(
        {
            "medication_with_parents": [
                "ATC A02BC; ATC A02BC01",
                np.nan,
                np.nan,
                "ATC J01; ATC J01MA02",
            ],
            "available_info": ["diet, medication", "medication", "diet", np.nan],
        },
        index=["a", "b", "c", "d"],
    )
    f = atc_flags(meta)
    assert f.loc["a", "drug_ppi"] == 1 and f.loc["a", "drug_antibiotic"] == 0
    assert f.loc["b", "drug_ppi"] == 0  # recorded, none listed
    assert np.isnan(f.loc["c", "drug_ppi"])  # not recorded
    assert f.loc["d", "drug_antibiotic"] == 1  # a listed code implies recorded
    assert f.loc["d", "drug_ppi"] == 0


def test_load_covariate_log10():
    s = pd.Series({"a": 1e11, "b": 0.0, "c": 1e10})
    v = load_covariate(s, ["a", "b", "c", "z"])
    assert v["a"] == 11 and v["c"] == 10 and np.isnan(v["b"]) and np.isnan(v["z"])
