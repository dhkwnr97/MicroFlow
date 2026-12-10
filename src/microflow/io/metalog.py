"""Readers for the Metalog public metagenome resource (Kuhn et al. 2025, NAR; ODbL).

Metalog ships harmonised human metadata and MetaPhlAn 4 (vJun23) profiles for
~92,000 human samples.  Profiles are a long table
``sample_alias  clade_name  rel_abund`` with all ranks; relative abundances are
percentages that sum to 100 per rank.  We read only the SGB rows (``t__``),
which are the leaves of the MetaPhlAn taxonomy and therefore partition the
classified mass without double counting.

Large files are scanned out-of-core with DuckDB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

CONTROL_LABELS = ("CTR",)
FECAL = "fecal material [ENVO:00002003]"


def read_metadata(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", low_memory=False)


@dataclass
class CaseControlSelection:
    samples: pd.DataFrame  # one row per selected sample
    studies: pd.DataFrame  # per disease x study counts
    excluded: dict[str, int] = field(default_factory=dict)


def select_case_control(
    meta: pd.DataFrame,
    diseases: list[str] | None = None,
    *,
    min_per_group: int = 10,
    adults_only: bool = True,
    one_per_subject: bool = True,
) -> CaseControlSelection:
    """Fecal samples of studies that contain both cases of a disease and controls.

    A study contributes to disease d when it has >= ``min_per_group`` subjects
    with status d and >= ``min_per_group`` controls (status 'CTR').  With
    ``one_per_subject`` the earliest timepoint of each subject is kept.
    """
    m = meta.copy()
    excl = {}
    n0 = len(m)
    m = m[m["environment_material"] == FECAL]
    excl["not_fecal"] = n0 - len(m)
    if adults_only:
        age = pd.to_numeric(m["age_years"], errors="coerce")
        cat = m["age_category"].astype(str)
        child = (age < 18) | cat.isin(
            [
                "baby",
                "child",
                "adolescent",
                "baby, child",
                "child, adolescent",
                "baby, child, adolescent",
            ]
        )
        excl["not_adult"] = int(child.sum())
        m = m[~child]
    m = m[m["subject_disease_status"].notna()]
    if one_per_subject:
        tp = pd.to_numeric(m["timepoint"], errors="coerce").fillna(np.inf)
        m = m.assign(_tp=tp, _subj=m["study_code"].astype(str) + "|" + m["subject_id"].astype(str))
        m = m.sort_values(["_subj", "_tp", "sample_alias"])
        before = len(m)
        m = m.drop_duplicates("_subj", keep="first")
        excl["repeated_subject_samples"] = before - len(m)
        m = m.drop(columns=["_tp", "_subj"])
    status = m["subject_disease_status"].astype(str)
    is_ctrl = status.isin(CONTROL_LABELS)
    rows, recs = [], []
    candidates = diseases or sorted(set(status[~is_ctrl]) - {"COHORT"})
    for d in candidates:
        for study, g in m[(status == d) | is_ctrl].groupby("study_code"):
            st = g["subject_disease_status"].astype(str)
            n_case, n_ctrl = int((st == d).sum()), int(st.isin(CONTROL_LABELS).sum())
            if n_case >= min_per_group and n_ctrl >= min_per_group:
                recs.append((d, study, n_case, n_ctrl))
                gg = g.assign(contrast=d, label=np.where(st == d, "case", "control"))
                rows.append(gg)
    samples = pd.concat(rows, ignore_index=True) if rows else m.iloc[:0]
    studies = pd.DataFrame(recs, columns=["disease", "study", "n_case", "n_control"])
    return CaseControlSelection(samples, studies, excl)


def dedup_by_run(samples: pd.DataFrame, mapping_path: str | Path) -> tuple[pd.DataFrame, int]:
    """Drop samples whose sequencing runs also belong to another, earlier-kept sample.

    Works at the level of distinct sample aliases (a control sample may legitimately
    appear in several disease contrasts of the same study).  Returns the filtered
    table and the number of aliases removed as cross-sample duplicates.
    """
    mp = pd.read_csv(mapping_path, sep="\t", usecols=["sample_alias", "kind", "external_id"])
    runs = mp[mp["kind"] == "run"].groupby("sample_alias")["external_id"].apply(frozenset)
    seen: set[str] = set()
    drop: set[str] = set()
    for alias in pd.unique(samples["sample_alias"]):
        r = runs.get(alias, frozenset())
        if r and (r & seen):
            drop.add(alias)
            continue
        seen |= set(r)
    out = samples[~samples["sample_alias"].isin(drop)].copy()
    return out, len(drop)


def read_sgb_profiles(
    path: str | Path, sample_aliases: list[str] | np.ndarray, *, threads: int = 2
) -> pd.DataFrame:
    """Long table (sample_alias, sgb, rel_abund in [0,1]) of SGB rows for the given samples."""
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    con.register("wanted", pd.DataFrame({"sample_alias": np.asarray(sample_aliases, dtype=str)}))
    q = f"""
        SELECT p.sample_alias, p.clade_name AS sgb, p.rel_abund / 100.0 AS rel_abund
        FROM read_csv('{Path(path).as_posix()}', delim='\t', header=true,
                      columns={{'sample_alias':'VARCHAR','clade_name':'VARCHAR','rel_abund':'DOUBLE'}}) p
        JOIN wanted w USING (sample_alias)
        WHERE p.clade_name LIKE 't__%' AND p.rel_abund > 0
    """
    df = con.execute(q).df()
    con.close()
    return df


def read_load(path: str | Path) -> pd.Series:
    """Predicted fecal microbial load (cells per gram; Nishijima et al. 2025 MLP), indexed by sample."""
    s = pd.read_csv(path, sep="\t").set_index("sample_alias")["microbial_load_prediction"]
    return s.astype(float)
