"""Design wizard: suggest an analysis design from a sample table and save it as TOML.

``suggest_design(samples)`` looks at the metadata columns and proposes

* a study / batch column (named like study, cohort, batch, project, dataset, or
  a categorical column with 2-50 levels of >= 5 samples each) used as stratum,
  so that every comparison is made within a study;
* group columns with 2-10 levels including a control-like label (control,
  healthy, CTR, normal, HC, non-IBD) and the other levels as cases;
* numeric covariates such as age, BMI or sequencing depth;

and returns a draft ``AnalysisSpec`` (as a dict) plus plain-language
explanations.  ``interactive_wizard`` asks the user to confirm each choice;
``write_design_toml`` / ``read_design_toml`` store the result in a file the
user can read and edit.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from microflow.concepts.design import AnalysisSpec, ContrastSpec

__all__ = [
    "suggest_design",
    "write_design_toml",
    "read_design_toml",
    "interactive_wizard",
    "CONTROL_LABELS",
]

CONTROL_LABELS = (
    "control",
    "controls",
    "healthy",
    "ctr",
    "ctrl",
    "normal",
    "hc",
    "non-ibd",
    "nonibd",
    "non ibd",
    "healthy control",
    "healthy controls",
    "healthy_control",
    "hc_control",
)
STUDY_NAMES = (
    "study",
    "study_name",
    "study_code",
    "study_id",
    "studyid",
    "cohort",
    "cohort_name",
    "batch",
    "batch_id",
    "project",
    "project_id",
    "bioproject",
    "dataset",
    "dataset_name",
    "center",
    "centre",
    "site",
    "run_batch",
    "sequencing_batch",
)
GROUP_HINTS = (
    "disease",
    "condition",
    "status",
    "group",
    "diagnosis",
    "phenotype",
    "case",
    "class",
    "cohort_type",
    "health",
    "arm",
    "treatment",
)
NOT_STRATUM = (
    "sex",
    "gender",
    "smoker",
    "smoking",
    "antibiotic",
    "antibiotics",
    "alcohol",
    "diet",
    "body_site",
    "age_category",
    "ever_smoker",
)
COVARIATE_PATTERNS = {
    "age": r"^(age|age_years|age_at_sampling|host_age)$",
    "BMI": r"^(bmi|body_mass_index|host_bmi)$",
    "read depth": r"^(number_reads|n_reads|read_count|reads|read_depth|sequencing_depth|depth|library_size|"
    r"total_reads|number_bases)$",
}
READER_COLUMNS = ("unclassified_fraction", "eukaryote_fraction")
MIN_GROUP = 5
MIN_COVARIATE_COVERAGE = 0.8


def _norm(v: object) -> str:
    return re.sub(r"[\s_]+", " ", str(v).strip().lower())


def is_control_label(v: object) -> bool:
    s = _norm(v)
    if s in {_norm(c) for c in CONTROL_LABELS}:
        return True
    return bool(re.search(r"\b(controls?|healthy)\b", s)) and not re.search(
        r"\b(un|non)controlled\b", s
    )


def _levels(col: pd.Series) -> pd.Series:
    return col.dropna().astype(str).str.strip().replace("", np.nan).dropna().value_counts()


def _is_numeric(col: pd.Series) -> bool:
    num = pd.to_numeric(col, errors="coerce")
    return bool(col.notna().sum()) and num.notna().sum() >= 0.9 * col.notna().sum()


def _idlike(col: pd.Series) -> bool:
    lv = _levels(col)
    return len(lv) > 0.9 * max(col.notna().sum(), 1) and len(lv) > 50


def suggest_design(samples: pd.DataFrame) -> dict:
    """Heuristic design suggestions; see the module docstring.

    Returns a dict with keys ``study_column``, ``study_candidates``,
    ``group_candidates``, ``covariates`` (chosen), ``covariate_candidates``,
    ``spec`` (an AnalysisSpec-compatible dict, or None when no comparison was
    found) and ``explanations`` (plain-language list).
    """
    cols = [c for c in samples.columns if c not in READER_COLUMNS]
    n = len(samples)
    expl: list[str] = []
    # ------------------------------------------------------------ group columns
    groups = []
    for c in cols:
        col = samples[c]
        if _is_numeric(col) or _idlike(col):
            continue
        lv = _levels(col)
        if not 2 <= len(lv) <= 10:
            continue
        ctrl = [str(v) for v in lv.index if is_control_label(v)]
        if not ctrl:
            continue
        n_ctrl = int(lv[ctrl].sum())
        cases = [str(v) for v in lv.index if v not in ctrl and lv[v] >= MIN_GROUP]
        small = [str(v) for v in lv.index if v not in ctrl and lv[v] < MIN_GROUP]
        if not cases or n_ctrl < MIN_GROUP:
            continue
        n_case = int(lv[cases].sum())
        name_bonus = 1.0 if any(h in c.lower() for h in GROUP_HINTS) else 0.0
        balance = min(n_case, n_ctrl) / max(n_case, n_ctrl)
        score = name_bonus + balance + (n_case + n_ctrl) / max(n, 1) - 0.05 * len(lv)
        groups.append(
            {
                "column": c,
                "levels": {str(k): int(v) for k, v in lv.items()},
                "control_values": ctrl,
                "case_values": cases,
                "too_small_values": small,
                "n_control": n_ctrl,
                "n_case": n_case,
                "score": round(float(score), 4),
            }
        )
    groups.sort(key=lambda g: -g["score"])
    group_cols = {g["column"] for g in groups}
    # ------------------------------------------------------------ study column
    studies = []
    for c in cols:
        if c in group_cols:
            continue
        col = samples[c]
        lv = _levels(col)
        if len(lv) < 1 or _is_numeric(col) and not re.search(r"batch|plate|run", c.lower()):
            continue
        named = c.lower().strip() in STUDY_NAMES or bool(
            re.search(
                r"(^|_)(study|cohort|batch|project|dataset)"
                r"(_|$)",
                c.lower(),
            )
        )
        ok_levels = 2 <= len(lv) <= 50 and int(lv.min()) >= MIN_GROUP
        if named and len(lv) >= 1:
            studies.append(
                {
                    "column": c,
                    "n_levels": int(len(lv)),
                    "levels": {str(k): int(v) for k, v in lv.items()},
                    "named": True,
                    "score": 2.0 + (1.0 if ok_levels else 0.0),
                }
            )
        elif (
            ok_levels
            and not any(w in c.lower() for w in NOT_STRATUM)
            and not set(map(_norm, lv.index)) <= {"yes", "no", "true", "false", "0", "1", "y", "n"}
        ):
            studies.append(
                {
                    "column": c,
                    "n_levels": int(len(lv)),
                    "levels": {str(k): int(v) for k, v in lv.items()},
                    "named": False,
                    "score": 0.5,
                }
            )
    studies.sort(key=lambda s: -s["score"])
    study = (
        studies[0]["column"]
        if studies and (studies[0]["named"] or studies[0]["score"] >= 0.5)
        else None
    )
    if study is not None and studies[0]["n_levels"] < 2:
        expl.append(
            f"All samples come from one study ('{study}' has a single value), so no study adjustment is "
            "needed."
        )
        study = None
    elif study is not None:
        st = studies[0]
        expl.append(
            f"Comparisons will be made within each study, using the column '{study}' "
            f"({st['n_levels']} studies). This prevents differences between studies (DNA extraction, "
            "sequencing, population) from looking like disease effects."
        )
        if not st["named"]:
            expl.append(
                f"'{study}' was chosen because it splits the samples into groups of at least {MIN_GROUP}; "
                "change it if it is not a study or batch."
            )
    else:
        expl.append(
            "No study or batch column was found; all samples are treated as one study. If the samples come "
            "from several studies, add a column such as 'study' to the metadata."
        )
    # ------------------------------------------------------------ covariates
    cov_cands, chosen = [], []
    for c in cols:
        for label, pat in COVARIATE_PATTERNS.items():
            if re.match(pat, c.strip().lower()):
                num = pd.to_numeric(samples[c], errors="coerce")
                frac = float(num.notna().mean()) if n else 0.0
                if num.nunique() < 2:
                    continue
                cov_cands.append({"column": c, "kind": label, "fraction_observed": round(frac, 3)})
                break
    # at most one covariate per kind (e.g. read counts OR bases, which are collinear);
    # best observed first, read counts preferred over bases
    kinds_done: set[str] = set()
    for cc in sorted(
        cov_cands, key=lambda x: (-x["fraction_observed"], "bases" in x["column"].lower())
    ):
        if cc["kind"] not in kinds_done and cc["fraction_observed"] >= MIN_COVARIATE_COVERAGE:
            chosen.append(cc["column"])
            kinds_done.add(cc["kind"])
    chosen = [cc["column"] for cc in cov_cands if cc["column"] in chosen]
    for cc in cov_cands:
        if cc["column"] in chosen:
            expl.append(
                f"Adjusting for {cc['kind']} ('{cc['column']}', known for {100 * cc['fraction_observed']:.0f}% "
                "of samples)."
            )
        elif cc["fraction_observed"] >= MIN_COVARIATE_COVERAGE:
            expl.append(
                f"'{cc['column']}' is not adjusted for because another {cc['kind']} column is used."
            )
        else:
            expl.append(
                f"'{cc['column']}' ({cc['kind']}) is known for only {100 * cc['fraction_observed']:.0f}% of "
                "samples and is not adjusted for by default."
            )
    # ------------------------------------------------------------ draft spec
    spec = None
    if groups:
        g = groups[0]
        contrasts = []
        for case in g["case_values"][:6]:
            contrasts.append(
                ContrastSpec(
                    name=f"{case} vs {'/'.join(g['control_values'])}",
                    variable=g["column"],
                    kind="binary",
                    case_values=[case],
                    control_values=g["control_values"],
                    stratum=study,
                    covariates=list(chosen),
                )
            )
        spec = AnalysisSpec(contrasts=contrasts).model_dump()
        expl.insert(
            0,
            f"Comparing groups in the column '{g['column']}': "
            + "; ".join(f"{case} ({g['levels'][case]} samples)" for case in g["case_values"][:6])
            + f" against {' / '.join(g['control_values'])} ({g['n_control']} samples).",
        )
        if g["too_small_values"]:
            expl.append(
                f"Groups with fewer than {MIN_GROUP} samples are left out: {', '.join(g['too_small_values'])}."
            )
        if len(groups) > 1:
            expl.append(
                "Other columns that could define groups: "
                + ", ".join(f"'{x['column']}'" for x in groups[1:4])
                + "."
            )
    else:
        expl.insert(
            0,
            "No column with a control group (e.g. 'control' or 'healthy') was found. Choose the comparison "
            "yourself in the wizard or edit the design file.",
        )
    return {
        "study_column": study,
        "study_candidates": studies[:5],
        "group_candidates": groups[:5],
        "covariates": chosen,
        "covariate_candidates": cov_cands,
        "spec": spec,
        "explanations": expl,
    }


# ------------------------------------------------------------------- TOML
_HEADER = """\
# MicroFlow analysis design.
# Each [[contrasts]] block is one comparison:
#   variable        metadata column that defines the groups
#   case_values     group(s) compared against ...
#   control_values  ... the reference group(s)
#   stratum         study / batch column; comparisons are made within each value (optional)
#   covariates      numeric or categorical columns adjusted for (optional)
# permutations: more permutations give more precise p-values but take longer.
# Lines starting with '#' are comments.

"""


def write_design_toml(spec: AnalysisSpec, path: str | Path) -> Path:
    """Write ``spec`` as an annotated TOML file (None values are omitted)."""
    import tomli_w

    path = Path(path)
    data = spec.model_dump(exclude_none=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HEADER + tomli_w.dumps(data))
    return path


def read_design_toml(path: str | Path) -> AnalysisSpec:
    """Read and validate a design TOML file."""
    path = Path(path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return AnalysisSpec.model_validate(data)


# ------------------------------------------------------------- interactive
def interactive_wizard(
    samples: pd.DataFrame, *, ask: Callable[..., str] | None = None, console=None
) -> AnalysisSpec:
    """Ask the user to confirm or change each suggested design choice.

    ask(prompt, default=..., choices=...) -> str defaults to rich's Prompt.ask;
    tests can pass a scripted function.
    """
    from rich.console import Console
    from rich.markup import escape
    from rich.prompt import Prompt
    from rich.table import Table

    con = console or Console()
    ask = ask or (lambda prompt, **kw: Prompt.ask(prompt, console=con, **kw))
    sug = suggest_design(samples)
    con.print(
        "[bold]MicroFlow design wizard[/bold] - press Enter to accept the suggestion in brackets.\n"
    )
    for e in sug["explanations"]:
        con.print(f"  - {escape(str(e))}")
    tab = Table(title="Metadata columns", show_lines=False)
    tab.add_column("column")
    tab.add_column("values (most common first)")
    cols = [c for c in samples.columns if c not in READER_COLUMNS]
    for c in cols[:40]:
        lv = _levels(samples[c])
        shown = ", ".join(f"{k} ({v})" for k, v in list(lv.items())[:4]) + (
            " ..." if len(lv) > 4 else ""
        )
        tab.add_row(escape(str(c)), escape(shown))
    con.print(tab)
    g0 = sug["group_candidates"][0] if sug["group_candidates"] else None
    var = ask(
        "Which column defines the groups to compare?",
        default=g0["column"] if g0 else None,
        choices=[str(c) for c in cols],
    )
    lv = _levels(samples[var])
    default_ctrl = ",".join(v for v in lv.index if is_control_label(v)) or (
        str(lv.index[0]) if len(lv) else ""
    )
    ctrl = [
        v.strip()
        for v in ask(
            f"Control (reference) value(s) of '{var}', comma-separated", default=default_ctrl
        ).split(",")
        if v.strip()
    ]
    default_case = ",".join(str(v) for v in lv.index if str(v) not in ctrl and lv[v] >= MIN_GROUP)
    cases = [
        v.strip()
        for v in ask(
            "Case value(s); each becomes its own comparison, comma-separated", default=default_case
        ).split(",")
        if v.strip()
    ]
    unknown = [v for v in ctrl + cases if v not in set(map(str, lv.index))]
    if unknown:
        con.print(
            f"[yellow]Note: {escape(', '.join(unknown))} do not occur in '{escape(var)}'.[/yellow]"
        )
    st = ask(
        "Study / batch column for within-study comparisons ('none' for no adjustment)",
        default=sug["study_column"] or "none",
    )
    stratum = None if st.strip().lower() in ("none", "", "-") else st.strip()
    covs = ask(
        "Covariates to adjust for, comma-separated ('none' for no adjustment)",
        default=",".join(sug["covariates"]) or "none",
    )
    covariates = (
        []
        if covs.strip().lower() in ("none", "", "-")
        else [c.strip() for c in covs.split(",") if c.strip()]
    )
    perms = int(ask("Number of permutations", default="9999"))
    contrasts = [
        ContrastSpec(
            name=f"{case} vs {'/'.join(ctrl)}",
            variable=var,
            case_values=[case],
            control_values=ctrl,
            stratum=stratum,
            covariates=covariates,
        )
        for case in cases
    ]
    return AnalysisSpec(contrasts=contrasts, permutations=perms)
