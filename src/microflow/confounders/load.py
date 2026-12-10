r"""Microbial load and sequencing depth covariates.

Relative-abundance data cannot distinguish "taxon A increased" from "everything
else decreased".  Fecal microbial load differs systematically between disease
groups and drives many reported associations (Vandeputte et al. 2017;
Nishijima et al. 2025, who predicted load from relative profiles with a model
trained on flow-cytometry and qPCR data, the "MLP" load in Metalog).

Caveat that must be reported with any load adjustment: a *predicted* load is a
deterministic function of the same relative profile that defines the outcome.
Adjusting for it removes the part of the case-control shift that lies along the
load-associated compositional axis; it is a sensitivity analysis, not a
measured-load correction.  Measured load (flow cytometry, qPCR, spike-ins) has
no such circularity and should be preferred when available.

Covariates are returned on the :math:`\log_{10}` scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_covariate(
    load: pd.Series, samples: pd.Index | list[str], *, predicted: bool = True
) -> pd.Series:
    """log10 microbial load aligned to ``samples`` (NaN where unavailable or non-positive)."""
    v = pd.to_numeric(load, errors="coerce").reindex(pd.Index(samples))
    out = np.log10(v.where(v > 0))
    out.name = "log10_load_predicted" if predicted else "log10_load_measured"
    return out


def depth_covariate(read_counts: pd.Series, samples: pd.Index | list[str]) -> pd.Series:
    """log10 read count aligned to ``samples``."""
    v = pd.to_numeric(read_counts, errors="coerce").reindex(pd.Index(samples))
    out = np.log10(v.where(v > 0))
    out.name = "log10_reads"
    return out


def read_metalog_depth(path) -> pd.Series:
    """Metalog ``human_read_counts`` table -> read count per sample alias."""
    df = pd.read_csv(path, sep="\t", usecols=["sample_alias", "read_count"])
    return df.set_index("sample_alias")["read_count"].astype(float)
