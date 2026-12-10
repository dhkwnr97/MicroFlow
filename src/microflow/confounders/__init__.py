"""Covariates that commonly confound case-control microbiome contrasts.

* :mod:`microflow.confounders.medication` - drug exposure flags from ATC codes.
* :mod:`microflow.confounders.load` - microbial load and sequencing depth.

All builders return a DataFrame indexed by sample with numeric columns and NaN
where the information was *not recorded* (as opposed to recorded as absent).
NaN covariates are dropped per stratum by :func:`microflow.engine.contrast.build_design`
(``covariate_missing="mixed"``), so a study that never recorded medication
is analysed without that adjustment and the report says so.
"""

from microflow.confounders.load import depth_covariate, load_covariate
from microflow.confounders.medication import ATC_GROUPS, atc_flags

__all__ = ["ATC_GROUPS", "atc_flags", "depth_covariate", "load_covariate"]
