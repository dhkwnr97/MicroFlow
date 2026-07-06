"""FASTQ -> ASV / species-profile -> Greengenes2 -> DEBIAS-M preprocessing.

Linux-only by design. The user supplies FASTQ files; the modules here
invoke external CLI tools (DADA2, MetaPhlAn4, QIIME 2 SEPP) as
subprocess wrappers. Installing the external tools is the user's
responsibility; the wrappers detect and report missing tools rather
than failing cryptically.

Submodules:
    dada2:       FASTQ -> ASV table via DADA2 (R; called via Rscript).
    metaphlan:   FASTQ -> species profile via MetaPhlAn4.
    greengenes2: ASV -> Greengenes2 phylogenetic placement via QIIME 2 SEPP.
    debias_m:    Per-batch correction of CLR-transformed features.
"""

from __future__ import annotations

from microflow.preprocessing.dada2 import (
    DADA2Result,
    run_dada2,
)
from microflow.preprocessing.debias_m import (
    apply_debias_m,
)
from microflow.preprocessing.greengenes2 import (
    GreengenesPlacementResult,
    align_to_greengenes2,
)
from microflow.preprocessing.metaphlan import (
    MetaPhlAnResult,
    run_metaphlan,
)

__all__ = [
    "DADA2Result",
    "GreengenesPlacementResult",
    "MetaPhlAnResult",
    "align_to_greengenes2",
    "apply_debias_m",
    "run_dada2",
    "run_metaphlan",
]
