"""Baselines the optional OT-CFM generator must beat (G2).

    augcoda: Aitchison-geometry compositional augmentation (the must-beat
             fairness/coverage baseline; Gordon-Rodriguez 2022). Pure numpy.
    (plain-CFM / B-CFM0 is ``coupling.ot_cfm_minibatch_pairing`` skipped — see
     microflow.generative.coupling.)

TaxaPLN and GENOT are cited as related work / upgrade path, not implemented.
"""

from __future__ import annotations
