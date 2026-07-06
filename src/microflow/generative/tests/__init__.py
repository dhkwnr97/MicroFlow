"""Optional-generator smokes (require the [generative] extra; skip otherwise).

    smoke_otcfm: micro-test of the OT-CFM coupling (verify-pipeline step 7).
    smoke_g2:    the G2 gate component smoke (coupling + AugCoDa + EOG).

The core must verify green WITHOUT torch, so these print a clear SKIP and exit 0
when the [generative] extra is absent.
"""

from __future__ import annotations
