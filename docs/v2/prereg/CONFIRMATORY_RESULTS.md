# Held-out analysis on the validation half (internally pre-specified, LOCK.md)

Run: `runs/atlas_validation_v2.0`. Module tests: studentised permutation $t$, BH over all 14 module tests.

| Disease | Samples | Strata | Omnibus p | Periodontal t | q | Upper-GI t | q | Calibrated coherence p |
|---|---|---|---|---|---|---|---|---|
| CRC | 1039 | 6 | 0.0001 | 4.50 | 0.0007 | -1.21 | 0.335 | 0.005 |
| PD | 1151 | 5 | 0.0001 | 2.45 | 0.0224 | 0.28 | 0.85 | 0.01 |
| CD | 218 | 2 | 0.0001 | 3.01 | 0.00233 | 3.80 | 0.0007 | 0.005 |
| UC | 161 | 2 | 0.0006 | 1.29 | 0.175 | 2.38 | 0.0224 | 0.06 |
| T2D | 191 | 2 | 0.2993 | -0.22 | 0.85 | 0.53 | 0.696 | 0.295 |
| adenoma | 144 | 2 | 0.0001 | 1.05 | 0.468 | -2.75 | 0.0224 | 0.02 |
| CDI | 170 | 3 | 0.0001 | 1.48 | 0.0889 | 2.93 | 0.00455 | 0.01 |

| Hypothesis | Rule | Result | Verdict |
|---|---|---|---|
| H-1(a) | periodontal q ≤ 0.05 and positive in CRC; not significant in ≥ 3 of 6 other diseases | CRC: yes; not significant in 4 of 6 | **pass** |
| H-3 per disease (CRC) | calibrated coherence one-sided p < 0.05 | p = 0.005 | pass |
| H-3 per disease (PD) | calibrated coherence one-sided p < 0.05 | p = 0.01 | pass |
| H-3 per disease (CD) | calibrated coherence one-sided p < 0.05 | p = 0.005 | pass |
| H-3 per disease (UC) | calibrated coherence one-sided p < 0.05 | p = 0.06 | fail |
| H-3 per disease (T2D) | calibrated coherence one-sided p < 0.05 | p = 0.295 | fail |
| H-3 per disease (adenoma) | calibrated coherence one-sided p < 0.05 | p = 0.02 | pass |
| H-3 per disease (CDI) | calibrated coherence one-sided p < 0.05 | p = 0.01 | pass |

H-1(b), H-2, the joint-$g$ / branch-length-shuffle / leave-one-study-out parts of H-3 and H-4–H-6 were deferred to the manuscript analysis before this run (LOCK.md) and are not evaluated here.

## Reading

* **H-1(a) replicated** on held-out studies: the periodontal module rose in CRC ($t=4.50$, 1,039
  samples, 6 studies) and was not significant in 4 of 6 other diseases. It was, however, significant in
  Crohn's disease (as in the discovery half) and in Parkinson's disease ($t=2.45$, $q=0.022$), where the
  discovery half showed $t=-1.07$: the "CRC-specific" reading holds only in the weaker form the rule
  states.
* The upper-GI module again did not rise in CRC ($t=-1.21$) and rose in CD, UC and CDI, as in the
  discovery half; in adenoma it fell ($t=-2.75$, $q=0.022$).
* **H-3 per disease:** clade-coherent shifts in CRC, PD, CD, adenoma and CDI (p ≤ 0.02); not in UC
  (p = 0.06) or T2D (p = 0.30; T2D also had no overall difference in this half, omnibus p = 0.30).
* The validation half overlaps studies seen in the exploratory pooled runs (PREREG §1); these are
  replications on held-out studies, not independent confirmation.
* Wording for the manuscript (v2.1): "the periodontal module rose in colorectal cancer in both halves
  of the public studies; it also rose in Crohn's disease and, in the held-out half, in Parkinson's
  disease", not "a CRC-specific signal". A claim of specificity would need a direct test of the
  difference between diseases, which was not pre-specified.
