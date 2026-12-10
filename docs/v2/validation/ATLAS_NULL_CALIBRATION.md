# Calibration of the atlas comparison under the global null (v2.1)

Question (v2.1 roadmap item 4): when a user's data hold no association, how often does
`microflow atlas compare` report an atlas disease as similar (q ≤ 0.05)? In the blinded rounds two
of eight permuted datasets (D03, R04) reached q ≤ 0.05, which is possible by chance (probability
about 0.06 if each permuted dataset has a 5 % chance) but had not been measured.

## Design

* "User" data: real Metalog profiles of three diseases from the **validation half** of the
  pre-specified split, which the discovery atlas did not use: ulcerative colitis (161 samples, 2
  studies), *C. difficile* infection (170 samples, 3 studies) and colorectal cancer (240 samples, the
  3 smallest held-out studies).
* Global null: case/control labels permuted within studies, 200 independent replicates per disease.
* Each replicate runs the package's `compare_with_null` against the discovery atlas
  (`atlas_discovery_v2.0`, 8 diseases plus the 2 consensus flows): explained share $S$,
  permutation p-value with $B=199$ within-study permutations, BH over the 10 atlas entries.
* Script: `scripts/validation/atlas_null_calibration.py`; outputs `runs/validation_v2/atlas_null_*.tsv`.

## Results

| User data | Replicates | P(any atlas entry q ≤ 0.05) | 95% CI (Clopper–Pearson) |
|---|---|---|---|
| Ulcerative colitis, 161 samples, 2 studies | 200 | 0.045 | 0.021–0.084 |
| *C. difficile* infection, 170 samples, 3 studies | 200 | 0.055 | 0.028–0.096 |
| Colorectal cancer, 240 samples, 3 studies | 200 | 0.035 | 0.014–0.071 |
| **Pooled** | 600 | **0.045** | 0.030–0.065 |

Per atlas entry (pooled, 600 replicates each), the share of p ≤ 0.05 was 0.038–0.063 (CD 0.058,
CDI 0.053, CRC 0.045, HIV 0.038, PD 0.063, T2D 0.052, UC 0.053, adenoma 0.043, consensus core 0.058,
consensus LP 0.053). Over all 4,800 disease-level p-values, 5.1 % were ≤ 0.05 and the mean p was 0.64:
the p-values are slightly conservative (an explained share of exactly 0, which happens whenever the
user's flow points away from the atlas flow, gives p = 1).

## Reading

* The calibrated comparison holds its level under the global null on real data: the family-wise
  rate of a spurious "match" is 4.5 % at nominal 5 %, and each atlas entry is individually calibrated.
* The two matches of permuted blinded datasets are consistent with chance at this rate.
* The rule of 2.0 stays: a similarity is reported as a finding only when the user's own overall test
  is significant, because the comparison tests the *alignment* of a difference, not its existence.
* Limitation: the null here is exchangeability within studies. Structure that is not exchangeable
  (for example a processing batch confounded with the groups inside a study) is a real difference in
  the data and can align with an atlas flow; see the semi-synthetic batch analysis.
