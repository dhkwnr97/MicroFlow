# Blinded calls, round 2 (recorded before the key was opened)

Rules: `EXPECTATIONS_ROUND2.md`. Flow sign: positive = higher in group B. Numbers from
`runs/blind_r2/calls_input.tsv`.

| Code | Signal present (omnibus p ≤ 0.01 and ≥ 1 branch q ≤ 0.05) | Case group (CRC rule / gastrectomy rule) | Atlas match (best S with q ≤ 0.05) | Notes |
|---|---|---|---|---|
| R01 | no (p = 0.88, 0 branches) | – / – | none (best CD, S = 0.00, q = 1.00) | genus-level table |
| R02 | **no** (p = 0.022, 54 branches) | – / – (not called: no signal) | none (best CD, S = 0.01, q = 1.00) | partial evidence: Simes global mean-shift p = 0.0004, 15 TreeBH taxa; top clades Lachnospiraceae (+, 141 tips), Oscillospiraceae (−), Eggerthellaceae (+), *Blautia* (+), *Thermus* (+, 9 tips; a lineage not expected in the gut, likely a profiling or contamination artefact); oral upper-GI module t = −0.13, periodontal t = 0.84 |
| R03 | no (p = 0.70, 0 branches) | – / – | none (best consensus, S = 0.02, q = 0.23) | genus-level table |
| R04 | no (p = 0.51, 0 branches) | – / – | **CD** (S = 0.21, q = 0.040) | an atlas match without any signal, as for D03 in round 1; upper-GI module t = 1.43 |
| R05 | no (p = 0.46, 0 branches) | – / – | none (best HIV, S = 0.00, q = 1.00) | |
| R06 | no (p = 0.42, 0 branches) | – / – | none (best CDI, S = 0.03, q = 1.00) | |

Pairing by data size and format (visible to the caller, noted for transparency): R01/R03 (72
samples, 361 genera), R02/R04 (84 samples, 46,525 species), R05/R06 (44 samples, 6,524 species).
All six placed 100 % of their mass (species-level 85 % for R02/R04, 76 % for R05/R06; genus-level
87 % for R01/R03).
