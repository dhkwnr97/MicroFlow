# Blinded calls, round 3 (recorded before the key was opened)

Rules: `EXPECTATIONS_ROUND3.md`. Flow sign: positive = higher in group B. Numbers from
`runs/blind_r3/calls_input.tsv`.

| Code | Signal (combined p ≤ 0.01 and ≥ 1 branch q ≤ 0.05) | Case group, CRC rule | Case group, IBD rule | Atlas (only with signal) | Reported lineages flagged technical |
|---|---|---|---|---|---|
| T01 | no (combined p = 1.0; mean 0.92, rank 0.56; 0 branches) | – | – | – | 0 |
| T02 | **yes** (combined p = 0.0002; mean 0.036, rank 0.0001; 105 mean and 99 rank branches) | **A** (*Fusobacterium* into A, mean q = 0.025, rank q = 0.015; periodontal module rank Z = −2.97, p = 0.003; *Porphyromonas* not significant) | **undetermined** (Enterobacteriaceae into A, q = 0.025 / 0.019, but *Mediterraneibacter* into B, rank q = 0.015: contradiction; *Faecalibacterium* not significant) | none (best CRC, S = 0.02, q = 1.0) | 12 |
| T03 | no (combined p = 0.060; mean 0.93, rank 0.030; 0 branches) | – | – | – | 0 |
| T04 | no (combined p = 1.0; 0 branches) | – | – | – | 0 |
| T05 | no (combined p = 0.054; mean 0.027, rank 0.058; 0 branches; 5 TreeBH taxa) | – | – | – | 0 |
| T06 | no (combined p = 1.0; 0 branches) | – | – | – | 0 |

Pairing by data size (visible to the caller): T01/T03 (42 samples, 1 stratum), T02/T06 (66 samples,
21 strata), T04/T05 (84 samples, 3 strata).
