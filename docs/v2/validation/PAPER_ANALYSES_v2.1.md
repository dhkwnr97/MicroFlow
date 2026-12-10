# Paper analyses run with version 2.1 (not part of the package)

Two analyses for the manuscript, kept out of the software (v2.1 roadmap items 11 and 13). Scripts in
`scripts/analysis/`; outputs in `runs/validation_v2/`.

## 1. Specificity under batch effects (semi-synthetic, `62_semisynthetic_batch.py`)

Real Metalog control samples (colorectal-cancer studies; 4 studies x 60 samples) received
pseudo-labels, so there is no biological difference between "cases" and "controls"; technical
structure was then added on purpose. 30 replicates per scenario, $B=299$ permutations, level 0.05
(overall decision = co-primary rule of METHODS §4.4a).

| Scenario | What was done | Overall signal | ≥ 1 branch at q ≤ 0.05 | Technical flag |
|---|---|---|---|---|
| S0 null | random pseudo-cases within each study | 1/30 (0.033) | 0/30 | none |
| S1a study-confounded, MicroFlow default | pseudo-case probability 0.8 in two studies and 0.2 in the other two; study strata | 0/30 | 0/30 | none |
| S1b same labels, studies pooled | as S1a, analysed as one stratum | **29/30 (0.967)** | 1/30 | none |
| S2 reagent contaminant | a lineage absent from all samples added at 0.002 % to 80 % of the pseudo-cases | 3/30 (0.10) | 0/30 | contaminant lineage flagged in **30/30**; 0 other branches flagged |
| S3 extraction batch | Bacillota and Actinomycetota reduced by 20 % in pseudo-cases (then renormalised) | 6/30 (0.20) | 0/30 | none |

Reading:

* Comparing within studies is what keeps between-study differences from becoming false signals:
  the same confounded labels gave 0 of 30 false signals with study strata and 29 of 30 without.
* A trace contaminant introduced in one processing batch is flagged as a possible technical signal
  every time, with no false flags elsewhere, and rarely moves the overall test.
* A processing batch that changes abundant lineages inside a study (S3) is a real difference in the
  data: when it is detected (here in 6 of 30 replicates at 60 samples per study), MicroFlow cannot tell
  it from biology. Study design (randomising samples across extraction and sequencing batches) is the
  only protection; the README and FINAL_REVIEW state this limitation.

## 2. A scale-free mean omnibus (`61_scalefree_omnibus.py`)

The KR omnibus $\sum_e b_e\lvert\hat\beta_e\rvert$ weights lineages by how much mass moves, so abundant
lineages dominate it; the blinded round-2 gastrectomy dataset (42 per group) was missed by it
(p = 0.022 against the round's 0.01). The script compares it with the package's rank omnibus and with
a scale-free mean statistic, $T_{\max}=\max_e\lvert t_e\rvert$ over the tested branches (HC3-studentised,
labels permuted within strata, so its p-value is exact under exchangeability). Data: Erawijantari
2020 (Borenstein curated table), one sample per subject, 10 random balanced subsamples of 42
gastrectomy and 42 healthy subjects (all 42 patients; 42 of the 54 controls), $B=499$.

| Statistic | Detected at 0.05 | Detected at 0.01 | Median p |
|---|---|---|---|
| KR omnibus (mean flow) | 9/10 | 5/10 | 0.014 |
| Rank omnibus (van Elteren, package) | 10/10 | 10/10 | 0.002 |
| Overall decision, $2\min(p_{\mathrm{KR}},p_{\mathrm{rank}})$ | 10/10 | 9/10 | 0.004 |
| $T_{\max}$ (scale-free mean) | 10/10 | 10/10 | ≤ 0.002 (the floor of $B=499$) |

Reading: the gastrectomy shift is carried by lineages of low or moderate abundance (oral genera), which
the abundance-weighted KR omnibus under-weights. Both scale-free statistics detect it in every
subsample. The co-primary rule already contains a scale-free statistic (the rank omnibus), so adding
$T_{\max}$ to the package would not change this decision; it stays an analysis for the manuscript.
$T_{\max}$ over about 57,000 tested branches of this species-level table is sensitive to single
branches with large studentised statistics, which is why the package keeps the rank omnibus.
