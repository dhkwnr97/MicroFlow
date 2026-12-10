# Blinded end-to-end validation, round 3 — pre-registered expectations

Written 2026-11-30, after rounds 1 and 2 were unblinded and **before** any round-3 dataset was
analysed. The SHA-256 of this file is recorded in `BLIND_LOG.md` before the analyses start; the file
is not edited afterwards.

## Purpose

Round 3 tests the changes made after round 2 (METHODS §12 rows 20–21 and the co-primary decision
rule of §4.4a) on sources never used before: the co-primary omnibus decision (mean flow and
typical-sample rank tests, Bonferroni), the van Elteren rank check with study or family strata, the
BH-calibrated technical-signal flag, and the rule that an atlas similarity counts only with a signal.
All three sources are 16S amplicon genus tables, a format with one earlier dataset (round 2).

## Design

As in rounds 1–2: per source, groups balanced within stratum by random subsampling; a true-label and a
within-stratum permuted-label version; random codes; groups recoded `A`/`B` at random; identifiers
replaced; the key written by the script and opened only after the calls are recorded. CLI defaults
(B = 9,999; strata as below; no covariates); comparison with the final discovery atlas
(`runs/atlas_discovery_v2.0_final`, null B = 999).

| Source | Case vs control | Stratum | Per group after balancing (expected) |
|---|---|---|---|
| Sinha 2016 ([DOI](https://doi.org/10.1371/journal.pone.0152126)) | colorectal cancer vs hospital controls | hospital (3) | about 40 |
| Jacobs 2016 ([DOI](https://doi.org/10.1016/j.jcmgh.2016.06.004)) | IBD (CD and UC) vs unaffected first-degree relatives | family | about 30 |
| Kang 2018 ([DOI](https://doi.org/10.1016/j.anaerobe.2017.12.007), not read in full) | autism vs neurotypical | none | about 21 |

## Decision rules (fixed now)

| Call | Rule |
|---|---|
| Signal present | combined omnibus $p=\min\{1,2\min(p_{\mathrm{mean}},p_{\mathrm{rank}})\}\le0.01$ **and** at least one branch with $q\le0.05$ in the mean or the rank family |
| Case group (CRC) | the group into which *Fusobacterium* or *Porphyromonas* (or the periodontal module) move, by the mean or the rank test; the source study reports both genera higher in cancer and Clostridia and Lachnospiraceae lower |
| Case group (IBD) | the group into which Enterobacteriaceae or *Mediterraneibacter* (*Ruminococcus gnavus*) move, or out of which *Faecalibacterium* moves, by the mean or the rank test, with no contradiction among these three |
| Case group (autism) | not called |
| Atlas match | the atlas disease with the largest calibrated share $S$ with $q\le0.05$, **counted only when the signal is present** |
| Technical flag | the number of reported lineages flagged "possible technical signal" is recorded |

Before unblinding every signal-present dataset gets both the CRC and the IBD case-group call.

## Pass criteria (strictness chosen per criterion)

| # | Criterion | Strictness | Rule |
|---|---|---|---|
| 1 | Specificity | strict | **no** permuted dataset called "signal present" (0 of 3) |
| 2 | Atlas without signal | strict | no permuted dataset reported with an atlas match |
| 3 | Technical flag under the null | strict | no reported lineage flagged in a permuted dataset |
| 4 | Sensitivity | lenient (all groups < 100 per arm) | at least 1 of the 2 disease datasets with a published community difference (Sinha CRC, Jacobs IBD) called "signal present" |
| 5 | Direction | strict on errors, lenient on misses | no signal-present CRC or IBD dataset gets the wrong case group; "undetermined" is a miss, not an error |
| 6 | Literature | moderate | concordance ≥ 0.7 over the expected genera that the run reports (mean or rank family, $q\le0.05$) for each signal-present CRC or IBD dataset; fewer than 2 evaluable genera = not evaluable |

## Expected directions (case relative to control)

| Case | Higher in case | Lower in case | Source |
|---|---|---|---|
| CRC | *Fusobacterium*, *Porphyromonas* (*Atopobium* in the authors' earlier report) | class Clostridia, family Lachnospiraceae | [Sinha 2016](https://doi.org/10.1371/journal.pone.0152126) |
| IBD | Enterobacteriaceae (*Escherichia*), *Mediterraneibacter* (*R. gnavus*) — taxa of the IBD-associated community type | *Faecalibacterium* (background literature cited by the authors) | [Jacobs 2016](https://doi.org/10.1016/j.jcmgh.2016.06.004) |
| Autism | none pre-specified | none pre-specified | – |
