# Blinded end-to-end validation, round 2 — pre-registered expectations

Written 2026-11-30, after round 1 was unblinded and **before** any round-2 dataset was analysed.
The SHA-256 of this file is recorded in `BLIND_LOG.md` before the analyses start; the file is not
edited afterwards.

## Why a second round

Round 1 (`EXPECTATIONS.md`, `BLIND_CALLS.md`, `BLIND_RESULTS.md`) exposed two engineering defects,
fixed after unblinding (METHODS §12, row 18):

1. pseudo-tips took their higher ranks from the input lineage, so inputs written with an older GTDB
   release produced duplicate phyla (for example `p__Firmicutes_A` next to `p__Bacillota_A`);
2. branches carried by almost no sample were tested, and near-empty environmental lineages were
   selected by TreeBH.

Re-scoring round 1 after these fixes is no longer blind. Round 2 therefore tests the fixed engine on
**new** sources that were not used to develop or tune it. All three are written with GTDB r207-style
lineages (`p__Firmicutes`, `p__Firmicutes_A`, ...), so they exercise fix 1 directly, and one is a
genus-level amplicon table, a format round 1 did not cover.

## Design

Same procedure as round 1: per source, groups balanced by random subsampling, a true-label and a
within-study permuted-label version, random codes, groups recoded `A`/`B` with a random choice of
which is the case group, sample identifiers replaced, the key written by the script and not opened
until all calls are recorded. CLI defaults (no covariates, B = 9,999); comparison with the rebuilt
discovery-half Metalog atlas (null B = 999).

| Source | Data | Case vs control | Per group after balancing | Notes |
|---|---|---|---|---|
| Erawijantari 2020 ([DOI](https://doi.org/10.1136/gutjnl-2019-319188)) | shotgun, species | gastrectomy for gastric cancer vs healthy | 42 | one sample per subject; not a disease in the atlas |
| Kim 2020 ([DOI](https://doi.org/10.1128/mBio.03186-19), not read in full) | 16S amplicon, genera | colorectal carcinoma vs control | 36 | adenoma group not used |
| Mars 2020 ([DOI](https://doi.org/10.1016/j.cell.2020.08.007), not read in full) | shotgun, species | IBS (constipation- and diarrhoea-predominant) vs healthy | 24 | baseline sample (time point 0) per subject |

## Decision rules (fixed now)

| Call | Rule |
|---|---|
| Signal present | as round 1: omnibus permutation $p\le0.01$ **and** at least one edge with BH $q\le0.05$ |
| Case group, CRC | as round 1: the group into which oral-associated genera and facultative anaerobes move **and** from which butyrate producers move out; otherwise "undetermined" |
| Case group, gastrectomy | the group into which the oral upper-GI genera (*Streptococcus*, *Veillonella*, *Actinomyces*, *Rothia*) **and** facultative anaerobes (*Escherichia*, *Enterococcus*, *Enterobacter*) move; butyrate producers are not used, because the source study reports *Roseburia* higher after gastrectomy; otherwise "undetermined" |
| Case group, IBS | not called (no directional expectation) |
| Atlas match | as round 1 |
| Literature concordance | as round 1, on the directions below |

Because the coded datasets do not reveal their source, the case-group rule applied to each dataset
is chosen after unblinding by source; before unblinding, every signal-present dataset gets both calls
(CRC rule and gastrectomy rule) recorded.

## Pass criteria

1. Specificity: no permuted dataset is called "signal present" (allowing at most 1 of 3).
2. Sensitivity: the gastrectomy true-label dataset is called "signal present" (the source study
   reports a clear community difference at a similar size). The CRC and IBS true-label datasets have
   fewer than 100 samples per group; their calls are reported, not scored.
3. Direction: every signal-present true-label CRC or gastrectomy dataset gets the correct case group;
   no wrong call.
4. Atlas: a signal-present CRC dataset matches CRC or adenoma. The gastrectomy match is reported, not
   scored (gastrectomy is not in the atlas; an oral-taxa signature may resemble CRC).
5. Literature: concordance $\ge 0.7$ for each signal-present CRC or gastrectomy dataset.
6. Dispersion: for gastrectomy the dispersion ratio (case/control) is below 1, because the source
   study reports lower within-group Bray–Curtis dissimilarity after gastrectomy. Reported as a check
   of the diagnostic, not a pass criterion.

## Expected directions (case relative to control)

| Case | Expected higher in case | Expected lower in case | Source |
|---|---|---|---|
| Gastrectomy | *Streptococcus*, *Veillonella*, *Prevotella* (oral species), *Lactobacillus* (including the GTDB genera split from it), *Escherichia*, *Enterococcus*, *Enterobacter*, *Atopobium*, Bacilli | *Blautia*, *Coprobacillus*, *Eggerthella*, *Bifidobacterium* | [Erawijantari 2020](https://doi.org/10.1136/gutjnl-2019-319188) |
| CRC | as round 1: *Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*, *Solobacterium* | as round 1 | `EXPECTATIONS.md` |
| IBS | none pre-specified | none pre-specified | – |
