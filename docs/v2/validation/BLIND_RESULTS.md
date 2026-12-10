# Blinded end-to-end validation — results

Rules and expectations: `EXPECTATIONS.md` (round 1) and `EXPECTATIONS_ROUND2.md` (round 2).
Calls made before unblinding: `BLIND_CALLS.md` (round 1) and `BLIND_CALLS_ROUND2.md` (round 2).
Every step and file hash: `BLIND_LOG.md`. Literature scores: `scripts/validation/score_blind.py`.

## Round 1 (engine as of 2026-11-30, before the two fixes)

### Key

| Code | Source | Labels | Case group | Per group | Call | Correct? |
|---|---|---|---|---|---|---|
| D01 | HMP2/IBDMDB IBD | permuted | – | 22 | no signal | yes |
| D02 | Wang 2020 ESRD | true | A | 67 | signal, case A | yes |
| D03 | cMD3 CRC | permuted | – | 540 | no signal | yes |
| D04 | Franzosa 2019 IBD | true | B | 56 | signal, case B | yes |
| D05 | cMD3 IBD | permuted | – | 133 | no signal | yes |
| D06 | cMD3 CRC | true | B | 540 | signal, case B | yes |
| D07 | cMD3 IBD | true | B | 133 | signal, case undetermined (leaning B) | miss |
| D08 | Wang 2020 ESRD | permuted | – | 67 | no signal | yes |
| D09 | Franzosa 2019 IBD | permuted | – | 56 | no signal | yes |
| D10 | HMP2/IBDMDB IBD | true | B | 22 | no signal | miss (not scored: < 100 per group) |

### Scoring against the pre-registered criteria

| Criterion | Requirement | Result | Verdict |
|---|---|---|---|
| 1. Specificity | ≤ 1 of 5 permuted datasets called "signal" | 0 of 5 | **pass** |
| 2. Sensitivity | every true-label dataset with ≥ 100 per group called "signal" | 2 of 2 (D06, D07); also 2 of 3 smaller ones (D02, D04; not D10 at 22 per group) | **pass** |
| 3. Direction | correct case group in ≥ 4 of 5 true-label datasets, never wrong | 3 correct, 1 undetermined, 1 no signal; 0 wrong | **fail** (3 < 4) |
| 4. Atlas | CRC → CRC or adenoma; IBD → CD or UC | D06 → CRC (S = 0.36, q = 0.010); D04 and D07 → none (best CDI q = 0.088; CD q = 0.13) | **partial fail** (CRC matched; IBD not matched) |
| 5. Literature | concordance ≥ 0.7 for each true-label dataset with a signal | D06 CRC 1.00 (5/5); D02 ESRD 1.00 (3/3); D04 no expected genus reported; D07 0.00 (0/1: *Blautia* higher in IBD) | **fail** (D07; D04 not evaluable) |

The permuted CRC dataset D03 had a nominal atlas match to CRC (S = 0.18, q = 0.040) although its
omnibus test showed no signal (p = 0.58). Its label permutation is within study, so study-level
differences in profiling and population persist, and the atlas comparison projects the whole flow;
a match without a signal is not a finding, and the report should say so (now in the narrative).

### What the failures say

* **No false positives, no wrong directions.** Every miss was conservative: an "undetermined" call or
  no call. The engine did not invent a signal in five permuted datasets, one of them with 1,080
  samples.
* **IBD direction (D07, cMD3).** The oral and facultative-anaerobe part of the rule pointed to the
  correct group (B); the butyrate-producer part did not, because Lachnospiraceae and Ruminococcaceae
  as whole families were higher in the IBD group, and *Blautia* (a Lachnospiraceae genus expected to
  fall in IBD) rose. Pooling CD and UC across studies of very different severity dilutes the
  butyrate-producer depletion that is clearest in active CD; the two-part rule was stricter than the
  data. The rule stays as registered; the miss stands.
* **IBD literature (D04, Franzosa).** TreeBH selected four near-empty environmental phyla (CLD3,
  Elusimicrobiota, Tectomicrobia, UBA6266) instead of the expected genera. Two engineering defects
  caused this (fixed afterwards, METHODS §12 row 18): branches carried by almost no sample were
  tested, and inputs written with GTDB r207 names gave pseudo-tips r207 phylum names next to the
  r226 names of the same clades, which split phyla in the taxon hierarchy.
* **IBD atlas.** Neither IBD dataset matched CD or UC with q ≤ 0.05 (best CD S = 0.10). The
  discovery-half atlas had no CD or UC branch that survived BH before the fixes (CD: 293 branches but
  0 TreeBH taxa; UC: 0 branches), so the IBD atlas entries were weak references.
* **Small cohort (D10, 22 per group).** No signal; expected at this size and not scored.

### Effect of the fixes on the discovery atlas (same data, same seed)

| Contrast | Samples | Branches tested, after | Branches with $q\le0.05$, before → after | TreeBH taxa, before → after → final | Rank-test branches with $q\le0.05$ (final) |
|---|---|---|---|---|---|
| CRC | 796 | 3,142 | 569 → 543 | 77 → 63 → 124 | 1,105 |
| CD | 327 | 2,341 | 293 → 492 | 0 → 16 → 62 | 1,241 |
| UC | 244 | 2,564 | 0 → 202 | 0 → 0 → 0 | 508 |
| T2D | 384 | 2,634 | 143 → 387 | 0 → 0 → 20 | 424 |
| CDI | 161 | 2,682 | 74 → 234 | 0 → 0 → 8 | 505 |
| PD | 595 | 3,165 | 0 → 0 | 0 → 0 → 0 | 14 |
| adenoma | 213 | 2,331 | 0 → 0 | 0 → 0 → 0 | 0 |
| HIV | 148 | 3,018 | 0 → 0 | 0 → 0 → 0 | 0 |

Omnibus p-values, flows and dispersion ratios are unchanged (the filter changes only which branches
are tested). The filter leaves about a quarter to a third of the 9,998 branches in the tested family
and recovers branch-level findings for CD, UC, T2D and CDI that the near-empty branches had masked.
"Final" is the engine after row 19 (untested hypotheses leave their TreeBH family), which raises the
TreeBH counts because families are no longer padded with untested members; the final atlas is
`runs/atlas_discovery_v2.0_final` (round 2 was compared with the build before row 19, whose flows
are identical).

Round 1 cannot be re-scored blindly after these fixes, so it stands as recorded. Round 2 tests the
fixed engine on new sources.

## Round 2 (fixed engine, new sources)

### Key

| Code | Source | Labels | Case group | Per group | Call | Correct? |
|---|---|---|---|---|---|---|
| R01 | Kim 2020 CRC (16S, genera) | permuted | – | 36 | no signal | yes |
| R02 | Erawijantari 2020 gastrectomy | true | A | 42 | no signal (omnibus p = 0.022; 54 branches q ≤ 0.05) | **miss** |
| R03 | Kim 2020 CRC (16S, genera) | true | B | 36 | no signal (p = 0.70) | miss (not scored: < 100 per group) |
| R04 | Erawijantari 2020 gastrectomy | permuted | – | 42 | no signal; atlas "match" CD (S = 0.21, q = 0.040) | yes (signal); spurious atlas match |
| R05 | Mars 2020 IBS | permuted | – | 22 | no signal | yes |
| R06 | Mars 2020 IBS | true | A | 22 | no signal | not scored |

### Scoring against the pre-registered criteria

| Criterion | Requirement | Result | Verdict |
|---|---|---|---|
| 1. Specificity | ≤ 1 of 3 permuted datasets called "signal" | 0 of 3 | **pass** |
| 2. Sensitivity | the gastrectomy true-label dataset called "signal" | omnibus p = 0.022 > 0.01 (Simes global mean-shift p = 0.0004; 54 branches and 15 taxa significant) | **fail** |
| 3. Direction | correct case group for every signal-present CRC or gastrectomy dataset | no signal-present dataset | not evaluable |
| 4. Atlas | a signal-present CRC dataset matches CRC or adenoma | no signal-present CRC dataset; the permuted R04 had a spurious CD match (q = 0.040) | not evaluable; spurious match noted |
| 5. Literature | concordance ≥ 0.7 for each signal-present CRC or gastrectomy dataset | not required (no signal); descriptively, the one expected genus among the significant branches of R02, *Eggerthella*, was lower after gastrectomy as published (1/1) | not evaluable |
| 6. Dispersion check | gastrectomy case/control ratio below 1 | 0.90 | as expected |

### What round 2 says (inspected after unblinding)

The gastrectomy dataset shows three things a user would find strange, and they explain the miss.

1. **Mean shifts miss consistent shifts in typical samples.** The source study reports more oral
   genera after gastrectomy using rank-based tests. In R02 the per-sample medians agree
   (*Streptococcus* 1.07 % vs 0.30 %, Mann–Whitney p = 0.006; *Veillonella* 0.67 % vs 0.28 %,
   p = 0.044), but the group *means* barely differ (*Streptococcus* 2.55 % vs 1.98 %; *Veillonella*
   1.20 % vs 1.37 %, the opposite sign), because a few control samples carry very large amounts. The
   transport flow is a difference of means by construction, so its branch tests ($t=0.65$ and
   $-0.18$) cannot see these shifts. The expected decreases with a clear mean change were seen
   (*Blautia* $t=-3.66$, $q=0.053$; *Eggerthella* $t=-3.14$, $q=0.041$; *Bifidobacterium*
   $t=-2.06$).
2. **A technical signal reached TreeBH.** TreeBH selected Deinococcota down to *Thermus aquaticus*,
   present in 98 % of controls but 43 % of gastrectomy samples at a mean abundance near 0.001 %. A
   thermophile at trace abundance whose *presence* differs between groups is the signature of a
   processing batch or reagent contamination, not of gut biology (the controls of this study were
   shared with a larger cohort). The studentised test is right that the difference is real; the
   report must say that it is probably technical.
3. **Atlas similarity without a signal.** The permuted R04 matched Crohn's disease at q = 0.040 with
   an omnibus p of 0.51, as the permuted D03 matched CRC in round 1. The calibrated share tests
   alignment, not the existence of a difference; a match without an omnibus signal must not be
   reported as a finding.

Changes made after round 2 (not validated by it; METHODS §12 rows 20–21; row 19 was already in the round-2 engine): a stratified rank test
(van Elteren) is reported beside every branch and module test as a typical-sample consistency check;
a "possible technical signal" flag marks significant lineages that are rare and differ mainly in
presence; and the atlas comparison states when there is no omnibus signal.

### Post-hoc re-analysis of R02 with the new checks (unblinded; not a validation)

The gastrectomy dataset was re-run with the engine that includes rows 20–21. The flow, the omnibus
test and the branch tests are unchanged (omnibus p = 0.022; 54 branches at q ≤ 0.05). What the new
output adds, with signs given for gastrectomy relative to control:

| Lineage | Mean test (flow) | Typical-sample test (van Elteren) | Source study |
|---|---|---|---|
| Oral upper-GI module | $t=0.13$, p = 0.91 | $Z=2.52$, **p = 0.012** | oral genera higher |
| *Streptococcus* | $t=0.65$, q = 0.88 | $Z=2.76$, p = 0.0045 (q = 0.14) | higher |
| *Veillonella* | $t=-0.18$, q = 0.99 | $Z=2.11$, p = 0.036 (q = 0.29) | higher |
| *Prevotella* | $t=2.14$, q = 0.38 | $Z=2.56$, p = 0.009 (q = 0.17) | higher (oral species) |
| *Lactobacillus* | $t=1.91$, q = 0.39 | $Z=2.32$, p = 0.019 (q = 0.23) | higher |
| *Bifidobacterium* | $t=-2.06$, q = 0.15 | $Z=-2.08$, p = 0.038 (q = 0.30) | lower |
| *Blautia* | $t=-3.66$, q = 0.053 | $Z=-4.73$, **q = 0.031** | lower |
| *Eggerthella* | $t=-3.14$, **q = 0.041** | $Z=-4.98$, **q = 0.031** | lower |

Over all 14 pre-registered gastrectomy lineages that exist as clades in the run (*Coprobacillus* is a
single species here), the rank test points the published way for 12, 11 of them with unadjusted
p < 0.05 (*Ligilactobacillus*, *Limosilactobacillus*, *Enterobacter* and Bacilli besides the table);
the two that point the other way, *Enterococcus* and *Atopobium*, are far from significant (p = 0.29
and 0.45), and *Escherichia* points the published way without significance (p = 0.23). The mean
test reaches p < 0.05 for five of the 14 (*Prevotella*, *Lactobacillus*, *Bifidobacterium*, *Blautia*,
*Eggerthella*), none of them oral upper-GI genera. The rank test thus recovers the oral shift that the
mean test could not see. Across the tree the rank test finds 267 branches at
q ≤ 0.05 against 54 for the mean test. The report now flags *Thermus aquaticus*, the family SP197
and ten further rare lineages as possible technical signals and leaves them out of the list of
typical-sample shifts. Because these checks were designed after seeing R02, this table shows what
they do, not that they are validated; a further blinded round would be needed for that.

## Round 3 (engine with the co-primary rule, rank check, calibrated flag; new 16S sources)

### Key

| Code | Source | Labels | Case group | Per group | Call | Correct? |
|---|---|---|---|---|---|---|
| T01 | Kang 2018 autism | permuted | – | 21 | no signal | yes |
| T02 | Jacobs 2016 IBD vs relatives (family strata) | true | A | 33 | signal; IBD rule undetermined | signal yes; direction miss |
| T03 | Kang 2018 autism | true | A | 21 | no signal (combined p = 0.060) | not scored |
| T04 | Sinha 2016 CRC (hospital strata) | permuted | – | 42 | no signal | yes |
| T05 | Sinha 2016 CRC | true | B | 42 | no signal (combined p = 0.054) | miss (lenient criterion) |
| T06 | Jacobs 2016 IBD | permuted | – | 33 | no signal | yes |

### Scoring

| # | Criterion | Strictness | Result | Verdict |
|---|---|---|---|---|
| 1 | Specificity | strict (0 of 3) | 0 of 3 | **pass** |
| 2 | No atlas match without a signal | strict | none of the permuted datasets reported (raw best q 0.14–1.0) | **pass** |
| 3 | No technical flag under the null | strict | 0 flagged lineages in the permuted datasets | **pass** |
| 4 | Sensitivity | lenient (≥ 1 of 2) | Jacobs IBD called; Sinha CRC missed narrowly (combined p = 0.054) | **pass** |
| 5 | Direction | strict on errors | Jacobs: IBD rule undetermined (Enterobacteriaceae into IBD as expected, but *Mediterraneibacter* higher in relatives); no wrong call | **pass** (one miss) |
| 6 | Literature | moderate (≥ 0.7) | Jacobs: 1 of 2 evaluable lineages concordant (Enterobacteriaceae yes, *Mediterraneibacter* no) | **fail** |

### Reading

* The strict, safety-relevant criteria (no false signal, no spurious atlas finding, no false technical
  flag) all passed, now over 11 permuted datasets in rounds 1–3 for the signal and over 3 for the new
  rules.
* In the CRC dataset that was missed, every published direction was reproduced: the *Fusobacterium*
  lineage was selected by TreeBH (higher in cancer, p = 0.0046), and Clostridia and Lachnospiraceae
  were lower (mean p = 0.008 and 0.025; rank p = 0.022 and 0.015); only the omnibus decision fell just
  short. With 42 pyrosequenced samples per group this is a power limit, not a wrong answer.
* In the family-stratified IBD dataset, *Mediterraneibacter* was higher in the unaffected relatives.
  The source study reports that the IBD-associated community type also occurs in healthy relatives,
  so a within-family contrast is expected to dilute it; the miss is reported, not explained away.
* Across the three rounds: 0 of 11 permuted datasets produced a signal; 5 of 11 true-label datasets
  did (both with ≥ 100 per group, and 3 of the 9 smaller ones); no case group was ever called wrongly.

## Re-scoring at the single significance level of 2.1 (α = 0.05)

The blinded rounds used a stricter, pre-specified detection rule ($p\le0.01$; round 3 on the combined
p). Version 2.1 uses one level, $\alpha=0.05$, for every decision (METHODS §4.6). The omnibus tests
and the decision rule are unchanged in 2.1, so the recorded p-values (`calls_input.tsv` of each
round) can be re-scored without re-running anything:

| Dataset | Labels | Rule of the round | p | Call at 0.01 | Call at 0.05 |
|---|---|---|---|---|---|
| D01, D03, D05, D08, D09 | permuted | mean omnibus | 0.24, 0.58, 0.40, 0.074, 0.66 | no signal | no signal |
| R01, R04, R05 | permuted | mean omnibus | 0.88, 0.51, 0.46 | no signal | no signal |
| T01, T04, T06 | permuted | combined | 1.0, 1.0, 1.0 | no signal | no signal |
| D02, D04, D06, D07 | true | mean omnibus | 0.0019, 0.0001, 0.0001, 0.0004 | signal | signal |
| D10 (22 per group) | true | mean omnibus | 0.23 | no signal | no signal |
| R02 gastrectomy (42 per group) | true | mean omnibus | 0.022 | **no signal** | **signal** |
| R03 (36 per group), R06 (22 per group) | true | mean omnibus | 0.70, 0.42 | no signal | no signal |
| T02 IBD families | true | combined | 0.0002 | signal | signal |
| T03 autism (21 per group), T05 Sinha CRC (42 per group) | true | combined | 0.060, 0.054 | no signal | no signal |

At either level none of the 11 permuted datasets gave a signal. Because a correct permutation test
rejects a permuted dataset with probability about α, this result checks the implementation rather
than demonstrating specificity in hard cases: with 0 of 11 the one-sided 95% upper bound of the
false-signal rate is 24%. Specificity under batch effects that are not removed by permutation is
studied separately (semi-synthetic batches, `PAPER_ANALYSES_v2.1.md`). At 0.05
the gastrectomy dataset of round 2 is detected by the mean omnibus alone; the two round-3 datasets of
about 20 and 40 per group remain just above the threshold.
