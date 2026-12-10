# MicroFlow v2 — final logic review (2026-11-30)

This review checks the released engine on three levels: whether each mathematical and statistical
claim is correct, whether the algorithm runs the steps in a valid order, and whether the outputs
carry the biological meaning the report gives them. It closes with the limitations that remain.
Every check names the test or record that supports it; "argument" marks a check that rests on a
proof sketch in `METHODS.md` rather than on a numerical test.

## 1. Mathematics and statistics

| # | Claim (METHODS section) | How it was checked | Result |
|---|---|---|---|
| 1 | $W_1(x,y)=\sum_e b_e\lvert(A(x-y))_e\rvert$ equals the optimal-transport cost on the tree, i.e. unnormalised weighted UniFrac (§1) | `test_kr_norm_equals_wasserstein_lp`: the closed form against a linear programme solved by SciPy on random trees | equal to solver tolerance |
| 2 | The flow $f=A\delta$ conserves mass: flows of sibling subtrees under the root sum to zero (§1) | engine unit tests; two-domain root case | exact |
| 3 | Without covariates the pooled within-stratum estimator is the Cochran–Mantel–Haenszel-weighted mean of per-stratum differences (§2) | `test_contrast` closed-form identity | exact |
| 4 | With covariates, the pooled estimator and its HC3 standard error equal ordinary least squares with stratum-specific intercepts and covariate slopes (§2–3) | `test_pooled_hc3_matches_statsmodels_full_model`: every edge against `statsmodels` OLS with `cov_type="HC3"` | equal to $10^{-8}$ (relative) |
| 5 | The vectorised studentised Freedman–Lane statistic equals a brute-force refit for every permutation (§4.1) | `test_studentised_freedman_lane_matches_brute_force_refit` | equal to $10^{-15}$ |
| 6 | Studentised edge tests keep their level with covariates and with unequal group dispersion (§4.1) | `test_studentised_permutation_calibrated_with_covariates_and_unequal_dispersion` and the independent review (§13) | type I error 0.044–0.062 at nominal 0.05 (variance ratio 4, 1:2 imbalance, up to 8 covariates per stratum) |
| 7 | The KR-norm omnibus test is exact without covariates and approximately exact with them (Huh–Jhun rotation) (§4.2) | `test_omnibus_calibrated_with_covariates_huh_jhun` | calibrated (0.03–0.07 at 0.05) |
| 8 | BH and BY $q$-values are standard (§4.4) | `test_bh_by_match_statsmodels` (property test, 40 random inputs) | identical |
| 9 | TreeBH follows Bogomolov et al. (2021), and untested (filtered) hypotheses leave their families (§4.4) | `test_treebh_matches_manual_two_level`, `test_treebh_ignores_untested_hypotheses` | identical to hand computation and to the tree without the filtered nodes |
| 10 | Partial conjunction p-values (Benjamini & Heller 2008, Bonferroni form, directional) (§6) | `test_partial_conjunction_bruteforce` | identical |
| 11 | GPD tail p-values (Knijnenburg et al. 2009) recover known tails; the fit is used only for $\ge100$ exceedances and is rejected by a KS check (§4.3) | `test_gpd_pwm_recovers_parameters_and_tail`, `test_gpd_tail_pvalue_against_known_distribution` | recovered; conservative fallback for $\xi<0$ |
| 12 | Independent filtering keeps the permutation tests exact (§4.4) | argument: a branch's prevalence over all analysed samples does not depend on the labels and is invariant under within-stratum permutation, so the tested family is fixed given the label-free data; untested hypotheses form whole subtrees because prevalence never increases down the tree | valid |
| 13 | The design-calibrated coherence test is exact under the global null (§7) | argument + implementation: labels are permuted within strata, the flow is re-estimated and the abundance-prevalence strata are rebuilt in every replicate (Manly permutation of the whole procedure) | exact by construction |
| 14 | The nosology Gram matrix is positive semi-definite, so the PCoA is a Euclidean embedding (§8) | `test_pcoa_gram_is_psd_for_random_flows` | PSD |
| 15 | The atlas share $S=1-\min_{\lambda\ge0}\lVert f_u-\lambda f_d\rVert_{\mathrm{KR}}/\lVert f_u\rVert_{\mathrm{KR}}$ lies in $[0,1]$, is 1 for a flow compared with itself and 0 for an opposite flow; its permutation p-value is exact conditional on the atlas (§9) | `test_self_comparison_is_exact`, `test_projection_share_bounds_and_sign`, `test_null_is_calibrated_and_detects_alignment` | as claimed |
| 16 | The van Elteren statistic, its null variance and its permutation p-value are correct (§4.4a) | `test_van_elteren_single_stratum_matches_mann_whitney` (one stratum: $Z$ equals the Mann–Whitney normal score to $10^{-10}$, p equals the exact Mann–Whitney p within Monte Carlo error); `test_van_elteren_two_strata_formula_and_calibration` (closed form; level 0.05 over 300 null datasets with strata of different location) | as claimed |
| 17 | The technical-signal flag and the taxon stem edge are computed as documented (§4.4b) | `test_technical_flag_and_stem_edges` | as documented (descriptive, not a test) |
| 18 | (2.1) The studentised stratified rank statistic equals the Brunner–Munzel statistic for one stratum and the stratified closed form for several; it keeps its level under unequal spread (§4.4a) | `test_rank_single_stratum_matches_brunner_munzel_and_mann_whitney`, `test_rank_two_strata_closed_form_and_calibration`, `test_rank_studentised_valid_under_unequal_spread` | equal to SciPy to $10^{-8}$; 0.055 at nominal 0.05 (van Elteren: 0.160) |
| 19 | (2.1) Continuous covariates as within-stratum quantile cells keep the rank test exact under exchangeability (§4.4a) | argument: the cells are built from the covariate alone and permutations stay within cells; `test_rank_strata_cross_categorical_and_bin_continuous` | exact by construction; the adjustment itself is approximate |
| 20 | (2.1) The atlas comparison holds its level under the global null on real data (§10) | `scripts/validation/atlas_null_calibration.py`, 600 replicates | 0.045 (95% CI 0.030–0.065) |

All 173 tests pass (`pytest -q -m "not data"`), and the 2 data tests pass on the real GTDB r226 reference. Two rounds of independent statistical review
found 2 critical, 5 major and 9 minor issues; all were fixed and are listed in METHODS §12–13.

## 2. Algorithm and logic flow

```mermaid
flowchart TD
  A[Read and validate profiles and sample sheet] --> B[Place features on GTDB r226; pseudo-tips take reference names]
  B --> C[Prune tree; renormalise each sample to its placed mass; report the placed fraction]
  C --> D[Per contrast: residualise the predictor within strata, with the mixed missing-covariate rule]
  D --> E[Estimate the flow on every branch: exact, mass conserving]
  E --> F[Studentised Freedman-Lane permutations, B = 9,999; KR omnibus; GPD tail where needed]
  F --> G[Label-blind prevalence filter decides which branches are tested]
  G --> H[BH and BY on branches; Simes nodes and TreeBH on taxa; Simes global mean-shift test]
  G --> R[Van Elteren rank check per branch and module; technical-signal flags]
  R --> M
  E --> I[Architecture: coherence, concentration, depth profile, oral modules]
  I --> J[Design-calibrated coherence and N2 nulls]
  E --> K[Dispersion diagnostic; cross-fitted KR]
  H --> L[Across contrasts: KR-median consensus, sign-concordant core, partial conjunction]
  J --> L
  L --> M[Run folder, report, manifest]
  M --> N[Optional atlas comparison: calibrated projection on a common tree]
```

Points checked in the order of execution:

* **Placement before testing.** All features are placed and the tree is pruned before any statistic
  is computed, so the tested family does not depend on the labels. Each sample is renormalised to
  its own placed mass, the placed fraction is reported, and samples with less than half of their
  mass placed are left out (`min_placed_fraction`), whatever their group.
* **Estimation is separate from inference.** The flow is computed once, in closed form; the
  permutation loop only re-studentises. The p-values therefore refer to exactly the reported
  estimate.
* **The filter comes after the permutations but uses no label.** Its position in the code does not
  matter for validity because it depends only on the pooled data (item 12).
* **Multiplicity is applied once per family.** Branches (BH/BY), taxa (TreeBH), modules (two
  pre-specified tests with their own p-values, outside the branch FDR) and contrasts (partial conjunction) are
  separate families with separate claims; no p-value is reused across families without its own
  correction.
* **Consensus only over comparable contrasts.** Binary and paired contrasts share a scale (difference
  in relative mass); continuous contrasts (per unit of the predictor) are excluded from the consensus
  and listed as such.
* **Atlas comparison is a separate, calibrated question.** It uses the user's flow and a null built
  by permuting the user's labels, so a large $S$ for an uninformative design is not reported as a
  match.

## 3. Biological and bioinformatic meaning

| Output | What it means | What it does not mean |
|---|---|---|
| Flow $f_e$ on a branch | the within-study difference in the share of the community carried by the lineage below the branch | absolute growth, cell counts, or causation; with compositional data a gain is always a loss elsewhere |
| A strong deep branch (phylum, class) | a broad rebalancing of the community, e.g. Bacillota against Bacteroidota | that every member of the clade changed |
| TreeBH-selected taxon | the taxon contains at least one branch with a non-zero mean change, at controlled selective FDR | that the taxon changes as a whole (read its net change and the top clades) |
| Coherence above the design null | related lineages move together more than the design's own noise would produce: a shared trait or niche is a plausible reading | which trait; the test is about structure, not mechanism |
| Oral modules | upper-GI (*Streptococcus*, *Veillonella*, *Actinomyces*, *Rothia*, *Haemophilus*) and periodontal (*Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*) mass, tested separately | an oral origin of the reads (MetaPhlAn profiles cannot show this) |
| Dispersion ratio | whether one group's profiles are more spread out (heterogeneous) than the other's | a location difference; a large ratio is a reason to read branch-level mean tests with caution |
| Rank check $Z$ | whether a typical case sample carries more of the lineage than a typical control of the same study | how much mass moved (that is the flow); with covariates it is not computed |
| Possible technical signal | a rare lineage that differs mainly in presence between groups | proof of contamination; rare biology (for example oral taxa reaching the colon) can look the same |
| Atlas share $S$ | how much of the user's shift points in a disease's direction, calibrated | a diagnosis; a match without an omnibus signal is not evidence |

Biological sanity checks on real data (discovery half of the Metalog atlas, after the fixes):

* The periodontal module rose in colorectal cancer ($t=3.95$, $p=10^{-4}$, 796 samples, 7 studies)
  and also in Crohn's disease ($t=3.08$), not in Parkinson's disease ($t=-1.07$).
* The upper-GI module rose in Crohn's disease ($t=4.12$), ulcerative colitis ($2.86$),
  *C. difficile* infection ($2.92$) and HIV ($3.21$), but not significantly in colorectal cancer
  ($1.56$, $p=0.11$). The rank check agrees: periodontal module $Z=16.3$ in colorectal cancer,
  upper-GI module $Z=6.0$ in Crohn's disease and $5.0$ in ulcerative colitis, and upper-GI $Z=1.48$
  ($p=0.14$) in colorectal cancer. The two oral signals behave differently across diseases, which
  supports keeping them separate.
* Blinded round 1: in colorectal cancer the five pre-registered periodontal genera were all
  TreeBH-selected and all higher in cancer (concordance 5/5); in ESRD, 3/3 reported genera moved as
  published. No permuted dataset produced a signal (0/5).
* Blinded round 3 (three new 16S sources, final engine): all strict criteria passed (no false signal,
  no atlas match or technical flag without a signal, in 3 permuted datasets); the IBD family cohort was
  detected; a CRC cohort of 42 per group was missed narrowly with every published direction
  reproduced; literature concordance for IBD was 1 of 2. Over rounds 1–3: 0 of 11 permuted datasets
  gave a signal and no case group was called wrongly.
* Blinded round 2 (three new sources, fixed engine): no permuted dataset produced a signal (0/3), but
  the gastrectomy dataset was missed (omnibus p = 0.022). Inspection showed why: the published oral
  shift (*Streptococcus*, *Veillonella*) is a shift of typical samples that leaves the means almost
  unchanged, and a trace thermophile (*Thermus aquaticus*, 98 % vs 43 % presence at 0.001 %) reached
  TreeBH. With the rank check and the technical flag added afterwards, the oral upper-GI module is
  higher after gastrectomy in typical samples (p = 0.012), 12 of the 14 pre-registered lineages point
  the published way (11 with unadjusted p < 0.05; the two exceptions are far from significant), and
  the thermophile is flagged (post hoc; `validation/BLIND_RESULTS.md`).

## 4. Limitations that remain

1. **Mean tests under extreme heterogeneity.** With a 40-fold variance difference in small, skewed,
   unbalanced groups, branch-level mean tests are optimistic (type I error 0.10–0.15; Simes global
   test 0.17–0.38). The dispersion diagnostic flags designs at risk (ratio > 2 or < 0.5).
2. **Dependence assumptions.** Simes node p-values and TreeBH assume PRDS; flat BY $q$-values are
   reported as the dependence-robust alternative.
3. **Tail estimates.** GPD p-values beyond the permutation resolution are estimates (accepted only
   after a goodness-of-fit check); rankings below $1/(B+1)$ should not be over-read.
4. **Resolution of placement.** A feature known only to genus sits on a zero-length pseudo-tip at the
   genus MRCA: it contributes to branches above the genus and to none inside it. Amplicon data are
   therefore analysed at the resolution they have.
5. **Compositionality and load.** Flows are differences in relative mass. A change in total microbial
   load (for example after antibiotics or bowel preparation) appears as redistribution.
6. **Atlas.** Version 2.1 ships the atlas built from all eligible Metalog studies (exploratory label;
   the discovery-half atlas remains the record of the pre-specified analysis). HIV rests on 3 studies
   and shows no overall difference (the comparison warns). Several public datasets
   (cMD3, HMP2, Franzosa) share raw samples with Metalog, so agreement with them tests robustness to
   profiler and taxonomy, not replication. On the held-out half, the internally pre-specified H-1(a) was reproduced
   and per-disease coherence (H-3) held in 5 of 7 diseases; H-1(b), H-2, the remaining parts of H-3
   and H-4–H-6 are deferred to the manuscript (`prereg/LOCK.md`, `prereg/CONFIRMATORY_RESULTS.md`).
7. **Pooled IBD.** CD and UC differ; pooling them, as in blinded dataset D07, weakens the
   butyrate-producer signal that the round-1 direction rule required.
8. **Rank check and continuous covariates (changed in 2.1).** Continuous covariates now enter the
   rank check as within-study tertiles (median splits for several), so the rank check and the rank
   omnibus are computed; the adjustment is approximate (residual variation within a group is not
   removed), and cells without two cases and two controls drop out (the rank test is not used when
   fewer than half of the samples remain).
9. **Technical flag.** The flag is descriptive. Its Fisher/BH step keeps random splits of real
   profiles from being flagged (0 and 0.005 flagged branches per split), but rare biology that
   differs in presence (for example oral taxa reaching the colon) can still be flagged; the report
   asks the user to check processing, not to discard the lineage.
10. **Power of small amplicon studies.** Round 3 missed a colorectal-cancer dataset of 42
    pyrosequenced samples per group (combined p = 0.054) although every published direction was
    reproduced; below about 50 samples per group a "no overall difference" verdict should be read as
    "not shown", not as "absent". Since 2.1 the report gives effect sizes with intervals and the
    minimum detectable effect of the design.
11. **Batches inside a study (2.1 note).** Permutation within studies removes between-study
    differences, but a processing batch confounded with the groups inside a study is a real difference
    in the data and is reported as one; only trace contaminants are flagged. Semi-synthetic analysis
    (`validation/PAPER_ANALYSES_v2.1.md`): 0/30 false signals with study-confounded labels inside
    strata (29/30 when studies are pooled), a trace contaminant flagged in 30/30 replicates.
12. **Claims.** The periodontal module is a recurrent signal (CRC, CD, PD), not a CRC-specific one; the
    held-out analysis is internally pre-specified, not externally registered.
