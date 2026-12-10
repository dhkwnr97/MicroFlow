# MicroFlow v2 atlas — pre-registration

Status: **LOCKED** on 2026-11-30 (`LOCK.md` holds the hashes of this file, the split, the methods and
the code, and what is run at release and what is deferred).

## 1. Data already seen (declaration)

| What | When | What was seen |
|---|---|---|
| cMD3 CRC, 7 studies (v1 analyses) | before 2026-11 | per-edge CRC flows, LOSO AUROC 0.78, PERMANOVA partial R² 0.011 |
| v1 IBD and CRC analyses | before 2026-11 | flows and top clades |
| Metalog, all studies, 8 diseases, exploratory smoke runs (B = 999 and B = 9,999) | 2026-11-29/30 | per-disease KR norms and edge counts; module influx: periodontal module up in CRC (p ≈ 10⁻⁴), upper-GI module up in CD, UC and CDI, neither in PD; calibrated coherence p: CRC 0.005, PD 0.015, adenoma 0.035, others > 0.1; Lorenz $C_{0.1}$ lower-tailed; nosology distances; KR-median shared fraction 0.13 |

Consequences: the validation half overlaps the studies seen in the exploratory runs, so validation
results are **replications on held-out studies of patterns already glimpsed in pooled data**, not
independent confirmation. H-3 was revised (coherence instead of $C_\tau$) after the exploratory look
(METHODS §12, row 1). Both facts are reported in the paper.

## 2. Split

* Rule and code: `scripts/analysis/20_prereg_split.py` (METHODS §12 row 17), seed 20261129,
  2,000 candidate continent-stratified splits, the best-balanced one kept.
* Table: `prereg_split.tsv`; summary and SHA-256: `prereg_split.json`
  (sha256 35754b20df30a5e853abf52e4c0eb6bdd4bf955b1cfd1f9d901a2963bfe5b4ad).
* Roles: CRC, PD, CDI, CD, UC, adenoma, T2D split into discovery/validation; HIV discovery only
  (exploratory); diseases with fewer than 3 eligible studies descriptive only.

## 3. Hypotheses and decision rules

As in PRD §6.2, with the H-3 revision:

| ID | Hypothesis | Test | Pass |
|---|---|---|---|
| H-1 | Two oral modules behave differently: periodontal influx CRC-specific; upper-GI influx in low-load / IBD-type diseases and sensitive to load and PPI adjustment | module $t$ tests (studentised permutation) per disease; ratio $\rho_M=\Phi^{\mathrm{adj}}/\Phi$ with study-bootstrap CI | (a) periodontal significant in CRC (q ≤ 0.05) and not significant in ≥ ⌈D/2⌉ non-CRC diseases; (b) CI of $\rho_{\mathrm{perio}}-\rho_{\mathrm{up}}$ above 0 |
| H-2 | Depth profiles differ between diseases (CD/UC deeper than CRC) | energy distance between depth profiles, study permutation | between-disease > within-disease between-study variation (p < 0.01), predicted direction |
| H-3 (revised) | The shared flow and its oral part are phylogenetically coherent | design-calibrated coherence test (METHODS §7) per disease and for $g$ (labels permuted jointly in all contrasts, $g$ re-estimated per replicate) | one-sided p < 0.05 in the validation half, retained under the branch-length shuffle, and in ≥ 80% of leave-one-study-out folds |
| H-4–H-6 | as PRD §6.2 | as PRD | as PRD |

## 4. Analysis parameters

`params.toml`: B = 9,999 (edges, modules, omnibus), 999 (N2), 199 × 199 (calibrated coherence),
q = 0.05 (BH edges, TreeBH taxa), u = ⌈D/2⌉ (partial conjunction), τ = 0.1, seed 20261129; modules
= `concepts/design.py::DEFAULT_MODULES` (to be copied to `oral_modules_v1.tsv` with GTDB r226 names
and sources at lock); covariates: none (primary), age/sex/BMI/log reads (S6), + ATC drugs (S8),
+ predicted load (S7, sensitivity only).

## 5. Code

Statistics as in `docs/v2/METHODS.md` after the independent review (2026-11-30). The commit SHA
of the locked code goes into `CODE_SHA.txt`.
