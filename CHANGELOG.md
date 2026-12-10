# Changelog

## 2.0.0 (2026-11-30)

First public release of MicroFlow version 2, a rewrite of version 1 (which remains on the `main`
branch). The distribution is called `microflow-bio` on PyPI because `microflow` is taken by an
unrelated project; the import name and the command stay `microflow`.

### Analysis

* Exact tree-Wasserstein (weighted UniFrac) flows on the GTDB r226 tree, estimated within studies
  (Cochran–Mantel–Haenszel weights) with optional covariates.
* Studentised Freedman–Lane permutation tests with HC3 standard errors for every branch and module;
  KR-norm omnibus test (Huh–Jhun rotation with covariates); generalised Pareto tails.
* Typical-sample consistency check: van Elteren stratified rank tests for every branch and module,
  with categorical covariates as strata; a rank omnibus test; the overall decision is the
  Bonferroni combination of the mean and rank omnibus tests.
* Label-blind prevalence filter (5 %), BH and BY over branches, TreeBH over the GTDB ranks with
  untested hypotheses removed from their families, Simes global mean-shift test.
* Phylogenetic architecture: coherence with a design-calibrated null, concentration, depth profile,
  two pre-specified oral modules.
* Several contrasts: Kantorovich–Rubinstein-median consensus, sign-concordant core, partial
  conjunction.
* Diagnostics: dispersion ratio, placement resolution (species / genus / higher), a BH-calibrated
  "possible technical signal" flag for rare lineages that differ mainly in presence.
* Reference atlas of eight diseases from public Metalog metagenomes, with calibrated comparison
  (`microflow atlas compare --profiles ...`) that reports how many studies each entry rests on and
  refuses to interpret a similarity when there is no overall difference.

### Usability

* `microflow setup` downloads the public reference once; `inspect`, `wizard`, `analyze`, `report`,
  `explain`, `bundle`, `serve` (MCP), `atlas compare|build`.
* Readers for MetaPhlAn 2/3/4 (including 4.3), curatedMetagenomicData, mOTUs 3, GMrepo, GTDB-lineage
  tables of any release from r207, genus-level amplicon tables and plain species lists.
* Self-contained HTML report in plain language.

### Validation

* 175 tests (173 without reference data), including agreement with statsmodels (OLS with HC3, BH, BY), exact Mann–Whitney,
  linear-programming optimal transport and brute-force refits.
* Two rounds of independent statistical review; three rounds of blinded end-to-end validation on
  public data (`docs/v2/validation/`).
