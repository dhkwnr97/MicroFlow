# Changelog

## 2.2.0 (2026-12-22)

* Added genus and module assignment bounds for unresolved placements.
* Added the within-sample periodontal minus upper-GI contrast with HC3 uncertainty.
* Added optional study prediction with fixed half shrinkage and raw versus half
  leave-one-study-out errors. Existing inference and atlas scoring are unchanged.
* Added [study transfer validation](docs/v2/validation/TRANSFER_2_2.md).

## 2.1.1 (2026-12-11)

* `examples/toy_16s/`: the toy dataset as a 16S study (ASV table + SILVA 138 taxonomy) for
  `microflow convert`.
* `examples/check_examples.py` runs the three bundled examples and checks them, including against the
  reference outputs in `examples/expected/` (written by `scripts/validation/make_example_expected.py`).
* `microflow convert`: a genus whose NCBI → GTDB genome vote stops above genus rank (GTDB split the
  genus, e.g. *Roseburia*) is kept as the GTDB genus of the same name when there is one, instead of
  being placed at its family.

## 2.1.0 (2026-12-10)

### Statistics (docs/v2/METHODS.md §4.4a, §4.6, §4.7, §12 rows 23-27)

* Branch and module rank tests are now **studentised** (stratified Brunner–Munzel statistic with van
  Elteren weights, permutation p-values; normal approximation only for very large data). They test
  whether a typical case carries more of a lineage than a typical control (relative effect 1/2) and
  stay calibrated when the groups differ in spread (0.055 at nominal 0.05, where the unstudentised
  score gave 0.160). The relative effect is reported per branch and module. The rank omnibus and the
  co-primary decision rule are unchanged.
* Continuous covariates (age, BMI) no longer switch the rank test off: they enter as within-study
  quantile groups (tertiles; median splits when there are several).
* One significance level, `alpha` (default 0.05), for every decision; `fdr` defaults to it. The
  report, CLI, plots and atlas gating use it.
* Effect sizes with confidence intervals for every branch and module, significant or not, and the
  minimum detectable effect of the design (median over genera, discovery factor, sample-size
  scaling) in the summary and the report.
* The overall test is described everywhere as a test of any distributional difference.

### Inputs

* `microflow convert`: BIOM (JSON/HDF5), QIIME 2 `table.qza` + `taxonomy.qza`, ASV/OTU tables with
  SILVA, Greengenes, Greengenes2, RDP or DADA2 taxonomies, Kraken 2 reports, Bracken outputs and
  GTDB-Tk + CoverM MAG tables, with a per-feature conversion report.
* `microflow names list` / `microflow names check`: the GTDB r226 vocabulary, and a check that every
  name in a converted table exists.
* `llm_kit/`: four instruction files (context, harness, skill, loop) for converting other formats
  with ChatGPT, Claude or Gemini, verified by `microflow names check`.
* New extra `formats` (h5py).

### Atlas

* The reference atlas `atlas_all_v2.1` is built from all eligible Metalog studies (CRC 13 studies,
  PD 10, CDI 7, CD 5, UC 5, T2D 4, adenoma 4, HIV 3). The discovery-half atlas of 2.0 remains
  available (`MICROFLOW_ATLAS_URL`, `MICROFLOW_ATLAS_SHA256`, `MICROFLOW_ATLAS_NAME`).
* Calibration of `atlas compare` under the global null measured on held-out real data
  (docs/v2/validation/ATLAS_NULL_CALIBRATION.md).

### Distribution

* Published on PyPI as `microflow-bio` (`pip install microflow-bio`; the command is `microflow`). The
  repository is public; `main` holds the latest release and the 1.x line is kept on the `v1` branch.
* The release workflow builds and checks the distributions on every `v*` tag and publishes to PyPI
  through trusted publishing once it is enabled (repository variable `PYPI_TRUSTED_PUBLISHING`).
* The v2.1.0 GitHub release carries both atlases (`atlas_all_v2.1`, `atlas_discovery_v2.0`), the wheel
  and the source distribution, with SHA-256 checksums.

### Usability and documentation

* Google Colab notebook (`notebooks/MicroFlow_Colab.ipynb`).
* Installation documented and tested for Linux / Windows WSL2 (Ubuntu); CI runs on Ubuntu.
* Claims reworded: the periodontal module is a recurrent, not a CRC-specific, signal; the held-out
  analysis is internally pre-specified, not externally registered; the permuted blinded datasets
  check the implementation.
* Paper analysis scripts: `scripts/analysis/61_scalefree_omnibus.py`,
  `62_semisynthetic_batch.py`; `scripts/validation/atlas_null_calibration.py`.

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
