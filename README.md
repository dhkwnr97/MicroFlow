<div align="center">

# MicroFlow

**See which branches of the microbial tree of life move between your groups, with honest statistics, a readable report, and a public disease atlas to compare against.**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](#installation)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE.md)
[![Atlas: ODbL](https://img.shields.io/badge/atlas-ODbL--1.0-orange)](#the-reference-atlas)
[![Tests](https://img.shields.io/badge/tests-175%20passing-brightgreen)](#validation)
[![Status](https://img.shields.io/badge/version-2.0.0-blue)](#validation)

</div>

---

## Welcome

**MicroFlow** is a command-line tool and Python package for comparing microbiome profiles between
groups of samples: patients and controls, before and after a treatment, or along a continuous
exposure. You give it a profile table (MetaPhlAn, curatedMetagenomicData, mOTUs, GMrepo or a plain
table of taxa) and a sample sheet. It places every taxon on the GTDB genome tree, measures how relative
abundance *flows* along the branches of that tree from one group to the other, tests every branch and
every taxon with permutation statistics that respect your study design, and writes a self-contained
HTML report that explains the result in plain language. No programming is needed, and the whole
analysis runs on a laptop.

**In one sentence:** MicroFlow turns "hundreds of species with small p-values" into "these lineages
gained ground, these lost it, this deep in the tree, and this is how much it resembles known
diseases", with a statistical guarantee attached to each statement.

| You provide | MicroFlow gives you |
|---|---|
| A profile table: relative abundances or counts, in any of the [supported formats](#input-formats) | Format detection, plain-language validation, and placement of every taxon on the GTDB r226 tree, with a check of how much abundance could be placed |
| A sample sheet (CSV, TSV or Excel) with a group column and, ideally, a study or batch column | A design file proposed by the wizard (`design.toml`) that you can accept or edit |
| One command | `report.html` (tree map of the shift, top clades in words, taxa selected by hierarchical FDR, oral-module scores, depth profile, coherence test, dispersion check, methods and caveats), every table as Parquet, and a reproducibility manifest |

**How it works, in brief.** Each sample is a distribution of mass over the tips of the tree. The
difference between two groups is the amount of mass that has to cross each branch to turn one into
the other, which is the tree-Wasserstein distance, better known as weighted UniFrac. MicroFlow
estimates that branch-by-branch flow within each study, so batches are never mixed, and calibrates
every test by permutation.

---

## Why MicroFlow?

* **It thinks in lineages, not lists.** A clade that rises as a whole shows up as one strong branch
  instead of fifty weak species, and the report tells you how deep in the tree the change sits.
* **Its statistics are built for real cohorts.** Comparisons are made within each study; branch
  tests are studentised permutation tests that stay calibrated when groups differ in size and spread;
  false discoveries are controlled over branches (Benjamini–Hochberg) and down the taxonomy
  (TreeBH); a dedicated test asks whether the shift is phylogenetically coherent or scattered; and a
  stratified rank test checks every result in *typical* samples, so that a shift hidden in the means
  by a few extreme samples is not missed.
* **It warns you about artefacts.** Rare lineages that differ mainly in *presence*, the signature of
  processing batches and reagent contamination, are flagged as possible technical signals; groups that
  differ in spread rather than location are flagged too.
* **It speaks plain language.** The report says "*Fusobacterium* has a higher relative abundance in
  cases", gives the size of the change, and lists the caveats that matter for your design.
* **It puts your result in context.** Your shift can be compared with a reference atlas of disease
  shifts estimated from public metagenomes (colorectal cancer, adenoma, Crohn's disease, ulcerative
  colitis, Parkinson's disease, type 2 diabetes, *C. difficile* infection, HIV), with a calibrated
  p-value for every similarity.
* **It was tested blind.** Before release it was run, as a naive user would run it, on 22 coded public
  datasets whose labels were hidden or permuted, in three rounds; none of the 11 permuted datasets
  produced a signal, and a pre-registered prediction replicated on held-out studies
  ([Validation](#validation)).

---

## Quick start

```bash
# 1. install (Python >= 3.11); the PyPI name is microflow-bio, the command is microflow
pip install microflow-bio

# 2. download the public reference once (GTDB r226 trees and species clusters, MetaPhlAn SGB tables,
#    GTDB genome metadata for NCBI-named inputs; about 300 MB in total)
microflow setup

# 3. run the bundled example (simulated data with a known answer; a few seconds)
microflow analyze examples/toy/profiles_metaphlan4_merged.tsv \
    --metadata examples/toy/samples.csv --design examples/toy/design.toml --out runs/toy
```

Open `runs/toy/report.html` in any browser. The example and what you should see are described in
[`examples/README.md`](examples/README.md).

Then, with your own files:

```bash
microflow inspect   my_profiles.tsv                                         # what is this file?
microflow wizard    my_profiles.tsv --metadata my_samples.csv --out design.toml   # propose a design
microflow analyze   my_profiles.tsv --metadata my_samples.csv --design design.toml --out runs/first
```

Every command explains problems in plain words and suggests a fix; add `--debug` for a full
traceback.

---

## Installation

MicroFlow is a pure-Python package (NumPy, SciPy, pandas, PyArrow, DuckDB, Pydantic, Typer,
Matplotlib, Plotly). It runs on a laptop CPU under Windows, macOS or Linux; no GPU and no R are needed.

```bash
# recommended: an isolated environment with uv
uv venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install microflow-bio

# optional extras
uv pip install "microflow-bio[mcp]"      # MCP server for LLM clients
uv pip install "microflow-bio[llm]"      # optional LLM explanations (needs ANTHROPIC_API_KEY)
uv pip install "microflow-bio[excel]"    # read .xlsx sample sheets

# the latest development version
uv pip install "microflow-bio @ git+https://github.com/dhkwnr97/MicroFlow.git@version2"

# from a clone, for development
git clone -b version2 https://github.com/dhkwnr97/MicroFlow.git && cd MicroFlow
uv pip install -e ".[dev,mcp]" && pytest -q -m "not data"
```

### Reference data

`microflow setup` downloads, once, the public files MicroFlow needs into `./microflow_data` (or the
folder named by `$MICROFLOW_DATA`). It never overwrites existing files and records what it fetched in
`DOWNLOADS.json`.

| File | Source | Used for |
|---|---|---|
| `bac120_r226.tree`, `ar53_r226.tree` | [GTDB release 226](https://data.gtdb.ecogenomic.org/releases/release226/226.0/) | the reference tree (bacteria and archaea joined at a common root) |
| `sp_clusters_r226.tsv` | GTDB release 226 (`auxillary_files/`) | species representatives and lineages |
| `mpa_vJan26_CHOCOPhlAnSGB_202611_SGB2GTDB_r226.tsv` and the vJun23 → r207 table | [MetaPhlAn](https://github.com/biobakery/MetaPhlAn) | placing MetaPhlAn 4 SGBs |
| `bac120_metadata_r226.tsv.gz` (236 MB; skip with `--no-ncbi` if you only use MetaPhlAn 4 or GTDB lineages) | GTDB release 226 | the NCBI → GTDB crosswalk for NCBI-named inputs (MetaPhlAn 2/3, mOTUs, GMrepo) |

Without internet access, download the same files by hand into
`microflow_data/raw/gtdb/release226/` and `microflow_data/raw/MetaPhlAn-master/metaphlan/utils/`.

---

## Getting data to try

| Dataset | How to get it | What to expect |
|---|---|---|
| **The bundled toy example** | `examples/toy/` | a known, simulated answer ([details](examples/README.md)) |
| **curatedMetagenomicData 3** (Bioconductor), e.g. colorectal cancer | see the R snippet below | periodontal genera (*Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*) higher in cancer |
| **Metalog** (curated metadata and MetaPhlAn 4 profiles of public human metagenomes) | [metalog.embl.de](https://metalog.embl.de) → *Download* (human metadata, `metaphlan4` profiles) | the source of the MicroFlow atlas |
| **HMP2 / IBDMDB** | [ibdmdb.org](https://ibdmdb.org) → metagenomes, merged taxonomic profiles and `hmp2_metadata.csv` | IBD vs non-IBD; use one sample per participant and the site as stratum |
| **Your own MetaPhlAn 4 run** | `metaphlan sample.fq --input_type fastq -o sample_profile.txt` for each sample | point MicroFlow at the folder of profiles |

```r
# curatedMetagenomicData 3: colorectal cancer vs control, stool, all studies
library(curatedMetagenomicData); library(dplyr)
se <- sampleMetadata |>
  filter(study_condition %in% c("CRC", "control"), body_site == "stool") |>
  returnSamples("relative_abundance", rownames = "short")
write.table(as.data.frame(SummarizedExperiment::assay(se)), "crc_profiles.tsv",
            sep = "\t", quote = FALSE, col.names = NA)
md <- as.data.frame(SummarizedExperiment::colData(se)); md$sample_id <- rownames(md)
write.csv(md, "crc_samples.csv", row.names = FALSE)
```

```bash
microflow wizard  crc_profiles.tsv --metadata crc_samples.csv --out crc_design.toml   # choose study_condition, stratum study_name
microflow analyze crc_profiles.tsv --metadata crc_samples.csv --design crc_design.toml --out runs/crc
```

---

## Input formats

| Format | Detected from | Notes |
|---|---|---|
| MetaPhlAn 4.0–4.3 (single files, a folder of files, or merged tables) | `#mpa_v...` header, `\|t__SGB...` rows | SGB rows are used; eukaryotic bins (EGB, MetaPhlAn 4.3) and viruses are set aside and reported |
| MetaPhlAn 2/3 and curatedMetagenomicData | `k__...\|s__...` rows or `species:` names | NCBI names placed through the genome crosswalk |
| mOTUs 3 | `[ref_mOTU_v3_...]` rows | species names → GTDB |
| GMrepo | `ncbi_taxon_id`, `relative_abundance` columns | species-level rows |
| Generic wide or long tables (TSV, CSV, XLSX) | orientation decided by matching sample names with the sample sheet | feature names may be GTDB lineages (`d__...;s__...`, any GTDB release from r207), MetaPhlAn strings or plain species names; genus-level amplicon tables work too |
| MicroFlow bundle | folder with `abundance.parquet` and `manifest.json` | `microflow bundle` writes one; lossless and fast |

Counts are converted to proportions, percentages are detected and rescaled, and unclassified mass is
recorded and excluded. Each sample is renormalised to the mass that could be placed on the tree; the
report states how much that was, and samples with less than half of their mass placed are left out.
A taxon known only to genus (or family) is placed on the genus's common ancestor and analysed at that
resolution.

### The design file

```toml
# design.toml (written by `microflow wizard`; edit freely)
permutations = 9999

[[contrasts]]
name = "CRC vs control"
variable = "disease"            # column in the sample sheet
kind = "binary"                 # binary | continuous | ordinal | paired
case_values = ["CRC"]
control_values = ["control"]
stratum = "study"               # comparisons are made within each study, then pooled
covariates = ["age", "BMI"]     # optional; adjusted within each study
```

Several `[[contrasts]]` blocks can be analysed in one run; MicroFlow then also reports what the
contrasts share.

---

## How MicroFlow works

```mermaid
flowchart LR
  A[Profile table and sample sheet] --> B[Detect format, read, validate]
  B --> C[Place taxa on GTDB r226]
  C --> D[Prune the tree to the observed taxa]
  D --> E[Transport regression: a flow on every branch]
  E --> F[Studentised within-study permutation tests]
  F --> G[FDR on branches, TreeBH on taxa]
  E --> H[Architecture: coherence, depth, oral modules]
  E --> I[Atlas comparison: calibrated projection]
  G --> R[HTML report, tables, manifest]
  H --> R
  I --> R
  R --> L[Optional: MCP server or LLM explanation, numbers only from run files]
```

### The mathematics, step by step

**1. Profiles as mass on a tree.** Each sample $s$ is a vector of relative abundances
$x_s\in\Delta^{n-1}$ on the $n$ tips of the pruned GTDB tree. For every branch $e$, with length
$b_e$, the *edge mass* $m_{se}=(Ax_s)_e$ is the total abundance below that branch ($A$ is the
branch-by-tip incidence matrix).

**2. Distance as transport.** The cost of turning profile $x$ into profile $y$ by moving mass along
the tree is the tree-Wasserstein distance

$$
W_1(x,y)=\sum_e b_e\,\bigl\lvert\bigl(A(x-y)\bigr)_e\bigr\rvert ,
$$

which equals unnormalised weighted UniFrac (Evans & Matsen 2012). The vector $f=A(x-y)$, the net mass
that crosses each branch, is unique (even though many transport plans achieve the cost) and is what
MicroFlow reports.

**3. Transport regression.** For a contrast with predictor $z$ (1 for cases and 0 for controls, or a
continuous value), study strata $k$ and optional covariates $c_s$, every branch follows

$$
m_{se}=\alpha_{ke}+\beta_e z_s+\gamma_{ke}^{\top}c_s+\varepsilon_{se}.
$$

Residualising $z$ on the intercept and covariates within each study gives $\tilde z$ and the pooled
estimate

$$
\hat\beta=A\,\hat\beta^{\mathrm{tip}},\qquad
\hat\beta^{\mathrm{tip}}=\frac{\sum_k X_k^{\top}\tilde z_k}{\sum_k \tilde z_k^{\top}\tilde z_k},
$$

an exact, mass-conserving flow. Without covariates it is the Cochran–Mantel–Haenszel-weighted mean of
the per-study case-minus-control differences, with weights $n_{1k}n_{0k}/n_k$, so studies are never
mixed.

**4. Calibrated tests.** Each branch statistic is studentised with a heteroscedasticity-consistent
(HC3) standard error, $t_e=\hat\beta_e/\widehat{\mathrm{SE}}_e$. Its null distribution comes from
permuting residuals within each study (Freedman–Lane), $B=9{,}999$ times, with a generalised Pareto
tail fitted beyond the permutation range when needed. Studentising keeps the test valid for mean
differences when groups differ in size and spread. Branches carried by fewer than 5 % of the samples
are estimated but not tested; this filter ignores the labels, so the tests stay exact.

**5. Typical samples.** Because a difference of means can be hidden or created by a few samples with
very large amounts, every tested branch and module is also tested with the van Elteren stratified
rank-sum statistic $T=\sum_k \frac{1}{n_k+1}\sum_{i\in k} z_i(R_{ik}-\bar R_k)$ on within-study ranks
$R_{ik}$, with the same within-study permutations. The report lists the lineages on which the two
tests disagree, and the overall verdict uses both omnibus tests: $p=\min\{1,2\min(p_{\mathrm{mean}},p_{\mathrm{rank}})\}$.

**6. Many branches, many taxa.** Branch p-values are controlled with Benjamini–Hochberg (BH), with
Benjamini–Yekutieli as a dependence-robust check. Taxa are tested hierarchically from phylum to
species with TreeBH (Bogomolov et al. 2021): a taxon's p-value is the Simes combination of the branch
p-values inside it, and the children of a taxon are examined only if the taxon itself was selected.

**7. Is the shift phylogenetically coherent?** The *coherence*

$$
h=\frac{\sum_{e\ \mathrm{internal}} b_e\lvert f_e\rvert}{\sum_e b_e\lvert f_e\rvert}
$$

is high when related taxa move together. Because related taxa also co-vary by chance, MicroFlow
compares the observed coherence, relative to an abundance-matched rearrangement of the tip effects,
with the same quantity recomputed on label-permuted data, which makes the test exact under the null.

**8. Several diseases at once.** The shared component of several flows is their
Kantorovich–Rubinstein median

$$
g=\arg\min_{g}\sum_d w_d\,\lVert f^{(d)}-g\rVert_{\mathrm{KR}},\qquad \lVert f\rVert_{\mathrm{KR}}=\sum_e b_e\lvert f_e\rvert ,
$$

a linear programme over valid flows, with a sign-concordant core that splits each flow exactly into
shared and specific parts. A branch shared by at least $u$ of the contrasts is tested by partial
conjunction (Benjamini & Heller 2008), which is valid under any dependence between contrasts.

**9. Comparing with the atlas.** Your flow $f_u$ and an atlas flow $f_d$ are placed on a common tree.
The share of your shift that points in the atlas direction is

$$
S=1-\frac{\min_{\lambda\ge0}\lVert f_u-\lambda f_d\rVert_{\mathrm{KR}}}{\lVert f_u\rVert_{\mathrm{KR}}}\in[0,1],
$$

and it is calibrated by recomputing $S$ after permuting your own labels within studies.

Every formula, null hypothesis and guarantee is written out in
[`docs/v2/METHODS.md`](docs/v2/METHODS.md), and the final logic review is in
[`docs/v2/FINAL_REVIEW.md`](docs/v2/FINAL_REVIEW.md).

### Statistics at a glance

| Question | Test | Null hypothesis | Guarantee |
|---|---|---|---|
| Is anything different between the groups? | two co-primary omnibus tests, the KR norm of the flow and the rank statistic $\sum_e b_e\lvert Z_e\rvert$, combined by Bonferroni ($2\min p$) | profiles exchangeable within studies | exact without covariates; approximately exact with continuous covariates (Huh–Jhun rotation; rank test then omitted) |
| Which branches changed? | studentised permutation $t$ per branch, then BH | no mean change of the branch mass | valid for mean change under unequal dispersion (asymptotically); exact under exchangeability |
| Which taxa changed? | TreeBH with Simes node p-values; flat BY alongside | no mean change anywhere inside the taxon | selective FDR under positive dependence (PRDS); BY under any dependence |
| Did the oral-type modules move? | studentised permutation $t$ of the module mass | no mean change of the module's relative mass | as for branches |
| Is the change seen in typical samples? | van Elteren stratified rank test per branch and module, then BH | labels exchangeable within strata | exact (binary contrasts without covariates) |
| Is the shift clade-coherent? | design-calibrated coherence ratio | labels exchangeable within studies | exact |
| Is a branch shared by several contrasts? | Bonferroni partial conjunction, directional | fewer than $u$ contrasts move the branch | valid under arbitrary dependence |
| Does my shift look like disease *d*? | explained share $S$, label permutation, then BH | my labels unrelated to my profiles | exact, conditional on the atlas |

### Reading a result

```mermaid
flowchart TD
  A{Omnibus test significant?} -- no --> B[No evidence of a difference. Stop here; atlas similarity is not interpretable]
  A -- yes --> C{Dispersion warning?}
  C -- yes --> D[Groups differ in spread. Read branch-level mean tests with caution]
  C -- no --> E[Top clades and TreeBH taxa: which lineages moved, and in which direction]
  D --> E
  E --> T{Flagged as possible technical signal?}
  T -- yes --> U[Check how samples were collected, extracted and sequenced before interpreting]
  T -- no --> K[Rank check: does the typical sample move the same way as the mean?]
  U --> K
  K --> F[Depth profile: is the change deep, at phylum level, or shallow, at species level?]
  F --> G{Coherence above the design null?}
  G -- yes --> H[Whole clades move together: look for a shared trait or niche]
  G -- no --> I[Scattered change: species- or strain-specific biology]
  H --> J[Atlas: which known disease shifts point the same way?]
  I --> J
```

---

## What the results mean biologically

* **A flow is a change in relative mass along a lineage.** A positive flow on the branch leading to a
  genus means that, within studies, cases carry a larger share of the community in that genus than
  controls. Because profiles are compositional, a gain somewhere is always a loss elsewhere:
  MicroFlow reports *redistribution*, never absolute growth, and never causation. The bundled example
  shows this directly: a six-fold rise of five genera lowers the share of almost every other genus.
* **Deep branches describe broad ecological shifts; shallow branches describe specific organisms.**
  The depth profile shows where the transport is carried: at phylum or class level (for example a
  Bacillota-to-Bacteroidota rebalancing), at family level (the loss of butyrate-producing
  Lachnospiraceae and Ruminococcaceae), or at species level (single pathobionts).
* **Two kinds of oral signal.** MicroFlow ships two pre-specified oral modules. The *upper-GI* module
  (*Streptococcus*, *Veillonella*, *Actinomyces*, *Rothia*, *Haemophilus*) holds taxa that reach the
  colon more easily when the gastric barrier is weakened, as after gastrectomy
  ([Erawijantari et al. 2020](https://doi.org/10.1136/gutjnl-2019-319188)); the *periodontal* module
  (*Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*) is the classical
  colorectal-cancer signature. In the discovery half of the atlas the periodontal module rose in
  colorectal cancer ($t=3.95$) and Crohn's disease ($t=3.08$), not in Parkinson's disease, whereas the
  upper-GI module rose in Crohn's disease, ulcerative colitis, *C. difficile* infection and HIV
  ($t=2.9$ to $4.1$) but not significantly in colorectal cancer ($t=1.56$, $p=0.11$). A single "oral
  score" would merge two signals that behave differently. (Exploratory; the confirmatory test uses the
  held-out studies.)
* **Means and typical samples can disagree, and both matter.** In a public gastrectomy cohort,
  *Streptococcus* was higher in most patients (median 1.07 % against 0.30 % in controls), yet the group
  means hardly differed (2.55 % against 1.98 %), because a few controls carried very large amounts. The
  flow measures how much mass moved on average; the rank check says whether the typical patient
  differs. MicroFlow reports both and lists where they disagree.
* **Coherent versus scattered shifts.** A coherent shift, with whole clades moving together, suggests
  a shared trait or niche such as oxygen tolerance, bile-acid metabolism or mucosal association. A
  scattered shift, with unrelated species moving, points to species- or strain-specific biology.
  MicroFlow tests which one you have against the noise that your own design would produce.
* **Location versus spread.** A disturbance can make communities more variable instead of moving them
  in one direction, the "Anna Karenina principle" of
  [Zaneveld et al. 2017](https://doi.org/10.1038/nmicrobiol.2017.121). The dispersion ratio separates
  the two; a shift in location with unchanged spread is the cleaner finding.
* **Shared versus disease-specific.** Many reported disease markers are a generic response of the gut
  to disturbance ([Duvallet et al. 2017](https://doi.org/10.1038/s41467-017-01973-8)). The atlas comparison and the consensus decomposition separate
  the part of your shift that looks like "any disturbed gut" from the part that is specific.

---

## The reference atlas

The atlas holds, for each disease, the within-study flow estimated from public Metalog metagenomes:
faecal samples from adults, one sample per subject, studies with at least 5 cases and 5 controls,
MetaPhlAn 4 SGB profiles placed on GTDB r226 (median placed mass 100 %). It covers colorectal cancer,
adenoma, Crohn's disease, ulcerative colitis, Parkinson's disease, type 2 diabetes, *C. difficile*
infection and HIV, and is built from the *discovery* half of the studies; the other half is reserved
for the pre-registered confirmatory analysis ([`docs/v2/prereg/`](docs/v2/prereg/)).

Download it once (about 4 MB; the file is checked against its SHA-256 before it is unpacked) and
compare any run with it:

```bash
microflow setup --atlas                                   # -> microflow_data/atlas/atlas_discovery_v2.0
microflow atlas compare runs/first --atlas microflow_data/atlas/atlas_discovery_v2.0 \
    --profiles my_profiles.tsv --metadata my_samples.csv --design design.toml   # calibrated p-values
```

The comparison lists how many studies each atlas entry rests on and warns when it is fewer than four
(currently Crohn's disease, ulcerative colitis, type 2 diabetes, adenoma and HIV), and it refuses to
interpret a similarity when your own data show no overall difference. To rebuild the atlas yourself
from the public Metalog downloads (which files: [`docs/v2/INPUT_SPEC_v2.md`](docs/v2/INPUT_SPEC_v2.md),
rule R-8), run `scripts/data/02_ingest_metalog.py` and then `scripts/analysis/30_atlas.py --half discovery`.

Atlas files inherit the ODbL-1.0 licence of Metalog; the code is MIT.

---

## Validation

| Check | Result |
|---|---|
| Unit and property tests (`pytest -q -m "not data"`) | 175 tests, including exact identities (weighted UniFrac = $W_1$ = the optimal-transport LP; flow conservation; the CMH identity; Lorenz dynamic programme = brute force; a PSD nosology Gram matrix) and agreement with reference implementations (statsmodels OLS with HC3 standard errors, BH and BY) |
| Permutation engine | the vectorised studentised statistic equals a brute-force refit to $10^{-15}$; type I error 0.044–0.062 at nominal 0.05 with up to 8 covariates per stratum and with unequal group variances (ratio 4, 1:2 imbalance) |
| Independent statistical review | two rounds by a reviewer that had not written the code: 2 critical, 5 major and 9 minor issues, all fixed ([METHODS §12–13](docs/v2/METHODS.md)) |
| Blinded end-to-end validation, round 1 | 10 coded public datasets (5 true, 5 with permuted labels); specificity 5/5, sensitivity 2/2 at ≥ 100 per group, direction 3 of 5 correct and none wrong, colorectal cancer matched to the atlas; IBD direction and atlas match missed ([details](docs/v2/validation/BLIND_RESULTS.md)) |
| Blinded end-to-end validation, round 2 | 6 coded datasets from 3 new sources (gastrectomy, colorectal cancer by 16S, IBS) with the fixed engine: specificity 3/3; the gastrectomy dataset was missed (omnibus p = 0.022 against the pre-registered 0.01). Its inspection showed oral shifts visible only in typical samples and a trace contaminant among the TreeBH taxa, which led to the rank check and the technical-signal flag; on that dataset the rank check points the published way for 12 of the 14 pre-registered lineages, 11 of them with p < 0.05 (post hoc, so not yet a blind validation) ([details](docs/v2/validation/BLIND_RESULTS.md)) |
| Blinded end-to-end validation, round 3 | 6 coded datasets from 3 new 16S sources with the final engine: no false signal, no atlas match and no technical flag in the 3 permuted datasets (strict criteria); the IBD family cohort was detected; a colorectal-cancer cohort of 42 per group was missed narrowly (combined p = 0.054) with every published direction reproduced. Over all three rounds: 0 of 11 permuted datasets gave a signal, and no case group was ever called wrongly |
| Pre-registered confirmatory test (held-out Metalog studies) | H-1(a) replicated: the periodontal module rose in colorectal cancer ($t=4.50$, 1,039 samples, 6 studies) and not in 4 of 6 other diseases; clade coherence held in 5 of 7 diseases ([results](docs/v2/prereg/CONFIRMATORY_RESULTS.md)) |

**Known limitations.** With strongly unequal dispersion (for example a 40-fold variance difference)
in small, skewed, unbalanced groups, branch-level tests of *mean* change are optimistic; the report
measures the dispersion ratio of your groups and warns when it is above 2 or below 1/2. Flows are
changes in relative, not absolute, abundance. The atlas rests on the discovery half of Metalog, and
its IBD entries on three studies each. The full list is in
[`docs/v2/FINAL_REVIEW.md`](docs/v2/FINAL_REVIEW.md#4-limitations-that-remain).

---

## Using MicroFlow from Python

```python
import microflow.api as mf
from microflow.concepts.design import AnalysisSpec, ContrastSpec

ref = mf.load_reference()                                  # GTDB r226 (cached after the first call)
prof = mf.read_profiles("my_profiles.tsv", "my_samples.csv")
placement = mf.place(prof, ref)
spec = AnalysisSpec(contrasts=[ContrastSpec(
    name="CRC vs control", variable="disease", case_values=["CRC"],
    control_values=["control"], stratum="study")])
run_dir = mf.run(prof, spec, placement, "runs/first")
mf.report(run_dir)
```

## Using MicroFlow with an LLM assistant

`microflow serve` starts a Model Context Protocol server (install the `mcp` extra). Its typed tools
(`mf_inspect_input`, `mf_design_suggest`, `mf_run_flow`, `mf_summarize_run`, `mf_top_clades`, `mf_compare_atlas`,
`mf_render_report`, `mf_explain`) let Claude Desktop or another client run analyses for you. Every
number returned comes from the run files, and the optional explanation step refuses causal language
and rejects any number that is not in the results.

## What a run folder contains

| File | Content |
|---|---|
| `report.html` | the self-contained report (works offline) |
| `summary.json`, `manifest.json` | key numbers per contrast; versions, seeds, design and input hashes |
| `contrast/<name>/edges.parquet` | every branch: flow, HC3 SE, $t$, p, BH and BY $q$, one-sided p, prevalence, whether it was tested, display flag |
| `contrast/<name>/taxa.parquet` | every taxon: net change, Simes p, TreeBH selection, BY $q$ |
| `contrast/<name>/modules.parquet` | module influx, $t$, p |
| `tree.nwk`, `tips.parquet`, `flows.parquet` | the analysis tree, tip lineages and tip effects, branch flows |

---

## Project layout

| Path | Role |
|---|---|
| `src/microflow/` | the package: `io`, `taxonomy`, `tree`, `engine`, `inference`, `confounders`, `atlas`, `benchmark`, `report`, `viz`, `cli`, `agent`, `analyst` |
| `scripts/data`, `scripts/analysis`, `scripts/validation` | numbered pipelines for the reference, the atlas, the benchmark and the blinded validation |
| `docs/v2/` | PRD, methods, final review, input specification, pre-registration, validation records |
| `examples/` | a simulated example with a known answer |
| `tests/` | unit, property and data tests |

## Citation

MicroFlow is described in a manuscript in preparation. Until then, please cite this repository and
the resources it builds on: GTDB ([Parks et al. 2021](https://doi.org/10.1093/nar/gkab776)),
MetaPhlAn 4 ([Blanco-Míguez et al. 2023](https://doi.org/10.1038/s41587-023-01688-w)),
Metalog, and the tree-Wasserstein framework ([Evans & Matsen 2012](https://doi.org/10.1111/j.1467-9868.2011.01018.x)).

## License

Code: MIT ([LICENSE.md](LICENSE.md)). Atlas data: ODbL-1.0. Reference data downloaded by
`microflow setup` keep their original licences.
