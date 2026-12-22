<div align="center">

# MicroFlow

**Give it your microbiome table and your sample sheet. Get back a report that says which branches of
the microbial tree of life moved between your groups, how sure you can be, and what your study could
not have seen.**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](#1-install)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20(WSL2)%20%7C%20Colab-lightgrey)](#1-install)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE.md)
[![Atlas: ODbL](https://img.shields.io/badge/atlas-ODbL--1.0-orange)](#the-reference-atlas)
[![Tests](https://img.shields.io/badge/tests-validation-blue)](#validation)
[![PyPI](https://img.shields.io/pypi/v/microflow-bio)](https://pypi.org/project/microflow-bio/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dhkwnr97/MicroFlow/blob/main/notebooks/MicroFlow_Colab.ipynb)

</div>

---

## MicroFlow in one picture

MicroFlow is a box with three things going in and one run folder coming out. You do not need to
know what happens inside the box to use it: run it, then open the report.

```mermaid
flowchart LR
  subgraph IN["You provide"]
    P["Profile table: which taxa, how much, in each sample"]
    S["Sample sheet: group of each sample, study or batch, optional covariates"]
    D["Design: what to compare (the wizard writes it for you)"]
  end
  subgraph BOX["MicroFlow"]
    B1["Read and check the files"] --> B2["Place every taxon on the GTDB tree of life"]
    B2 --> B3["Compare groups inside each study"]
    B3 --> B4["Test, correct for many comparisons, summarise"]
  end
  subgraph OUT["You get"]
    R["report.html: the answer in plain language, with figures"]
    T["Tables of every branch, taxon and module"]
    M["manifest.json: how to reproduce the run"]
  end
  IN --> BOX --> OUT
```

| You provide | MicroFlow gives you |
|---|---|
| A profile table from almost any pipeline (MetaPhlAn, mOTUs, QIIME 2, DADA2, BIOM, Kraken 2, Bracken, GTDB-Tk, or a spreadsheet of taxon names) | a check of the file in plain words, and the share of your abundance that could be placed on the GTDB tree |
| A sample sheet (CSV, TSV or Excel) | a proposed design that you can accept or edit |
| One command | a self-contained HTML report, every table as Parquet, and a reproducibility record |

**What the report answers, in order:** Is there any difference between the groups? Which lineages
moved, up or down, and how deep in the tree? Does the typical sample move the same way as the
average? How big is each change, with its uncertainty? What was too small for this study to detect?
Does the pattern resemble known diseases?

No programming is needed. MicroFlow runs on a laptop (Linux, or Windows through WSL2) or in the
browser with the [Google Colab notebook](https://colab.research.google.com/github/dhkwnr97/MicroFlow/blob/main/notebooks/MicroFlow_Colab.ipynb).

---

## Contents

* [Try it in three commands](#try-it-in-three-commands)
* [Use it on your own data](#use-it-on-your-own-data): [install](#1-install) ·
  [prepare inputs](#2-prepare-your-inputs) · [describe the comparison](#3-describe-the-comparison) ·
  [run](#4-run) · [read the report](#5-read-the-report) · [compare with the atlas](#6-optional-compare-with-the-reference-atlas)
* [Inputs in detail](#inputs-in-detail) · [Outputs in detail](#outputs-in-detail)
* [What the results mean biologically](#what-the-results-mean-biologically) · [Frequently asked questions](#frequently-asked-questions)
* [Inside the box (optional reading)](#inside-the-box-optional-reading): architecture, mathematics, statistics, logic
* [The reference atlas](#the-reference-atlas) · [Validation](#validation) · [Limitations](#limitations)
* [Python, LLM assistants, public data](#for-programmers-and-llm-assistants) · [Citation and licence](#citation)

---

## Try it in three commands

```bash
# 1. install (Linux or WSL2, Python >= 3.11; see "Install" for details) and get the example files
uv venv -p 3.12 && source .venv/bin/activate && uv pip install microflow-bio
git clone https://github.com/dhkwnr97/MicroFlow.git && cd MicroFlow

# 2. download the public reference once (GTDB r226 tree and names, about 300 MB)
export MICROFLOW_DATA=~/microflow_data   # one place for the reference, whatever folder you work in
microflow setup

# 3. run the bundled example: 120 simulated samples with a known answer, a few seconds
microflow analyze examples/toy/profiles_metaphlan4_merged.tsv \
    --metadata examples/toy/samples.csv --design examples/toy/design.toml --out runs/toy
```

Open `runs/toy/report.html` in a browser. In the simulation, five periodontal genera were made six
times more abundant in "CRC" samples and three butyrate producers were halved; the report finds
exactly those five genera, and it ignores a *Prevotella* excess that was planted in one study only
(a batch effect). What you should see, number by number: [`examples/README.md`](https://github.com/dhkwnr97/MicroFlow/blob/main/examples/README.md).

To check that everything works on your machine, run `python examples/check_examples.py`: it runs the
three bundled examples (MetaPhlAn 4, GTDB lineages, and a 16S ASV table with SILVA names), compares
the results with the reference outputs in `examples/expected/`, and ends with `All checks passed.`

---

## Use it on your own data

```mermaid
flowchart LR
  I["1 Install"] --> P["2 Prepare inputs"] --> D["3 Describe the comparison"] --> R["4 Run"] --> O["5 Read the report"] --> A["6 Optional: atlas"]
```

### 1. Install

| Where | How |
|---|---|
| **Browser, no installation** | [open the notebook in Google Colab](https://colab.research.google.com/github/dhkwnr97/MicroFlow/blob/main/notebooks/MicroFlow_Colab.ipynb) and run the cells top to bottom |
| **Linux (Ubuntu 22.04 / 24.04)** | the commands below |
| **Windows** | through WSL2 (Ubuntu inside Windows), five steps below, then the same commands |
| macOS | likely to work with the same commands, but not tested |

<details>
<summary><b>Windows: WSL2 in five steps</b></summary>

1. Open PowerShell as administrator and run `wsl --install -d Ubuntu-24.04`. Restart when asked and
   choose a Linux user name and password.
2. Open the *Ubuntu* app and install uv, a Python manager:
   `curl -LsSf https://astral.sh/uv/install.sh | sh`, then `source ~/.bashrc`.
3. Make a working folder with Python 3.12 (Ubuntu 22.04 ships Python 3.10, which is too old):
   `mkdir -p ~/microflow && cd ~/microflow && uv venv -p 3.12 && source .venv/bin/activate`.
4. Install MicroFlow (commands below) and check it with `microflow version`.
5. Your Windows drive C: is `/mnt/c/...` inside Ubuntu. Files kept inside Ubuntu (`~/microflow`) are
   read much faster. Open a report in Windows with
   `explorer.exe "$(wslpath -w runs/first/report.html)"`.

</details>

```bash
uv venv -p 3.12 && source .venv/bin/activate          # an isolated Python environment
uv pip install microflow-bio                          # the latest release from PyPI
# or the newest code on GitHub:  uv pip install "microflow-bio @ git+https://github.com/dhkwnr97/MicroFlow.git"

# where the reference data live; add this line to ~/.bashrc so that every new terminal knows it
export MICROFLOW_DATA=~/microflow_data

# optional extras
uv pip install "microflow-bio[formats]"   # BIOM 2.1 (HDF5) and QIIME 2 .qza inputs
uv pip install "microflow-bio[excel]"     # .xlsx sample sheets
uv pip install "microflow-bio[mcp]"       # MCP server for LLM clients
uv pip install "microflow-bio[llm]"       # optional LLM explanations (needs ANTHROPIC_API_KEY)

microflow setup            # once: GTDB r226 trees, species clusters, MetaPhlAn tables, NCBI->GTDB metadata
microflow setup --atlas    # optional: the reference disease atlas (about 4 MB)
```

The package is called `microflow-bio` on PyPI; the command it installs is `microflow`. No GPU, no R
and no API key are needed.
`microflow setup` stores the reference in the folder named by `$MICROFLOW_DATA` (default:
`./microflow_data` of the folder you run it from), never overwrites existing files, and can skip the
NCBI metadata (`--no-ncbi`, 236 MB) if you only use MetaPhlAn 4 or GTDB-named tables. Without internet
access, download the same files by hand into `microflow_data/raw/gtdb/release226/` and
`microflow_data/raw/MetaPhlAn-master/metaphlan/utils/`.

### 2. Prepare your inputs

You need a **profile table** (taxa and their abundance in each sample) and a **sample sheet** (one
row per sample). Find your table in the chart:

```mermaid
flowchart TD
  Q{"What kind of table do you have?"}
  Q -->|"MetaPhlAn 2/3/4, curatedMetagenomicData, mOTUs, GMrepo, GTDB lineages, species names"| A["Use it as it is"]
  Q -->|"BIOM, QIIME 2 table.qza, ASV/OTU table with a taxonomy, Kraken 2, Bracken, GTDB-Tk MAGs"| C["microflow convert"]
  Q -->|"Any other table of taxon names"| L["llm_kit with a chat assistant, then microflow names check"]
  Q -->|"Genes, KO, pathways, metabolites, proteins"| X["Not supported: MicroFlow analyses taxa"]
  C --> A
  L --> A
  A --> V["microflow validate"]
```

```bash
# only if your table needs converting (16S/ITS, QIIME 2, BIOM, Kraken 2, Bracken, GTDB-Tk):
microflow convert table.qza --taxonomy taxonomy.qza -o my_profiles.tsv
microflow convert seqtab.csv --taxonomy taxa.csv     -o my_profiles.tsv   # DADA2
microflow convert kraken_reports/                      -o my_profiles.tsv   # one report per sample

# always: what is this file, and does it fit the sample sheet?
microflow inspect  my_profiles.tsv
microflow validate my_profiles.tsv --metadata my_samples.csv
```

`convert` writes the profile table and a `*_conversion_report.tsv` that says, for every feature, what
its name became and why (for example: "informal SILVA group `Lachnospiraceae_NK4A136_group`, placed
at family level"). Every command explains problems in plain words and suggests a fix; add `--debug`
for a full traceback. `microflow init my_project` creates a project folder with `input/` and `runs/`.

### 3. Describe the comparison

```bash
microflow wizard my_profiles.tsv --metadata my_samples.csv --out design.toml
```

The wizard reads your sample sheet, proposes the comparison (group column, case and control values,
study column, covariates), asks you to confirm, and saves `design.toml`. You can also write or edit
it by hand:

```toml
permutations = 9999             # more permutations = more precise p-values, slower
alpha = 0.05                    # one significance level for every decision in the run

[[contrasts]]
name = "CRC vs control"
variable = "disease"            # column of the sample sheet that holds the groups
kind = "binary"                 # binary | continuous | ordinal | paired
case_values = ["CRC"]
control_values = ["control"]
stratum = "study"               # samples are compared only within each study (or batch)
covariates = ["age", "sex"]     # optional
```

Several `[[contrasts]]` blocks can be analysed in one run; MicroFlow then also reports what they
share. For before/after designs use `kind = "paired"` with `stratum` set to the subject column.

### 4. Run

```bash
microflow analyze my_profiles.tsv --metadata my_samples.csv --design design.toml --out runs/first
```

The terminal shows how much abundance was placed on the tree, and ends with the path of the report.
A few hundred samples take seconds to minutes on a laptop; thousands of samples take a few to ten
minutes.

### 5. Read the report

Open `runs/first/report.html` (it works offline and can be e-mailed as one file). Read it from the
top; each section answers one question.

| Report section | Question it answers | How to use it |
|---|---|---|
| Overview, Data & quality, placement | Were the files read correctly? How much was placed on the tree? | if less than about 90 % of the abundance was placed, check the input names |
| **In plain words** | the whole result as sentences | start here |
| Overall test (first sentence and the "Overall shift" card) | Do the two groups differ at all? | if not significant, everything below is an estimate, not a finding |
| Where on the tree, taxonomy view | Where are the changes? | red branches higher, blue lower (relative abundance) |
| Top significant clades, named taxa (TreeBH) | Which lineages changed, controlling false discoveries? | these are your findings |
| Predefined taxon modules | Did the two oral-type groups of genera move? | upper-GI and periodontal modules |
| **Effect sizes and what this study could detect** | How big is each change, with its uncertainty? How small a change could this study see? | read this before concluding "no change" |
| Depth and branch overview | Is the change deep (phylum) or shallow (species)? | broad ecology vs specific organisms |
| Methods, settings, limitations, reproducibility | How was it done? | cite and reproduce |

```mermaid
flowchart TD
  A{"Overall test significant?"} -- no --> B["No difference shown. Read the detection limits: was the study large enough? Atlas similarity is not interpretable."]
  A -- yes --> C{"Dispersion warning?"}
  C -- yes --> D["The groups differ in spread; read branch-level mean tests with care"]
  C -- no --> E["Top clades and TreeBH taxa: which lineages moved, which way"]
  D --> E
  E --> T{"Flagged as possible technical signal?"}
  T -- yes --> U["Check sample processing before interpreting that lineage"]
  T -- no --> K["Typical-sample check: do most samples move the same way as the mean?"]
  U --> K
  K --> F["Effect sizes with intervals; depth of the change"]
  F --> G{"Coherence above the design's own noise?"}
  G -- yes --> H["Whole clades move together: look for a shared trait or niche"]
  G -- no --> I["Scattered change: species- or strain-specific biology"]
  H --> J["Optional: which known disease shifts point the same way?"]
  I --> J
```

Two more commands help: `microflow explain runs/first` prints the plain-language summary in the
terminal, and `microflow reproduce runs/first` shows exactly how the run was made.

### 6. Optional: compare with the reference atlas

```bash
microflow atlas compare runs/first --atlas microflow_data/atlas/atlas_all_v2.1 \
    --profiles my_profiles.tsv --metadata my_samples.csv --design design.toml
```

For each disease of the atlas you get the share of your shift that points the same way, with a
permutation p-value computed from your own data. A similarity is reported as a finding only if your
own overall test is significant. See [The reference atlas](#the-reference-atlas).

---

## Inputs in detail

### Profile tables read directly

| Format | Recognised by | Notes |
|---|---|---|
| MetaPhlAn 4.0–4.3 (one file per sample, a folder of files, or a merged table) | `#mpa_v...` header, `\|t__SGB...` rows | SGBs placed through MetaPhlAn's SGB → GTDB tables; eukaryotic bins and viruses are set aside and reported |
| MetaPhlAn 2/3, curatedMetagenomicData | `k__...\|s__...` rows or `species:` names | NCBI names placed through the genome-based NCBI → GTDB crosswalk |
| mOTUs 3 | `[ref_mOTU_v3_...]` rows | species names → GTDB |
| GMrepo | `ncbi_taxon_id`, `relative_abundance` columns | species rows |
| Any wide or long table (TSV, CSV, XLSX) | sample names matched with the sample sheet; orientation detected | feature names may be GTDB lineages (`d__...;...;s__...`, any GTDB release from r207), MetaPhlAn strings or species names; genus-level tables work too |
| MicroFlow bundle | `abundance.parquet` + `manifest.json` | written by `microflow bundle`; fast and lossless |

### Tables converted by `microflow convert`

| Input | Give | What happens to the names |
|---|---|---|
| BIOM 1.0 (JSON) or 2.1 (HDF5) | `table.biom` (taxonomy inside, or `--taxonomy`) | see the naming systems below |
| QIIME 2 | `table.qza --taxonomy taxonomy.qza` (or `taxonomy.tsv`) | |
| ASV / OTU table | `table.tsv --taxonomy taxonomy.tsv` (QIIME 2 `Feature ID`/`Taxon`, or DADA2 `Kingdom`…`Species` columns) | |
| Kraken 2 | a folder of reports (`--report` output), one per sample | NCBI names → GTDB through the crosswalk |
| Bracken | a folder of outputs, one per sample | NCBI names → GTDB through the crosswalk |
| GTDB-Tk MAGs | `gtdbtk.bac120.summary.tsv --abundance coverm.tsv` | already GTDB names |

Naming systems are recognised automatically (`--style` overrides): GTDB and Greengenes2 names are kept;
SILVA, Greengenes 13_8, RDP and NCBI names are translated through the NCBI → GTDB crosswalk. Names
that carry no taxonomic information ("uncultured", "metagenome", "Incertae Sedis") and SILVA's informal
groups (`..._group`, `UCG-002`, `[Eubacterium]...`, numbered genera such as `Prevotella_9`) are placed
at the deepest rank that is a real taxon, usually the family. Values are never changed.

### Everything else: `llm_kit/`

For tables that neither route reads, [`llm_kit/`](https://github.com/dhkwnr97/MicroFlow/tree/main/llm_kit/) holds four instruction files (context,
rules, step-by-step procedure, check loop) to drag into ChatGPT, Claude or Gemini together with your
table. The assistant proposes GTDB names under strict rules (never invent a name, never change a
number); `microflow names check converted.tsv` then verifies every name against GTDB r226, and the
assistant fixes only the flagged rows, for at most three rounds.

### Sample sheet

| Column | Required | Example |
|---|---|---|
| sample ID (matching the profile table) | yes | `S001` |
| group | yes | `disease` = `CRC` / `control` |
| study or batch | strongly recommended when samples come from several studies, centres or sequencing runs | `study` |
| covariates | optional | `age`, `sex`, `BMI` |

Counts are converted to proportions and percentages are rescaled. Each sample is renormalised to the
abundance that could be placed on the tree; samples with less than half of their abundance placed are
left out, and the report says how many.

---

## How robust is the direction of change?

Since 2.2.0, each genus in `taxa.parquet` has `allocation_low` and `allocation_high`.
For tips resolved only above genus, MicroFlow varies their assignment among compatible
reference genera, keeping total placed mass fixed. An interval spanning zero leaves the
direction unresolved. These are sensitivity bounds, separate from sampling confidence intervals.

With the two oral modules enabled, `allocation.parquet` also reports **P - U**.
In each sample subtract the upper-GI module mass from the periodontal module mass.
For residualised exposure $r_i$ and these masses $P_i,U_i$, the adjusted contrast is

$$
\widehat{\Delta}_{P-U}=\frac{\sum_i r_i(P_i-U_i)}{\sum_i r_i^2}.
$$

A positive estimate means the periodontal contrast exceeds the upper-GI contrast.
The HC3 standard error uses the within-sample difference, retaining covariance.
The result describes relative abundances and cannot establish migration from the mouth.

### Predicting an independent study

In an existing binary `[[contrasts]]` entry, set `stratum = "study"` (your study ID column)
and `predict_study = true`. Use independent studies with comparable contrasts.
Prediction requires complete study IDs, at least four eligible studies and matching adjustment sets.
The user must verify independence. Subjects and technical batches are unsuitable study IDs.

The optional `prediction.parquet` stores $\widehat f_{new}=0.5\widehat f$ by edge.
The measured flow, tests and atlas comparisons stay unchanged. Compare `loso_kr_raw`
and `loso_kr_half` in `summary.json` using the leave-one-study-out error

$$
R(a)=\frac{1}{K}\sum_{s=1}^{K}\sum_e b_e\left|f_{se}-a\widehat f_{-s,e}\right|.
$$

Here $b_e$ is branch length and $\widehat f_{-s}$ pools the other studies with weights
equal to their residual exposure sums of squares. Lower is better. If half has higher
error, the raw flow predicted better in this assessment. The fixed scale is exploratory.
See the [study benchmarks and assignment assumptions](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/validation/TRANSFER_2_2.md).

## Outputs in detail

| File in the run folder | Content |
|---|---|
| `report.html` | the self-contained report (figures included; works offline) |
| `summary.json` | key numbers per comparison: overall p-values, number of significant branches and taxa, dispersion ratio, detection limits (`power`), the significance level used |
| `manifest.json` | versions, seeds, design and input file hashes (reproducibility) |
| `contrast/<name>/edges.parquet` | every branch: change (flow), standard error, confidence interval, $t$, p, BH and BY $q$, typical-sample test ($T$, p, $q$, relative effect), detectable change, prevalence, technical flag |
| `contrast/<name>/taxa.parquet` | every taxon: net change, p, TreeBH selection, BY $q$, interval of its main branch |
| `contrast/<name>/modules.parquet` | the two oral-type modules: change, interval, $t$, p, typical-sample test |
| `contrast/<name>/strata.parquet` | samples and cases per study, covariates used |
| `tree.nwk`, `tips.parquet`, `flows.parquet`, `placement.parquet` | the analysis tree, tip effects, all flows, how each input taxon was placed |
| `figures/` | the tree figures as PNG (200 dpi) and SVG |

Parquet tables open in Python (`pandas.read_parquet`) and R (`arrow::read_parquet`).

---

## What the results mean biologically

* **A flow is a change in relative abundance along a lineage.** A positive flow on the branch above a
  genus means that, within studies, cases carry a larger share of the community in that genus than
  controls. Profiles are compositional: a gain somewhere is always a loss elsewhere, so MicroFlow reports
  *redistribution*, never absolute growth, and never causation. In the toy example a six-fold rise of
  five genera makes almost every other genus look slightly lower.
* **Deep branches describe broad ecology; shallow branches describe specific organisms.** The depth
  profile shows whether the change sits at phylum or class level (for example a Bacillota-to-Bacteroidota
  rebalancing), at family level (loss of butyrate-producing Lachnospiraceae), or at species level
  (single pathobionts).
* **Two kinds of oral signal.** The *upper-GI* module (*Streptococcus*, *Veillonella*, *Actinomyces*,
  *Rothia*, *Haemophilus_D*, *Granulicatella*) holds taxa that reach the colon more easily when the
  gastric barrier is weakened, as after gastrectomy
  ([Erawijantari et al. 2020](https://doi.org/10.1136/gutjnl-2019-319188)); the *periodontal* module
  (*Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*) holds the classical
  colorectal-cancer genera. In public studies the periodontal module rose in colorectal cancer in both
  halves of the data ($t=3.95$ and $t=4.50$), but also in Crohn's disease and, in the held-out half, in
  Parkinson's disease: it is a recurrent signal, not a cancer-specific one. The upper-GI module rose in
  Crohn's disease, ulcerative colitis and *C. difficile* infection and not in colorectal cancer. One
  "oral score" would merge two signals that behave differently.
* **Means and typical samples can disagree, and both matter.** After gastrectomy, *Streptococcus* was
  higher in most patients (median 1.07 % against 0.30 %), yet the group means hardly differed (2.55 %
  against 1.98 %) because a few controls carried very large amounts. The flow measures how much
  abundance moved on average; the typical-sample test asks whether a typical patient carries more than
  a typical control. MicroFlow reports both and lists where they disagree.
* **Coherent versus scattered shifts.** When whole clades move together, look for a shared trait or
  niche (oxygen tolerance, bile-acid metabolism, mucosal association); when unrelated species move,
  think of species- or strain-specific biology. MicroFlow tests which one you have against the noise
  that your own design produces.
* **Location versus spread.** A disturbance can make communities more variable instead of moving them
  ([Zaneveld et al. 2017](https://doi.org/10.1038/nmicrobiol.2017.121)). The dispersion ratio separates
  the two.
* **Shared versus disease-specific.** Many reported disease markers are a generic response of the gut
  to disturbance ([Duvallet et al. 2017](https://doi.org/10.1038/s41467-017-01973-8)). The atlas
  comparison and the consensus of several comparisons separate "any disturbed gut" from what is specific.

---

## Frequently asked questions

**My overall p-value is 0.08. Is there no difference?**
"No difference shown" is not "no difference". Look at *Effect sizes and what this study could detect*:
it gives the estimated changes with intervals and the smallest change your sample size could detect.
Below about 50 samples per group, moderate shifts are often missed.

**Why are almost all genera a little lower in cases?**
Relative abundances sum to 100 %. If a few lineages gain a large share, all others lose a little. Read
the size of each change, not only its direction.

**Can I adjust for age, sex or BMI?**
Yes, list them under `covariates`. Mean tests adjust within each study; the typical-sample test uses
sex as a stratum and age or BMI as within-study thirds (tertiles).

**My samples come from several centres or sequencing runs.**
Put that column in `stratum`. Comparisons are then made only within each centre or run, so differences
between centres cannot become false signals. This matters: in a test on real profiles, labels that
were unevenly spread over studies gave a false signal 29 times out of 30 when the studies were pooled,
and never when they were used as strata.

**What does "possible technical signal" mean?**
A rare lineage that differs mainly in presence or absence between groups, the typical trace of reagent
contamination or of one processing batch. Check how those samples were extracted and sequenced before
interpreting it. A batch that changes *abundant* lineages and coincides with your groups cannot be told
apart from biology by any method; randomise samples across batches when you plan the study.

**I have 16S data. Is that fine?**
Yes. Convert it with `microflow convert`; 16S features are usually resolved to genus or family, and
MicroFlow analyses them at that resolution.

**Do I need an API key or a GPU?**
No. Only the optional LLM explanation (`[llm]` extra) needs an Anthropic API key.

---

## Inside the box (optional reading)

This section is for readers who want to know how each number is produced and why it can be trusted.
Every formula, null hypothesis and guarantee is written out in [`docs/v2/METHODS.md`](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/METHODS.md)
and matched to a function and a test; the last logic review is [`docs/v2/FINAL_REVIEW.md`](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/FINAL_REVIEW.md).

### Architecture: a deterministic core with optional interfaces

MicroFlow is modular. A statistical core computes every number; the ways in (command line, Python,
Colab, an LLM client) and the ways out (report, tables, plain-language text) only call the core or
read the files it writes. An LLM never computes or changes a number.

```mermaid
flowchart LR
  subgraph ENTRY["Ways in"]
    CLI["Command line"]
    API["Python API"]
    NB["Colab notebook"]
    MCP["MCP server for LLM clients"]
  end
  subgraph CORE["Deterministic core"]
    IO["io: read, convert, validate"] --> TAX["taxonomy: place on GTDB r226"]
    TAX --> ENG["engine: flows on the tree"]
    ENG --> INF["inference: permutation tests, FDR"]
    ENG --> ATL["atlas: comparison with disease flows"]
  end
  subgraph EXIT["Ways out"]
    RUN["run folder: tables + manifest"]
    REP["report.html"]
    TXT["plain-language summary"]
  end
  ENTRY --> CORE
  INF --> RUN
  ATL --> RUN
  RUN --> REP
  RUN --> TXT
  KIT["llm_kit: names for unusual tables"] -.->|"checked by microflow names check"| IO
```

### The logic in one table

Each design choice answers a specific way in which microbiome comparisons go wrong.

| Problem in real data | What MicroFlow does | Why that solves it |
|---|---|---|
| Hundreds of related species give hundreds of correlated p-values | works on the tree: a clade that moves as a whole is one branch | the unit of the answer is a lineage, at whatever depth the change lives |
| Studies, centres and batches differ more than cases and controls do | compares cases with controls only within each study, then pools | study differences cannot enter the estimate or the tests |
| Groups differ in size and spread; abundances are skewed | studentised permutation tests (HC3 standard errors) | calibrated for mean change without assuming normality or equal variance |
| A few samples with huge amounts hide what most samples do | a studentised rank test beside every mean test | detects shifts of the typical sample; disagreements are listed |
| Thousands of branches and taxa are tested | a label-blind prevalence filter, then Benjamini–Hochberg over branches and TreeBH down the taxonomy | the expected share of false discoveries stays at the chosen level |
| "Not significant" is read as "no effect" | intervals for every change and the minimum detectable effect | shows what the study could and could not see |
| Contamination looks like biology | flag for rare lineages that differ mainly in presence | points to processing problems before interpretation |
| A resemblance to a disease is over-read | calibrated atlas comparison, interpreted only after an overall difference | similarity is tested against your own data's noise |

### The mathematics, step by step

**1. Profiles as mass on a tree.** Every taxon is placed on the GTDB r226 tree: a species on its
tip, a taxon known only to genus on the common ancestor of that genus. Sample $s$ becomes a vector of
relative abundances $x_s$ on the tips ($\sum_i x_{si}=1$). For each branch $e$ with length $b_e$, the
*edge mass* $m_{se}=(Ax_s)_e$ is the total abundance below that branch ($A$ is the branch-by-tip
incidence matrix). Read $m_{se}$ as "how much of sample $s$ belongs to the lineage under branch $e$".

**2. Distance as transport.** Turning profile $x$ into profile $y$ by moving abundance along the tree
costs

$$
W_1(x,y)=\sum_e b_e\,\bigl\lvert\bigl(A(x-y)\bigr)_e\bigr\rvert ,
$$

the tree-Wasserstein distance, which equals unnormalised weighted UniFrac
([Evans & Matsen 2012](https://doi.org/10.1111/j.1467-9868.2011.01018.x)). Many transport plans
achieve this cost, but the *net flow* across each branch, $f=A(x-y)$, is unique. MicroFlow reports
that flow: positive on a branch means the lineage below it holds more abundance in $x$ than in $y$.

**3. Comparing groups within studies.** For a comparison with predictor $z$ (1 = case, 0 = control,
or a continuous value), study $k$ and optional covariates $c_s$, every branch follows

$$
m_{se}=\alpha_{ke}+\beta_e z_s+\gamma_{ke}^{\top}c_s+\varepsilon_{se}.
$$

Each study has its own baseline $\alpha_{ke}$ and its own covariate slopes, so only differences
*inside* studies inform $\beta_e$. The estimate is exact and conserves mass:

$$
\hat\beta=A\,\hat\beta^{\mathrm{tip}},\qquad
\hat\beta^{\mathrm{tip}}=\frac{\sum_k X_k^{\top}\tilde z_k}{\sum_k \tilde z_k^{\top}\tilde z_k},
$$

where $\tilde z_k$ is $z$ with the study mean and covariates removed. Without covariates this is the
average of the per-study case-minus-control differences, each study weighted by
$n_{1k}n_{0k}/n_k$ (Cochran–Mantel–Haenszel weights): large, balanced studies count more.

**4. Is the average change real? (mean tests).** Each branch gets
$t_e=\hat\beta_e/\widehat{\mathrm{SE}}_e$ with a heteroscedasticity-consistent (HC3) standard error.
Its reference distribution is not assumed: the labels are shuffled within each study $B=9{,}999$ times
(Freedman–Lane permutation of residuals when there are covariates), $t_e$ is recomputed each time,
and the p-value is the share of shuffles at least as extreme as the observed value. Dividing by the
standard error (*studentising*) keeps the test valid for mean change when groups differ in size and
spread. Beyond the range of the shuffles, a fitted generalised Pareto tail estimates very small p-values.

**5. Does the typical sample change? (rank tests).** Within each study, MicroFlow estimates the
*relative effect*

$$
p_k=P(X_{\mathrm{control}}<X_{\mathrm{case}})+\tfrac12P(X_{\mathrm{control}}=X_{\mathrm{case}}),
$$

the probability that a case sample carries more of the lineage than a control sample of the same
study ($p=0.5$: no tendency). Studies are combined with van Elteren weights
$w_k\propto n_{1k}n_{0k}/(n_k+1)$, and the statistic is studentised with the Brunner–Munzel variance
estimate:

$$
T=\frac{\sum_k w_k\hat p_k-\tfrac12}{\sqrt{\sum_k w_k^2\,\widehat{\operatorname{Var}}(\hat p_k)}} .
$$

Its p-value again comes from shuffling labels within studies. Because it is studentised, it stays
calibrated when the groups differ in spread (measured: 5.5 % false positives at the 5 % level, where
the unstudentised version used until 2.0 gave 16 %). Categorical covariates become extra strata;
continuous ones (age, BMI) are cut into thirds within each study.

**6. Is there any difference at all? (the overall decision).** Two summary tests look at all branches
at once: the size of the whole mean flow, $\lVert\hat\beta\rVert_{\mathrm{KR}}=\sum_e b_e\lvert\hat\beta_e\rvert$,
and a rank summary, $\sum_e b_e\lvert Z_e\rvert$. Both get permutation p-values, and the decision uses

$$
p_{\mathrm{overall}}=\min\{1,\;2\min(p_{\mathrm{mean}},p_{\mathrm{rank}})\}
$$

(Bonferroni). Doubling the smaller p-value keeps the false-positive rate of the decision at the
chosen level however the two tests depend on each other. Both tests ask whether the two groups'
profiles could come from one distribution, so they react to a shift and to a difference in spread;
the branch tests and the dispersion check tell which.

**7. Many branches, many taxa.** Branches present in fewer than 5 % of the samples are estimated but
not tested; this filter ignores the labels, so the tests stay exact. Branch p-values are controlled with
Benjamini–Hochberg (BH), with Benjamini–Yekutieli as a check that holds under any dependence. Taxa are
tested from phylum down to species with TreeBH (Bogomolov et al. 2021): a taxon's p-value combines the
branch p-values inside it (Simes), and the children of a taxon are examined only if the taxon itself
was selected.

**8. How big, and what could have been seen?** Every branch and module gets an interval
$\hat\beta_e\pm t_{1-\alpha/2,\nu}\,\widehat{\mathrm{SE}}_e$, significant or not, and a minimum detectable
effect at 80 % power,

$$
\mathrm{MDE}_e=(z_{1-\alpha/2}+z_{0.8})\,\widehat{\mathrm{SE}}_e .
$$

The report turns this into "a typical genus would need to rise about $x$-fold to be detected", and
notes that twice as many samples lower that limit by $1/\sqrt2\approx0.71$.

**9. Shape of the shift.** The *coherence*

$$
h=\frac{\sum_{e\ \mathrm{internal}} b_e\lvert f_e\rvert}{\sum_e b_e\lvert f_e\rvert}
$$

is high when related taxa move together. Because related taxa also vary together by chance, the
observed coherence is compared with the coherence that label-shuffled copies of *your own data*
produce, which makes the test exact under no association. The depth profile splits the shift by
taxonomic rank; the dispersion ratio compares the spread of cases and controls; the technical flag
marks rare lineages whose presence differs by a Fisher exact test after BH.

**10. Several comparisons and the atlas.** What several comparisons share is their
Kantorovich–Rubinstein median $g=\arg\min_g\sum_d w_d\lVert f^{(d)}-g\rVert_{\mathrm{KR}}$ (a linear
programme), and a branch shared by at least $u$ comparisons is tested by partial conjunction (valid
under any dependence). Your flow $f_u$ and an atlas flow $f_d$ are compared by the share of your shift
that points the atlas way,

$$
S=1-\frac{\min_{\lambda\ge0}\lVert f_u-\lambda f_d\rVert_{\mathrm{KR}}}{\lVert f_u\rVert_{\mathrm{KR}}}\in[0,1],
$$

with a p-value from shuffling your own labels within studies.

### Statistics at a glance

One significance level, $\alpha$ (default 0.05), is used for every decision; the false discovery rate
of branch and taxon lists equals it unless set separately.

| Question | Test | Null hypothesis | Guarantee |
|---|---|---|---|
| Is anything different between the groups? | mean and rank omnibus tests, combined by Bonferroni | profiles exchangeable within studies | exact without covariates; approximately exact with continuous covariates (Huh–Jhun rotation) |
| Which branches changed on average? | studentised permutation $t$ per branch, then BH | no mean change of the branch | valid for mean change under unequal spread (asymptotically); exact under exchangeability |
| Does the typical sample change? | studentised stratified rank test per branch, then BH | relative effect 1/2 | exact under exchangeability; asymptotically valid under unequal spread |
| Which taxa changed? | TreeBH with Simes node p-values; flat BY alongside | no mean change inside the taxon | selective FDR under positive dependence (PRDS); BY under any dependence |
| Did the oral-type modules move? | studentised permutation $t$ and rank test of the module | no change of the module | as for branches |
| How large is each change? | interval with HC3 standard error; minimum detectable effect | – | approximate (planning guide) |
| Is the shift clade-coherent? | design-calibrated coherence ratio | labels exchangeable within studies | exact |
| Is a branch shared by several comparisons? | directional partial conjunction | fewer than $u$ comparisons move it | valid under any dependence |
| Does my shift look like disease *d*? | explained share $S$, label permutation, BH over the atlas | my labels unrelated to my profiles | exact, conditional on the atlas |

---

## The reference atlas

The atlas holds, for each disease, the within-study flow estimated from public Metalog metagenomes
(faecal samples of adults, one sample per subject, studies with at least 5 cases and 5 controls,
MetaPhlAn 4 profiles placed on GTDB r226). Version 2.1 uses all eligible studies (`atlas_all_v2.1`,
5,614 samples):

| Disease | Studies | Samples | Overall difference in the atlas (KR omnibus) |
|---|---|---|---|
| Colorectal cancer | 13 | 1,835 | p = 0.0001 |
| Parkinson's disease | 10 | 1,746 | p = 0.0001 |
| *C. difficile* infection | 7 | 331 | p = 0.0001 |
| Crohn's disease | 5 | 545 | p = 0.0001 |
| Ulcerative colitis | 5 | 405 | p = 0.0001 |
| Type 2 diabetes | 4 | 575 | p = 0.0037 |
| Adenoma | 4 | 357 | p = 0.023 |
| HIV | 3 | 148 | p = 0.14 (no overall difference; comparisons are weak) |

`microflow setup --atlas` downloads it once and checks its SHA-256 before unpacking. The comparison
lists how many studies each entry rests on, warns below four (HIV), refuses to interpret a similarity
when your own data show no overall difference, and reports how many of your samples are also atlas
samples (a circular comparison). Under no true association it reported a spurious match in 4.5 % of
600 tests on held-out real data ([details](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/validation/ATLAS_NULL_CALIBRATION.md)). The
discovery-half atlas of version 2.0 (`atlas_discovery_v2.0`), used by the pre-specified held-out
analysis, is attached to the same release; to use it, set
`MICROFLOW_ATLAS_URL=https://github.com/dhkwnr97/MicroFlow/releases/download/v2.1.0/microflow_atlas_discovery_v2.0.tar.gz`,
`MICROFLOW_ATLAS_SHA256=15fc159252bf9813bd5aa71fa08e9ae748e5e584da847b76033ccf072240109a` and
`MICROFLOW_ATLAS_NAME=atlas_discovery_v2.0` before `microflow setup --atlas`. To rebuild the atlas from the Metalog downloads, run
`scripts/data/02_ingest_metalog.py` and `scripts/analysis/30_atlas.py --half all`
(files: [`docs/v2/INPUT_SPEC_v2.md`](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/INPUT_SPEC_v2.md), rule R-8). Atlas files carry the
ODbL-1.0 licence of Metalog.

---

## Validation

| Check | Result |
|---|---|
| Unit and property tests | Exact identities (weighted UniFrac = $W_1$ = the transport linear programme; mass conservation; the CMH identity) and agreement with reference implementations (statsmodels OLS with HC3, SciPy's Brunner–Munzel statistic, BH and BY, the official `biom-format` writer) |
| Mean tests | type I error 0.044–0.062 at the 5 % level with up to 8 covariates per study and unequal group variances |
| Rank tests | 0.055 at the 5 % level with a four-fold difference in spread and 15 vs 60 samples |
| Independent statistical review | two rounds by a reviewer who had not written the code; 2 critical, 5 major and 9 minor issues, all fixed ([METHODS §12–13](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/METHODS.md)) |
| Blinded end-to-end runs (3 rounds, 22 coded public datasets) | none of the 11 label-permuted datasets gave a signal, at the 1 % or the 5 % level (an implementation check: a correct permutation test rarely fires on permuted labels); no case group was ever named wrongly; every true dataset with at least 50 samples per group was detected (4 of 4); of the 7 smaller ones (21–42 per group), 2 were detected at the 5 % level, 2 were missed narrowly (p = 0.054 and 0.060) and 3 showed no signal ([results](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/validation/BLIND_RESULTS.md)) |
| Held-out analysis, internally pre-specified (hash-locked, not externally registered) | the periodontal module rose in colorectal cancer in the held-out studies ($t=4.50$, 1,039 samples, 6 studies); clade coherence held in 5 of 7 diseases ([results](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/prereg/CONFIRMATORY_RESULTS.md)) |
| Batches on real profiles (semi-synthetic) | study-confounded labels: 0/30 false signals with study strata, 29/30 when studies were pooled; a trace contaminant was flagged in 30/30 replicates with no other branch flagged ([details](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/validation/PAPER_ANALYSES_v2.1.md)) |
| Bundled examples (`examples/check_examples.py`) | three input formats give the planted answer and match the 2.1.1 reference outputs to within $10^{-4}$ |
| Atlas comparison under no association | spurious match in 27 of 600 tests (4.5 %, 95 % CI 3.0–6.5 %) |

---

## Limitations

* **Relative, not absolute.** Flows are changes in relative abundance. A change in total microbial load
  (after antibiotics or bowel preparation) appears as redistribution. Associations, not causes.
* **Small studies.** Below about 50 samples per group moderate shifts are often missed; the report
  gives the detection limits of your design.
* **Extreme heterogeneity.** With a 40-fold variance difference in small, skewed, unbalanced groups,
  branch-level mean tests are optimistic; the report warns when the dispersion ratio is above 2 or below 1/2.
* **Batches inside a study.** A processing batch that coincides with the groups is a real difference in
  the data and is reported as one; only trace contaminants are flagged.
* **Resolution.** Taxa known only to genus or family are analysed at that resolution; converted 16S
  names depend on the taxonomy used, and NCBI-style names rely on the NCBI → GTDB crosswalk.
* **Atlas.** The HIV entry rests on three studies and shows no overall difference; several public
  cohorts share samples with Metalog, so agreement with them tests robustness, not replication.

The full list: [`docs/v2/FINAL_REVIEW.md`](https://github.com/dhkwnr97/MicroFlow/blob/main/docs/v2/FINAL_REVIEW.md#4-limitations-that-remain).

---

## For programmers and LLM assistants

### Python

```python
import microflow.api as mf
from microflow.concepts.design import AnalysisSpec, ContrastSpec

ref = mf.load_reference()                                  # GTDB r226 (cached after the first call)
prof = mf.read_profiles("my_profiles.tsv", "my_samples.csv")
placement = mf.place(prof, ref)
spec = AnalysisSpec(contrasts=[ContrastSpec(
    name="CRC vs control", variable="disease", case_values=["CRC"],
    control_values=["control"], stratum="study")], alpha=0.05)
run_dir = mf.run(prof, spec, placement, "runs/first")
mf.report(run_dir)
```

### LLM assistants

`microflow serve` starts a Model Context Protocol server (`[mcp]` extra) with typed tools
(`mf_inspect_input`, `mf_design_suggest`, `mf_run_flow`, `mf_summarize_run`, `mf_top_clades`,
`mf_compare_atlas`, `mf_render_report`, `mf_explain`) for Claude Desktop and other clients. Every
number returned comes from the run files; the optional explanation step refuses causal language and
rejects any number that is not in the results.

### Public data to try

| Dataset | How to get it | What to expect |
|---|---|---|
| The bundled toy example | `examples/toy/` | a known, simulated answer |
| curatedMetagenomicData 3 (Bioconductor), e.g. colorectal cancer | R snippet below | periodontal genera higher in cancer |
| Metalog | [metalog.embl.de](https://metalog.embl.de) → *Download* (human metadata, `metaphlan4` profiles) | the source of the atlas (comparisons with it are circular) |
| HMP2 / IBDMDB | [ibdmdb.org](https://ibdmdb.org) → merged taxonomic profiles and `hmp2_metadata.csv` | IBD vs non-IBD; one sample per participant, site as stratum |
| Your own MetaPhlAn 4 run | `metaphlan sample.fq --input_type fastq -o sample_profile.txt` per sample | point MicroFlow at the folder |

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

Then: `microflow wizard crc_profiles.tsv --metadata crc_samples.csv --out crc_design.toml` (group
`study_condition`, stratum `study_name`) and `microflow analyze ...` as above.

### Development install

```bash
git clone https://github.com/dhkwnr97/MicroFlow.git && cd MicroFlow
uv venv -p 3.12 && source .venv/bin/activate && uv pip install -e ".[dev,mcp,formats]"
pytest -q -m "not data" && ruff check src tests scripts
```

Releases are tagged `vX.Y.Z` on `main`; the 1.x line is kept on the `v1` branch.

### Project layout

| Path | Role |
|---|---|
| `src/microflow/` | the package: `io` (readers, `convert`), `taxonomy`, `tree`, `engine`, `inference`, `confounders`, `atlas`, `report`, `viz`, `cli`, `agent`, `analyst` |
| `examples/` | a simulated example with a known answer |
| `notebooks/` | the Google Colab notebook |
| `llm_kit/` | instruction files for converting unusual tables with an LLM |
| `scripts/` | pipelines for the reference, the atlas, the validation and the paper analyses |
| `docs/v2/` | methods, final review, input specification, pre-specification records, validation records |
| `tests/` | unit, property and data tests |

---

## Citation

MicroFlow is described in a manuscript in preparation. Until then, please cite this repository and the
resources it builds on: GTDB ([Parks et al. 2021](https://doi.org/10.1093/nar/gkab776)), MetaPhlAn 4
([Blanco-Míguez et al. 2023](https://doi.org/10.1038/s41587-023-01688-w)), Metalog, and the
tree-Wasserstein framework ([Evans & Matsen 2012](https://doi.org/10.1111/j.1467-9868.2011.01018.x)).

## License

Code: MIT ([LICENSE.md](https://github.com/dhkwnr97/MicroFlow/blob/main/LICENSE.md)). Atlas data: ODbL-1.0. Reference data downloaded by
`microflow setup` keep their original licences. Changes between versions: [CHANGELOG.md](https://github.com/dhkwnr97/MicroFlow/blob/main/CHANGELOG.md).
