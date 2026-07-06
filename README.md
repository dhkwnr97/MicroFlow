<!-- MicroFlow — repository front page. Math: GitHub renders $...$ / $$...$$ via MathJax (\tag supported). Diagram: Mermaid v11. -->

# MicroFlow

**An agent-callable microbiome toolkit built around one mathematical object: the closed-form phylogenetic transport-plan engine.**

Given two microbial communities on a phylogeny (e.g. *disease* vs *healthy*), MicroFlow reads out — **in closed form, with no training** — the per-edge net mass flow `f_e = p_e − q_e` of the tree-Wasserstein (= weighted-UniFrac) optimal-transport problem. This says *which evolutionary lineages move between health and disease, by how much, and in which direction*, with FDR control and cohort-conditional conformal uncertainty.

> Prediction is done by classical ML (AutoGluon / RandomForest). **MicroFlow's contribution is the explanation**, not the accuracy: it reproduces field-level cross-study performance while adding a calibrated, training-free, per-lineage readout that other methods do not provide.

Validated on **two independent diseases** (IBD and colorectal cancer) via leave-one-study-out (LOCO): each recovers its *canonical* literature signature from the same untrained engine.

---

## Table of contents

- [Key idea in one diagram](#key-idea-in-one-diagram)
- [Results (IBD + CRC)](#results-ibd--crc)
- [Method, math & statistics](#method-math--statistics)
- [Data sources](#data-sources)
- [Install](#install)
- [Full pipeline — IBD (step by step)](#full-pipeline--ibd-step-by-step)
- [Full pipeline — CRC (step by step)](#full-pipeline--crc-step-by-step)
- [Outputs & how to read the figures](#outputs--how-to-read-the-figures)
- [Automated LLM report (.env + MCP)](#automated-llm-report-env--mcp)
- [Repository layout](#repository-layout)
- [Scope, limitations & citation](#scope-limitations--citation)

---

## Key idea in one diagram

```mermaid
flowchart TD
    subgraph RAW["Raw data (immutable: data/raw/**)"]
        GTDB["GTDB r232 reference tree"]
        CMD["curatedMetagenomicData (shotgun species)"]
        FRAN["Franzosa 2019 (borenstein curated)"]
        GMR["GMrepo (16S bridge, optional)"]
    end
    subgraph PREP["Preprocessing to processed/"]
        TREE["prepare_gtdb_tree.py : species-labeled newick + species_to_leaf"]
        ETL["prepare_*.py : long abundance + metadata, NCBI to GTDB name harmonization"]
        ASM["assemble_multistudy_loco.py : wide table, tree-placed + prevalence filter, parquet"]
    end
    subgraph ENGINE["Closed-form engine + statistics"]
        DEB["per-fold DEBIAS-M (leakage-safe)"]
        TW["tree-Wasserstein W1 + per-edge flow f_e"]
        FDR["within-cohort permutation + BH-FDR"]
        PHILR["PhILR balances (features)"]
    end
    subgraph EVAL["Evaluation + outputs"]
        LOCO["LOCO AUROC / AUPRC (AutoGluon vs RandomForest)"]
        CONF["cohort-conditional conformal (coverage, abstention)"]
        FIG["fig3 / fig4 / fig5 / fig6 + transport_flow.parquet"]
        REP["LLM report via .env key + MCP tools"]
    end
    GTDB --> TREE
    CMD --> ETL
    FRAN --> ETL
    GMR --> ETL
    TREE --> ASM
    ETL --> ASM
    ASM --> DEB --> TW --> FDR --> PHILR
    PHILR --> LOCO
    PHILR --> CONF
    TW --> FIG
    FDR --> FIG
    LOCO --> REP
    FIG --> REP
```

---

## Results (IBD + CRC)

Leakage-clean **leave-one-study-out (LOCO)**: every fold refits DEBIAS-M and the classifier on `D \ {held-out study}` only, then tests on the held-out study. Numbers below are held-out **test** metrics (not in-distribution validation).

| Disease | Studies | Samples | macro AUROC (AG / RF) | macro AUPRC (AG / RF) | AG vs RF |
|---|---:|---:|---|---|---|
| IBD | 6 | 14,406 | **0.789** / 0.702 | 0.729 / 0.625 | AG wins every fold |
| CRC | 7 | ~1,150 | **0.793** / 0.795 | 0.814 / 0.817 | tied (strong signal) |

CRC per-fold AUROC (AutoGluon): Feng2015 0.849, Wirbel2018 0.864, Yu2015 0.832, Zeller2014 0.818, Vogtmann2016 0.768, Thomas2018a 0.724, Yachida2019 0.695. IBD per-fold AUROC spans ~0.70–0.91.

**Literature anchors** (cross-study): IBD external AUROC ≈ 0.77; CRC LODO AUROC ≈ 0.80–0.85 — MicroFlow sits in-distribution with the field. AUROC is the headline for CRC (balanced case/control); AUPRC is judged against per-fold base rate, not 0.5.

**Biology recovered untrained (FDR `q < 0.05`):**

| Disease | up in disease | up in control |
|---|---|---|
| IBD | Bacteroidaceae; *R. gnavus*; Enterobacteriaceae | Actinomycetota / Actinobacteria; SCFA (butyrate) producers |
| CRC | *Fusobacterium nucleatum*, *Parvimonas micra*, *Peptostreptococcus stomatis/anaerobius*, *Gemella morbillorum*, *Porphyromonas* spp. (oral-to-gut pathobionts) | *Roseburia*, *Anaerostipes* (butyrate) |

The CRC hits *Parvimonas micra* + *Peptostreptococcus stomatis* + *Fusobacterium nucleatum* are exactly the canonical CRC diagnostic panel. The same engine, swapped to a different disease and different studies, returns each disease's textbook signature — strong evidence the readout reflects real biology, not study artifacts.

> PERMANOVA on the tree-Wasserstein distance gives a small-but-significant disease effect (IBD `R² = 0.0136`, CRC `R² = 0.0119`, both `p = 0.001`). The honest small effect size is itself evidence the signal is not inflated.

---

## Method, math & statistics

**Ground metric.** On a rooted phylogeny with edge (branch) lengths `b_e`, let `Γ(e)` be the leaves below edge `e`. For a relative-abundance vector the cumulative mass below `e` is

$$ p_e \;=\; \sum_{j \in \Gamma(e)} p_j \tag{1} $$

Evans & Matsen (2012) show that **weighted UniFrac equals the tree-Wasserstein-1 distance**:

$$ W_1^{T}(P,Q) \;=\; \sum_{e} b_e \,\bigl\lvert p_e - q_e \bigr\rvert \tag{2} $$

**The contribution: the per-edge transport flow.** The full optimal coupling on a tree is non-unique, but the *net signed flow across each edge* is uniquely determined by mass conservation:

$$ f_e \;=\; p_e - q_e \tag{3} $$

with `f_e > 0` meaning the lineage below `e` is enriched in the source (e.g. disease) and `f_e < 0` depleted. Compositional closure makes the root-children flows sum to zero (so "every clade increased" is impossible):

$$ \sum_{e \,\in\, \text{root-children}} f_e \;=\; 0 \tag{4} $$

Each edge's contribution to the distance is `w_e`, and these contributions decompose the whole distance exactly:

$$ w_e \;=\; b_e \,\lvert f_e \rvert, \qquad \sum_e w_e \;=\; W_1^{T}(P,Q) \tag{5} $$

**Biomarker effect size.** For case set `C` and control set `H`, the observed per-edge effect is the difference of mean edge masses:

$$ \hat f_e \;=\; \frac{1}{\lvert C \rvert}\sum_{i \in C} p_e^{(i)} \;-\; \frac{1}{\lvert H \rvert}\sum_{i \in H} q_e^{(i)} \tag{6} $$

**Significance (cohort-aware).** Labels are permuted **within each cohort** (the analogue of stratified PERMANOVA on UniFrac), preserving per-cohort prevalence. With `B` permutations and `+1` smoothing:

$$ \hat p_e \;=\; \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left[\, \lvert f_e^{(b)} \rvert \,\ge\, \lvert \hat f_e \rvert \,\right]}{B + 1} \tag{7} $$

Multiplicity is controlled across edges by Benjamini–Hochberg:

$$ q_{(k)} \;=\; \min_{m \ge k}\, \frac{m}{\text{rank}(m)}\; p_{(m)} \tag{8} $$

**Features.** PhILR balances are the single feature coordinate — isometric log-ratio (ilr) on the tree, so each coordinate `y_ℓ` is a normalized log-contrast between the two child clades of internal node `ℓ`:

$$ y_{\ell} \;=\; \sqrt{\frac{n_{\ell}^{+}\,n_{\ell}^{-}}{\,n_{\ell}^{+} + n_{\ell}^{-}\,}}\;\, \ln \frac{g\!\left(\text{clade}_{\ell}^{+}\right)}{g\!\left(\text{clade}_{\ell}^{-}\right)} \tag{9} $$

where `g(·)` is the geometric mean and `n^{±}` the tip counts of each child clade. (CLR is an ablation control only.)

**Cross-study leakage safeguard (DEBIAS-M).** Multiplicative per-cohort bias factors are fit on **training cohorts only**, frozen, then applied transductively to the held-out cohort — its labels never enter the fit. Cohort identity is never a model feature (it would leak disease prevalence).

**Evaluation estimand.** The reported number is the expected generalization to an unseen study:

$$ \mathbb{E}_{c}\!\left[\, \mathrm{AUROC}\big(f_{D \setminus c},\, c\big) \,\right], \qquad \mathbb{E}_{c}\!\left[\, \mathrm{AUPRC}\big(f_{D \setminus c},\, c\big) \,\right] \tag{10} $$

estimated by averaging over held-out studies `c`. For AUPRC the per-fold random baseline is the prevalence (base rate), so AUPRC is read as lift over base rate, not vs 0.5.

**Community-level effect size (PERMANOVA).** From the pseudo-`F` on the tree-Wasserstein distance with `g` groups and `N` samples:

$$ R^{2} \;=\; \frac{(g-1)\,F}{(g-1)\,F + (N-g)} \tag{11} $$

**Conformal calibration.** Cohort-conditional (Mondrian) split conformal targets marginal coverage `1 − α`; reported with per-cohort empirical coverage and the abstention (non-singleton prediction set) curve.

**How many lineages matter (edge-rank cutoff).** Ranking edges by `w_e` and normalizing the cumulative-contribution curve `S(k)` to `[0,1]`, the Kneedle knee is the rank that maximizes the distance above the diagonal chord:

$$ k^{\*} \;=\; \arg\max_{k}\; \Bigl( S(k) - \tfrac{k-1}{\,n-1\,} \Bigr) \tag{12} $$

reported alongside the discrete second-difference (max-curvature) point and the 50/80/90/95 % cumulative-`W_1` ranks (`scripts/edge_rank_cutoff.py`).

---

## Data sources

| Source | Use | Link |
|---|---|---|
| GTDB r232 (`bac120`) | reference phylogeny (199,923 tips) | https://gtdb.ecogenomic.org |
| curatedMetagenomicData (Bioconductor) | shotgun species profiles (IBD + CRC cohorts) | https://waldronlab.io/curatedMetagenomicData/ |
| Franzosa et al. 2019 (borenstein-lab curated) | IBD shotgun (not in cMD v3+) | https://github.com/borenstein-lab/microbiome-metabolome-curated-data |
| GMrepo | 16S abundance bridge (engineering / smoke) | https://gmrepo.humangut.info |

Method references: Evans & Matsen 2012 (weighted UniFrac = Wasserstein); Silverman et al. 2017 (PhILR); DEBIAS-M (Austin et al. 2025); Tibshirani et al. 2019 (weighted conformal); Satopää et al. 2011 (Kneedle); Wirbel et al. 2019 & Thomas et al. 2019 (CRC meta-analyses).

> `data/raw/**` is immutable provenance (SHA-256 recorded). Transforms only ever write to `data/processed/<step>/`. `manifest/*.toml` are content-hashed; never hand-edited.

---

## Install

```bash
# Python core (CPU; the closed-form engine needs no deep-learning stack)
uv sync                       # installs everything in [project.dependencies], incl. AutoGluon + MCP

# (only for the optional OT-CFM generator, NOT needed for any result here)
# uv sync --extra generative

# R side, only for pulling curatedMetagenomicData (cMD):
#   conda create -n Microflow_env -c bioconda -c conda-forge bioconductor-curatedmetagenomicdata r-dplyr
conda activate Microflow_env

uv run microflow --version    # sanity check
```

Requirements: Python ≥ 3.11, `uv`, ~16–32 GB RAM (the n×n map matrix is the heaviest object; the engine itself is light). GPU not required.

### First run — sanity check on toy data (no downloads)

The repo ships a tiny toy dataset so you can confirm the install before pulling any real data:

```bash
uv run microflow --version
# schema-check the shipped toy inputs (10 OTUs, wide layout) — pure validator, no tree/model needed
uv run microflow validate -a examples/data/toy_abundance.csv -m examples/data/toy_metadata.csv
```

A green `validation OK` means the install and the I/O layer are wired correctly; now fetch the real data.

### Getting the data (first-time users)

On disk the data root is **`microflow_data/`** (the diagram and notes above write it as `data/` for brevity). Nothing under it is version-controlled — you regenerate or download it:

| Source | Download into | How |
|---|---|---|
| GTDB r232 tree | `microflow_data/processed/gtdb_tree/` | `uv run python scripts/prepare_gtdb_tree.py --release latest --domain bac120` → builds `gtdb_bac120_species.nwk` + `species_to_leaf.parquet` (~19 MB; the one artifact worth attaching to the GitHub Release) |
| curatedMetagenomicData (IBD / CRC) | `microflow_data/raw/cmd/`, `…/cmd_crc/` | `Rscript scripts/cmd_pull_ibd.R` / `scripts/cmd_pull_crc.R` (needs the `Microflow_env` conda R env) |
| Franzosa 2019 (IBD) | `microflow_data/raw/franzosa/` | download `species.counts.tsv` + `metadata.tsv` from the borenstein-lab repo (see the Data sources table), then run `scripts/prepare_franzosa.py` |
| GMrepo 16S bridge (optional) | `microflow_data/raw/16s/gmrepo/` | GMrepo species-abundance export, then `scripts/prepare_gmrepo_gtdb_species.py` |

Then follow the per-disease pipelines below.

---

## Full pipeline — IBD (step by step)

```bash
# ===========================================================================
# IBD: GMrepo + curatedMetagenomicData + Franzosa 2019  ->  cross-study LOCO
# All commands run from the repo root. The GTDB tree is shared by both diseases.
# ===========================================================================
conda activate Microflow_env          # R env for the cMD pull; uv handles Python

# --- 0) Build the species-labeled GTDB tree (ONCE, shared by IBD & CRC) ------
# Long-running (download + relabel, minutes). This repo already ships the output
# under microflow_data/processed/gtdb_tree/ ; rerun only to refresh the release.
uv run python scripts/prepare_gtdb_tree.py --release latest --domain bac120

# --- 1) Per-cohort raw -> processed (long abundance + metadata) --------------
# 1a) curatedMetagenomicData IBD studies (R): writes microflow_data/raw/cmd/
Rscript scripts/cmd_pull_ibd.R
uv run python scripts/prepare_cmd_ibd.py --data-root microflow_data --out cmd_ibd_v1

# 1b) Franzosa 2019 (download species.counts.tsv + metadata.tsv from the
#     borenstein-lab repo into microflow_data/raw/franzosa/ first), then:
uv run python scripts/prepare_franzosa.py --data-root microflow_data

# 1c) GMrepo 16S bridge (needs the raw GMrepo species table in data/raw/16s/gmrepo/)
uv run python scripts/prepare_gmrepo_gtdb_species.py     # -> processed/gmrepo_gtdb_species_v1

# --- 2) Assemble the multi-STUDY wide table (LOCO key = Cohort = study) -------
# Applies tree-placed + label-blind prevalence>=1% filter, writes compact parquet
# (this is the memory-safe step that avoids the 56k-feature dense matrix).
uv run python scripts/assemble_multistudy_loco.py --data-root microflow_data \
  --cohorts gmrepo_gtdb_species_v1,cmd_ibd_v1,franzosa_ibd_v1 \
  --out ibd_shotgun_multistudy_v1 --group-column Disease

# --- 3) Leakage-clean LOCO (per-fold DEBIAS-M; reports AUPRC + AUROC) ---------
uv run python scripts/run_loco_rigorous.py --data-root microflow_data \
  --cohort ibd_shotgun_multistudy_v1 \
  --tree microflow_data/processed/gtdb_tree/gtdb_bac120_species.nwk \
  --tree-identity "GTDB r232" \
  --group-column Disease --positive-label ibd --cohort-column Cohort \
  --min-per-class 10 --time-limit 600

# --- 4) Pilot: transport-flow biomarkers + PCoA/PERMANOVA + conformal ---------
# Emits transport_flow.parquet (readable clade names), fig3/4/5/6, permanova.json.
uv run python scripts/run_ibd_pilot.py --data-root microflow_data \
  --cohort ibd_shotgun_multistudy_v1 \
  --tree microflow_data/processed/gtdb_tree/gtdb_bac120_species.nwk \
  --tree-identity "GTDB r232" --held-out gmrepo_mgx \
  --group-column Disease --positive-label ibd \
  --cohort-column Cohort --population-column country --max-map-samples 2000

# --- 5) How many lineages matter (Kneedle knee on the W1 decomposition) -------
uv run python scripts/edge_rank_cutoff.py \
  --flow runs/ibd_shotgun_multistudy_v1_pilot/transport_flow.parquet --q-max 0.05

# --- 6) Automated LLM report (reads outputs READ-ONLY; see .env + MCP below) --
uv run python scripts/microflow_report.py \
  --run-dir runs/ibd_shotgun_multistudy_v1_pilot \
  --positive-label ibd --negative-label control \
  --cohort-summary "GMrepo + cMD + Franzosa IBD shotgun studies; leave-one-study-out."
```

---

## Full pipeline — CRC (step by step)

```bash
# ===========================================================================
# CRC: 7 curatedMetagenomicData shotgun studies  ->  cross-study LOCO.
# Reuses the IBD pipeline verbatim; only the data pull + label differ.
# (Assumes step 0, the GTDB tree, is already built from the IBD path.)
# ===========================================================================
conda activate Microflow_env

# --- 1) Pull CRC studies from cMD (R) -> microflow_data/raw/cmd_crc/ ----------
Rscript scripts/cmd_pull_crc.R

# --- 2) ETL (reuse the IBD ETL; just point at the CRC files) -----------------
uv run python scripts/prepare_cmd_ibd.py --data-root microflow_data \
  --cmd-dir microflow_data/raw/cmd_crc \
  --counts-file cmd_crc_counts_species.tsv --meta-file cmd_crc_metadata.csv \
  --out cmd_crc_v1 --group-column Disease --positive-label crc

# --- 3) Assemble (single multi-study source; same filter + parquet) ----------
uv run python scripts/assemble_multistudy_loco.py --data-root microflow_data \
  --cohorts cmd_crc_v1 --out crc_shotgun_multistudy_v1 --group-column Disease

# --- 4) Leakage-clean LOCO (AUPRC + AUROC; --positive-label crc) --------------
uv run python scripts/run_loco_rigorous.py --data-root microflow_data \
  --cohort crc_shotgun_multistudy_v1 \
  --tree microflow_data/processed/gtdb_tree/gtdb_bac120_species.nwk \
  --tree-identity "GTDB r232" \
  --group-column Disease --positive-label crc --cohort-column Cohort \
  --min-per-class 10 --time-limit 600

# --- 5) Pilot: transport biomarkers + PCoA/PERMANOVA + conformal -------------
uv run python scripts/run_ibd_pilot.py --data-root microflow_data \
  --cohort crc_shotgun_multistudy_v1 \
  --tree microflow_data/processed/gtdb_tree/gtdb_bac120_species.nwk \
  --tree-identity "GTDB r232" --held-out YachidaS_2019 \
  --group-column Disease --positive-label crc \
  --cohort-column Cohort --population-column country --max-map-samples 2000

# --- 6) Edge-rank cutoff -----------------------------------------------------
uv run python scripts/edge_rank_cutoff.py \
  --flow runs/crc_shotgun_multistudy_v1_pilot/transport_flow.parquet --q-max 0.05

# --- 7) Automated LLM report --------------------------------------------------
uv run python scripts/microflow_report.py \
  --run-dir runs/crc_shotgun_multistudy_v1_pilot \
  --positive-label crc --negative-label control \
  --cohort-summary "7 cMD CRC shotgun studies (FRA/AUT/CHN/DEU/USA/ITA/JPN); leave-one-study-out."
```

---

## Outputs & how to read the figures

Each pilot run writes to `runs/<cohort>_pilot/`:

| Artifact | Meaning |
|---|---|
| `transport_flow.parquet` | every edge: `clade_name`, `f_e`, `direction`, `b_e`, `w_e`, permutation `p`, BH `q` |
| `fig3_decomposition.png` | cumulative `W_1 = Σ w_e` vs edges ranked by contribution — the scree-like curve; the knee (Eq. 12) is where added lineages stop buying distance |
| `fig4_biomarkers.png` | top clades by `w_e`. **Red bar = up in case (disease), `f_e > 0`; blue bar = up in control, `f_e < 0`.** Bar length = `w_e`; `q` annotated |
| `fig5_abstention.png` | conformal abstention rate vs target coverage `1 − α`. Each dot = one tested confidence level (e.g. 0.80 / 0.90 / 0.95); higher demanded coverage → more abstention |
| `fig6_pcoa_permanova.png` | PCoA on the tree-Wasserstein distance + PERMANOVA `R²` (Eq. 11) for Disease vs geography |
| `manifest.toml` | content-hashed reproducibility record |

LOCO metrics land in `runs/<cohort>_loco_rigorous/loco_rigorous_{auprc.csv,summary.json}` (now carrying both `auprc_*` and `auroc_*`).

> If `fig4` shows numeric y-labels (`0.0`, `8.0`), they are GTDB internal-node bootstrap values. `src/microflow/engine/clade_labels.py` (wired into `run_ibd_pilot.py`) replaces them with readable Latin names from descendant tips — rerun the pilot to regenerate named figures.

### Inspecting raw clade membership (`inspect_clade.py`)

The figures and `transport_flow.parquet` name each lineage with a GTDB label
(`f__Peptoniphilaceae`, `Fusobacterium_nucleatum`) and, for an unnamed internal
clade, only **three example species plus a count** (`unnamed clade (64 spp.: …, +61)`).
`scripts/inspect_clade.py` opens the *full* membership those labels stand for — it
reads the processed tree table (`species_to_leaf.parquet`, one row per GTDB species:
`gtdb_species`, full `gtdb_taxon` lineage, `representative_accession`) directly, so
no pipeline rerun is needed. Depends only on `pandas` + `pyarrow` (core deps); CPU,
no tree parsing.

**Modes**

| Mode | Answers | Reads |
|---|---|---|
| `--taxon <clade>` | *Which species sit inside this clade?* — any rank `d/p/c/o/f/g`, or a bare name | `species_to_leaf.parquet` |
| `--species <name>` | *Is this species in the tree, and what is its full lineage / accession?* | `species_to_leaf.parquet` |
| `--list <rank>` | *What taxa exist at this rank, and how many species does each hold?* | `species_to_leaf.parquet` |
| `--flow <parquet>` | *Show every ranked transport-flow edge with `f_e / w_e / q`* (figures show only the top) | `runs/<run>/transport_flow.parquet` |

**Usage — step by step**

```bash
# 1) help / all options
uv run python scripts/inspect_clade.py --help

# 2) every species under a clade — e.g. the Coprobacter genus flagged up_in_crc
uv run python scripts/inspect_clade.py --taxon g__Coprobacter

# 3) a whole family, written to CSV (supplementary-table friendly)
uv run python scripts/inspect_clade.py --taxon f__Barnesiellaceae --out barnesiellaceae_clade.csv

# 4) find a species and show its full lineage + representative accession
uv run python scripts/inspect_clade.py --species "Fusobacterium nucleatum"

# 5) list every family by species count (swap f for d|p|c|o|g)
uv run python scripts/inspect_clade.py --list f --top 20

# 6) re-rank a run's flow edges (ALL of them) with FDR q, then expand any clade above
uv run python scripts/inspect_clade.py \
  --flow runs/crc_shotgun_multistudy_v1_pilot/transport_flow.parquet --top 20 --q-max 0.05
```

Every mode also accepts `--out FILE.csv` (full, untruncated result) and `--tree-dir` (if the tree lives elsewhere).

**When to reach for it**

| Situation | How |
|---|---|
| `fig4` / `transport_flow` shows `unnamed clade (… +61)` and you want the **other 61 species**, not just the three examples | read an example species with `--species`, then `--taxon` that genus/family |
| A literature marker (e.g. *Fusobacterium nucleatum*) — confirm it is **in the GTDB reference** and read its exact lineage / accession before citing | `--species` |
| Deciding interpretation granularity — how many species a family spans, or which families dominate the reference | `--list` |
| You need the **complete** biomarker list with FDR `q` (figures print only the top-k lineages) for a supplement or re-analysis | `--flow … --out edges.csv` |
| Stating a compositional result correctly — a flow is always *against* a sister clade; list both sides' members before writing "up/down" | `--taxon` on each side |
| Building a paper supplementary table of clade↔species membership | any mode `+ --out FILE.csv` |

> **Reference vs run.** `--taxon` / `--species` / `--list` describe the **GTDB reference tree** — run-independent, same answer every time. `--flow` is **run-specific**. Note that an `unnamed clade` edge's *exact* members are that run's pruned-tree descendants; `--taxon g__… / f__…` enumerates the clade from the **reference** tree (a superset of the pruned edge) — usually what you want for interpretation, but not byte-identical to the edge.

---

## Automated LLM report (.env + MCP)

`scripts/microflow_report.py` builds a report **from already-computed results, read-only** — it never alters the biology, math, statistics, or any output file. It assembles the fixed results, then (optionally) lets an agent call your MCP servers to ground them.

1. Put a foundation-model key in `./.env` (provider auto-detected; Gemini default):

```bash
# .env
GEMINI_API_KEY=...
MICROFLOW_GEMINI_MODEL=gemini-2.5-flash-lite
# or ANTHROPIC_API_KEY=... / OPENAI_API_KEY=...
```

2. Register the MCP servers you want in `src/microflow/config/microflow_mcp_servers.json` (stdio JSON, schema mirrors `claude_desktop_config.json`). Each user picks their own — e.g. `simple-pubmed` (literature concordance), `tavily-remote-mcp` / `firecrawl-mcp` (web/community context), `sequential-thinking` (deeper reasoning):

```json
{
  "mcpServers": {
    "simple-pubmed": { "command": "python", "args": ["-m", "mcp_simple_pubmed"],
                       "env": { "PUBMED_EMAIL": "you@example.com", "PUBMED_API_KEY": "" } },
    "sequential-thinking": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-sequential-thinking"] }
  }
}
```

3. Run step 6/7 above. The agent (`src/microflow/reporting/agent_report.py`) wires those servers as PydanticAI toolsets, calls them while writing, and saves `runs/<run>/report/analyst_report.md` (+ `context.md` recording the fixed inputs). Use `--no-mcp` for the structured, PMID-validated path with no tool calls.

---

## Repository layout

```
src/microflow/
  engine/        # tree-Wasserstein distance, transport flow f_e, clade_labels, biomarkers, tree
  features/      # PhILR balances
  preprocessing/ # DEBIAS-M wrapper (leakage-safe)
  downstream/    # AutoGluon + RandomForest, conformal (Mondrian/weighted), SHAP, LOCO
  map/           # PCoA / PERMANOVA / UMAP-on-UniFrac
  analyst/       # LLM-as-Analyst (providers, MCP client, citation invariants, 3-step runner)
  reporting/     # figures_v6, assemble, agent_report (MCP-tool-using composer), html/pdf
  config/        # secrets (.env), microflow_mcp_servers.json
scripts/         # raw->processed ETL, assemble, run_loco_rigorous, run_ibd_pilot, edge_rank_cutoff, microflow_report, inspect_clade
data/raw/**      # immutable provenance      data/processed/**  # transforms
runs/            # per-run outputs (figures, parquet, manifests, reports)
intfiles/        # internal records (e.g. results_ibd_crc_summary.md)
```

---

## Scope, limitations & citation

- **Single distance object:** α = 1 weighted UniFrac everywhere (the mass-conservation read of `f_e` requires it).
- **Report `f_e`, not the coupling `π`** — only the net edge flow is unique on a tree.
- **Honest limitations:** community-level disease effect is small (`R² ≈ 1–1.4 %`); large heterogeneous folds (GMrepo, Yachida) are the hardest; complex models do not reliably beat classical baselines on prediction (so accuracy is not the claim).
- **Flow-Matching (OT-CFM) is an optional, gated extension** justified only on few-step efficiency + fairness, never accuracy; no core result depends on it.
- **Research use only.** The disease→health flow is an intervention *design target / hypothesis*, not a validated or causal result.

If you use MicroFlow, please cite the engine result (weighted UniFrac = tree-Wasserstein, Evans & Matsen 2012) together with this repository. License: MIT.
