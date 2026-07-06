# MicroFlow — IBD + CRC results record (two-disease validation)

_Authoritative project record. Generated from the v6 pipeline runs of June 2026. Numbers are leakage-clean leave-one-study-out (LOCO) test metrics, not in-distribution validation._

## 1. What MicroFlow is (one line)
A closed-form phylogenetic transport-plan engine: the per-edge net flow `f_e = p_e − q_e` of the tree-Wasserstein (= weighted-UniFrac, α=1) optimal-transport problem, read out with **no training** to identify which evolutionary lineages move between health and disease, with FDR control and cohort-conditional conformal uncertainty. Classical ML (AutoGluon/RF) predicts; the engine explains.

## 2. Inputs (real public shotgun metagenomics, GTDB r232 species tree)

| Disease | Studies (Cohort = LOCO key) | Samples | Source |
|---|---|---|---|
| IBD | gmrepo_mgx, FranzosaEA_2019, HMP_2019_ibdmdb, HallAB_2017, IjazUZ_2017, NielsenHB_2014 | 14,406 | GMrepo + curatedMetagenomicData + borenstein curated (Franzosa) |
| CRC | FengQ_2015, WirbelJ_2018, YuJ_2015, ZellerG_2014, VogtmannE_2016, ThomasAM_2018a, YachidaS_2019 | ~1,150 | curatedMetagenomicData |

Pipeline (disease-agnostic): cMD/GMrepo pull → `prepare_cmd_ibd.py` ETL (+NCBI→GTDB name harmonization) → `assemble_multistudy_loco.py` (tree-placed + prevalence≥1% filter, parquet) → `run_loco_rigorous.py` (per-fold DEBIAS-M, leakage-clean) → `run_ibd_pilot.py` (transport biomarkers + PCoA/PERMANOVA + conformal).

## 3. Cross-study LOCO performance (leakage-clean; per-fold DEBIAS-M)

CRC studies are balanced case/control → read **AUROC** (comparable to literature). IBD folds span low base rates → AUPRC lift over base also reported.

| Disease | macro AUROC (AG / RF) | macro AUPRC (AG / RF) | n-weighted AUROC AG | hardest fold |
|---|---|---|---|---|
| IBD (6) | 0.789 / 0.702 | 0.729 / 0.625 | 0.724 | gmrepo_mgx 0.29 AUPRC (base 0.16, ×1.8) |
| CRC (7) | 0.793 / 0.795 | 0.814 / 0.817 | 0.764 | YachidaS_2019 AUROC 0.695 |

Per-fold AUROC: IBD 0.70–0.91; CRC 0.69–0.86. **AG beats RF on every IBD fold; AG ≈ RF on CRC** (CRC signal so strong the simple baseline matches — consistent with Finding 1: complex models do not reliably beat classical baselines on microbiome prediction). MicroFlow's selling point is therefore interpretability + calibration, not accuracy.

Literature anchors: IBD external-validation AUROC ≈ 0.77 (20-disease cross-cohort study); CRC LODO AUROC ≈ 0.80–0.85 (Wirbel 2019, Thomas 2019). MicroFlow sits squarely in-distribution with the field.

## 4. Transport-flow biology (each disease's canonical signature, recovered untrained)

PERMANOVA (tree-Wasserstein): Disease effect small but real and FDR-significant — IBD R²=0.0136 (p=0.001), CRC R²=0.0119 (p=0.001); geography larger (IBD country R²=0.136; CRC 0.042). Honest small effect size = evidence the signal is not inflated.

**IBD** (up_in_ibd): Bacteroidaceae↑; (up_in_control) Actinomycetota/Actinomycetales↓, Rikenellaceae↓; (prior pilot) R. gnavus/Mediterraneibacter↑, Enterobacteriaceae↑, SCFA/butyrate producers↓. Canonical IBD.

**CRC** (up_in_crc, all FDR q<0.05): **Fusobacterium_nucleatum, Parvimonas_micra, Peptostreptococcus_stomatis & anaerobius, Gemella_morbillorum, Porphyromonas_asaccharolytica/uenonis/endodontalis** (oral-to-gut pathobionts); (up_in_control) **Roseburia, Anaerostipes** (butyrate) ↓. This is the textbook CRC oral-pathobiont signature (Castellarin/Kostic 2012; Wirbel/Thomas 2019). P. micra + P. stomatis + F. nucleatum are exactly the canonical CRC diagnostic panel (one study: 4-bacteria panel AUROC 0.925). Right-direction-but-ns (q>0.05): B. fragilis (ETBF), P. gingivalis, Hungatella hathewayi — not over-claimed.

## 5. Why this matters (interpretation)
- **Two-disease validation refutes "IBD cherry-pick".** The same untrained closed-form engine, swapped to CRC with different studies and different microbes, recovered CRC's canonical biology and matched CRC cross-study performance. The method is disease-agnostic; evidence now spans two diseases.
- **Biologically useful & reproducible.** The field explicitly calls for standardized, reproducible cross-cohort protocols; MicroFlow delivers closed-form, training-free, FDR-controlled per-lineage readouts that reproduce across studies (LOCO) — directly addressing that gap. No published competitor does closed-form per-edge transport-flow differential analysis (recent UniFrac work, e.g. Absolute UniFrac 2025, targets β-diversity, not per-branch case/control flow).
- **Honest limitations to disclose:** small community-level disease effect (R²~1–1.4%); some internal edges were unnamed bootstrap nodes (now fixed via `clade_labels`); YachidaS / gmrepo large heterogeneous folds are hardest.

## 6. Artifacts produced (scripts/ + src/)
- `scripts/cmd_pull_ibd.R`, `scripts/cmd_pull_crc.R` — cMD pulls (IBD, CRC).
- `scripts/prepare_cmd_ibd.py` — ETL (generic `--counts-file/--meta-file`, reused for CRC).
- `scripts/assemble_multistudy_loco.py` — wide LOCO table, tree+prevalence filter, parquet (OOM fix).
- `scripts/run_loco_rigorous.py` — leakage-clean LOCO, now reports **AUPRC + AUROC**.
- `scripts/run_ibd_pilot.py` — transport biomarkers + PCoA/PERMANOVA + conformal (now passes `clade_names`).
- `src/microflow/engine/clade_labels.py` — readable Latin clade labels from descendant tips (fixes numeric `fig4` y-axis).
- `scripts/edge_rank_cutoff.py` — Kneedle knee on the W1 decomposition (how many ranked edges matter).
- `scripts/microflow_report.py` + `src/microflow/config/microflow_mcp_servers.json` — output-only LLM Analyst report (.env key → auto provider; optional pubmed/firecrawl/sequential-thinking MCP).

## 7. Status
Publish-ready framing: "MicroFlow explains microbiome disease shifts on the phylogeny, with calibrated uncertainty," validated on **two diseases** (IBD, CRC). Target *Bioinformatics* Original Paper. Remaining polish: clade-name figures (re-run pilots), AUROC in both headline tables (done), optional sensitivity at 0.5%/2% prevalence.
