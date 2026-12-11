# CLAUDE.md — MicroFlow v2

<!-- blueprint: v2 · last_reviewed: 2026-11-30 · owner: Han -->
<!-- CLAUDE.md and AGENTS.md have identical content; edit both together. -->

## What MicroFlow v2 is
A Python package and CLI that tells a microbiome researcher **which evolutionary lineages gain or lose
relative mass** between groups (disease vs control, before vs after, a continuous exposure), with
calibrated statistics, and how that shift compares with a public atlas of disease shifts. Users are
biologists who have a profile table and metadata but little computing experience.

Core object: the **phylogenetic transport flow** $\hat\beta=A\hat\beta^{\mathrm{tip}}$ on the GTDB r226 tree —
the within-study transport regression whose KR norm is the tree-Wasserstein (= weighted UniFrac)
distance. Headline biology (paper): the phylogenetic architecture of oralization across diseases.
Methods reference: `docs/v2/METHODS.md`. Plan: `docs/v2/MICROFLOW_V2_PRD.md`. Input formats:
`docs/v2/INPUT_SPEC_v2.md`. Decisions: `docs/v2/adr/`.

## Layout
| Path | Role |
|---|---|
| `src/microflow/tree` | Newick parser, preorder `Tree`, pruning |
| `src/microflow/taxonomy` | GTDB r226 reference, SGB→GTDB, NCBI→GTDB crosswalk, placement, name vocabulary and checks (`names`) |
| `src/microflow/io` | format detection and readers (MetaPhlAn 3/4, mOTUs, GMrepo, generic), `convert` (BIOM, QIIME 2, ASV + taxonomy, Kraken 2, Bracken, GTDB-Tk), bundle, validator, Metalog |
| `src/microflow/engine` | `TransportSpace`, transport regression, consensus LP, architecture, nosology, cross-fitting |
| `src/microflow/inference` | permutations (Freedman–Lane), GPD tails, BH/BY, partial conjunction, TreeBH, null models |
| `src/microflow/confounders` | ATC drug flags, depth, predicted load |
| `src/microflow/analyze.py` | one-call analysis of a design (`prepare`, `analyze_many`) |
| `src/microflow/results.py` | run folder writer/reader |
| `src/microflow/atlas` | atlas package build, load, comparison with permutation calibration |
| `src/microflow/report`, `viz` | self-contained HTML report, tree figures, plain-language narrative |
| `src/microflow/cli`, `agent`, `analyst` | Typer CLI, design wizard, MCP server, optional LLM explanation with guardrails |
| `scripts/data`, `scripts/analysis`, `scripts/validation` | numbered pipelines (data ingestion, atlas, benchmark, paper analyses 6x) and validation (blinded rounds, atlas null calibration) |
| `llm_kit/` | four instruction files for converting other formats with an LLM (checked by `microflow names check`) |
| `notebooks/` | Google Colab notebook for users without a local installation |
| `legacy/v1/` | v1 code kept for reference; never import |
| `microflow_data/` | data (untracked): `raw/` read-only, `reference/` derived caches |
| `runs/` | run outputs (untracked) |

## Commands
- Environment: `uv venv && uv pip install -e ".[dev,mcp]"`
- Fast tests: `uv run pytest -q -m "not data"`; data tests: `uv run pytest -q -m data`
- Lint: `uv run ruff check src tests`
- CLI: `microflow --help`
- Releases: bump `version` in `pyproject.toml` and `src/microflow/version.py`, update `CHANGELOG.md`,
  tag `vX.Y.Z` on `main` (the release workflow builds; PyPI publishing needs trusted publishing or a
  manual `twine upload`). `main` = latest release; `v1` = the 1.x line. PyPI name: `microflow-bio`.

## Rules (not suggestions)
1. **Statistics are fixed by `docs/v2/METHODS.md`.** Any change to an estimator, null or correction
   updates that file and its tests in the same change, and is listed in METHODS §12 if it departs from the PRD.
2. **Never modify `microflow_data/raw/**`.** Derived data go to `microflow_data/reference/` or `interim/`.
3. **No commits or pushes without Han's explicit approval.** Never commit `.env` or other secrets.
4. **Report flows, not couplings.** The edge flow is unique; the optimal coupling is not.
5. **Compositional language.** Results are changes in *relative* mass; "all clades increased" is impossible.
   Association, not causation. Predicted microbial load is a sensitivity covariate, not a correction.
6. **Cohort/study identity is a stratum, never a predictor.** Permutations stay within strata.
7. **Confirmatory hypotheses (H-1–H-3) are tested only on data not used for exploration**, per the
   pre-registration; exploratory runs are labelled as such in their manifest.
8. Every reported number must come from a run file; the analyst LLM may not introduce numbers.
9. Use Context7 for library APIs; prefer widely used packages (numpy, scipy, pandas, pyarrow, duckdb, pydantic, typer).

## Gotchas (`YYYY-MM-DD: symptom → cause → fix`)
- 2026-11-29: KR-median stage-2 LP infeasible on real data → solver tolerance at large scale → rescale flows, relative slack 1e-7.
- 2026-11-30: $C_\tau$ looked "less concentrated than random" on real data → $C_\tau$ measures few-tip concentration; deep coherent shifts lower it → test coherence with the design-calibrated null.
- 2026-11-30: N2 null conditioned away a planted clade effect → strata were built from pooled (case+control) abundance → use control-group abundance.
- 2026-11-30: GPD p-values combined with MC p by `min` → biased low → the accepted GPD estimate replaces the MC value.
- 2026-12-10: van Elteren branch tests rejected 0.16 at nominal 0.05 under unequal spread → the score tests exchangeability, not p = 1/2 → studentised stratified Brunner–Munzel statistic (METHODS 4.4a).
- 2026-12-10: SILVA 138 taxonomy strings start with `d__` like GTDB → treating them as GTDB lineages mis-places informal groups → `io.convert.detect_style` decides; never assume `d__` means GTDB.
- 2026-12-10: names from memory are wrong for r226 (e.g. `p__Bacillota_A` no longer exists; `s__Prevotella copri` does) → check every converted name with `microflow names check`.
