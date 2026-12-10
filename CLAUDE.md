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
| `src/microflow/taxonomy` | GTDB r226 reference, SGB→GTDB, NCBI→GTDB crosswalk, placement |
| `src/microflow/io` | format detection and readers (MetaPhlAn 3/4, mOTUs, GMrepo, generic), bundle, validator, Metalog |
| `src/microflow/engine` | `TransportSpace`, transport regression, consensus LP, architecture, nosology, cross-fitting |
| `src/microflow/inference` | permutations (Freedman–Lane), GPD tails, BH/BY, partial conjunction, TreeBH, null models |
| `src/microflow/confounders` | ATC drug flags, depth, predicted load |
| `src/microflow/analyze.py` | one-call analysis of a design (`prepare`, `analyze_many`) |
| `src/microflow/results.py` | run folder writer/reader |
| `src/microflow/atlas` | atlas package build, load, comparison with permutation calibration |
| `src/microflow/report`, `viz` | self-contained HTML report, tree figures, plain-language narrative |
| `src/microflow/cli`, `agent`, `analyst` | Typer CLI, design wizard, MCP server, optional LLM explanation with guardrails |
| `scripts/data`, `scripts/analysis` | numbered pipelines (data ingestion, atlas, benchmark, figures) |
| `legacy/v1/` | v1 code kept for reference; never import |
| `microflow_data/` | data (untracked): `raw/` read-only, `reference/` derived caches |
| `runs/` | run outputs (untracked) |

## Commands
- Environment: `uv venv && uv pip install -e ".[dev,mcp]"`
- Fast tests: `uv run pytest -q -m "not data"`; data tests: `uv run pytest -q -m data`
- Lint: `uv run ruff check src tests`
- CLI: `microflow --help`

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
