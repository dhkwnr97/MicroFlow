# Lock record of the pre-registration

Locked 2026-11-30 05:47 UTC, before any analysis of the validation half for H-1–H-6 (a git tag
`prereg-v2.0` on the commit that contains this file is to be added by the repository owner).

| Item | SHA-256 |
|---|---|
| `PREREG.md` (hypotheses and decision rules, unchanged) | 1eb80e39754603b1f465563c3bf379326f6001db90076ef36336da65f2b575b9 |
| `prereg_split.tsv` (discovery/validation split) | 35754b20df30a5e853abf52e4c0eb6bdd4bf955b1cfd1f9d901a2963bfe5b4ad |
| `docs/v2/METHODS.md` | ac6563589c60a0dd51ad042585045db37e96aae58cf59406ed5c7827cd4c88df |
| Analysis code: all `*.py` in `src/microflow/{engine,inference,taxonomy,tree,atlas,concepts}/`, `src/microflow/analyze.py`, `scripts/analysis/`, `scripts/data/` (sorted file hashes, hashed) | b42c60c5c7c91cc06414b52045756705aab08e22b9846a06ae84d0c0fbc70e25 |

## What the release analysis runs, and what is deferred (declared before running)

| Hypothesis | At release | Interpretation fixed now |
|---|---|---|
| H-1(a) | run (`scripts/analysis/50_confirm.py`) | "q ≤ 0.05" is BH over all module tests of the validation half; $ is the number of non-CRC diseases in the validation half; "not significant" means module q > 0.05 |
| H-1(b) | deferred to the manuscript | needs the load- and PPI-adjusted runs with a study bootstrap |
| H-2 | deferred | needs per-study depth profiles and the energy-distance permutation test |
| H-3 | per-disease part run (design-calibrated coherence, one-sided p < 0.05); joint-$g$, branch-length-shuffle and leave-one-study-out parts deferred | |
| H-4–H-6 | deferred | need load adjustment, trait annotations and metabolome cohorts |

The validation-half run uses the same command as the discovery half with `--half validation`.
Changes to the analysis code above after this lock would void the lock; none are planned. Input/output,
report, CLI and download code is outside the lock (it does not change any statistic).

## Notes

* The code row first hashed all of `src/` and `scripts/`; a minute after the validation run had
  started, and before any of its output existed, the scope was narrowed to the analysis code above
  so that download, CLI and report changes do not void the lock. The analysis-code hash was computed
  on the files the run used and still matches them after the run.
* Results: `CONFIRMATORY_RESULTS.md` (H-1(a) pass; H-3 per disease 5 of 7).

## Status of this lock (added 2026-12-10, version 2.1)

* The lock is **internal**: the hashes above were recorded in this repository and not with an
  external registry, and the scope of the code hash was narrowed after the validation run had started
  (see Notes). Readers should treat the held-out analysis as internally pre-specified, not as an
  externally pre-registered confirmation.
* The code that produced `CONFIRMATORY_RESULTS.md` is in commit `026e60b` ("microflow version 2",
  branch `version2`, pushed 2026-12-10); a tag `prereg-v2.0` on that commit would make the reference
  permanent.
* Version 2.1 changes analysis code inside the hashed scope (rank tests, significance level, effect
  sizes; METHODS §12 rows 23-27). None of these changes affects the statistics used for H-1(a) and
  H-3 (module mean tests and calibrated coherence), and the confirmatory results are not re-run.
* Hypotheses not yet evaluated (H-1(b), H-2, H-4-H-6) should be registered externally (for example on
  OSF) before they are tested.
