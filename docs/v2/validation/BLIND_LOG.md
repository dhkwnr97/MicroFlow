# Blinded validation log

| Step | Time (UTC) | Record |
|---|---|---|
| Expectations written | 2026-11-30 | docs/v2/validation/EXPECTATIONS.md sha256 f78b05d1cf243e6977e5b0c4bfcce24fe3f3c7b9d7901dd1ce430da4ab501a79 |
| Blinded datasets prepared | 2026-11-30 | 10 datasets D01–D10; key file runs/blind/.key.json sha256 00b075d42a3b841e9f667779d4595bc993ecfc522c7f402e8a58a46c23bfaf72 (not opened) |
| Atlas for comparison | 21:54 | runs/atlas_discovery_v2.0/atlas (Metalog discovery half, B = 9,999) |
| Blinded analyses started | 21:54 | scripts/validation/run_blind.py, CLI defaults, B = 9,999; atlas null B = 999 |
| Blinded analyses restarted | 22:06 | after engine speed-ups and the empty-sample fix (the first attempt stopped at D01 on a validation error); no outputs were read |
| Calls recorded | 22:52 | docs/v2/validation/BLIND_CALLS.md sha256 0d4be3af0ffeb322d6eb4ee0e12b245ab2b870f6fbc1802f6c7002999b89621b |

## Round 2

| Step | Time (UTC) | Record |
|---|---|---|
| Round 1 unblinded and scored | 2026-11-30 | `BLIND_RESULTS.md`; two engineering fixes followed (METHODS §12, row 18) |
| Expectations written | 2026-11-30 04:05 | docs/v2/validation/EXPECTATIONS_ROUND2.md sha256 9dc35bcb11a90e35d005735a32376e67c32da60536b2453614af5ca94fc518a3 |
| Blinded datasets prepared | 2026-11-30 04:07 | 6 datasets R01–R06; key file runs/blind_r2/.key.json sha256 dfa5313d312e63e24bc80982b8b4ddd1733dd6502a0a4ad7dcdd5a53a897d205 (not opened). Baseline filtering left 22 per group for the IBS source (pre-registered: 24) |
| Atlas for comparison | 04:10 | runs/atlas_discovery_v2.0/atlas rebuilt with the fixed engine (Metalog discovery half, B = 9,999; 342 s); the pre-fix build is kept as runs/atlas_discovery_v2.0_prefix |
| Blinded analyses started | 04:10 | scripts/validation/run_blind.py --blind runs/blind_r2, CLI defaults, B = 9,999; atlas null B = 999 |
| Blinded analyses stopped | 04:11 | stopped after the first dataset to apply a final engine change (untested hypotheses leave their TreeBH family; METHODS §5); the printed one-line summary of R01 (omnibus p = 0.88, 0 branches, best atlas match CD) was seen; nothing else was read; outputs deleted |
| Blinded analyses restarted | 04:12 | same command, all six datasets, final engine (164 tests passing) |
| Analyses finished | 04:30 | runs/blind_r2/calls_input.tsv |
| Calls recorded | 04:31 | docs/v2/validation/BLIND_CALLS_ROUND2.md sha256 7199978fba890220a0e387854b391e80ea6348540020fbcd61e345c6e2b890d5 |
| Key opened | 04:32 | runs/blind_r2/.key.json, sha256 verified against the value logged at preparation |

## Round 3

| Step | Time (UTC) | Record |
|---|---|---|
| Expectations written | 05:40 | docs/v2/validation/EXPECTATIONS_ROUND3.md sha256 314c3e7df44bf867d58dd01fa14bf563832903a57537df0e019267d751789633 |
| Blinded datasets prepared | 05:40 | 6 datasets T01–T06 (42, 66, 84 samples in pairs); key runs/blind_r3/.key.json sha256 7ad07a1f16798975ad4b5507bf68d9722ca1d115b3fea5f50379d0dfab7e5506 (not opened) |
| Blinded analyses started | 05:40 | run_blind.py --blind runs/blind_r3 --atlas runs/atlas_discovery_v2.0_final/atlas; engine with rows 18–21 and the co-primary rule; 172 tests passing |
| Calls recorded | 05:42 | docs/v2/validation/BLIND_CALLS_ROUND3.md sha256 58d72639442ac5a60e496097115806d3160c19ce3ea874bebecd3ac5d764d40c |
| Key opened | 05:42 | runs/blind_r3/.key.json, sha256 7ad07a1f16798975ad4b5507bf68d9722ca1d115b3fea5f50379d0dfab7e5506 (logged at preparation: 7ad07a1f…) |
| Key verified | 05:42 | sha256 matches the value logged at preparation |
| Pre-registration locked | 05:47 | docs/v2/prereg/LOCK.md |
