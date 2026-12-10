# 04 LOOP: convert, check, fix, stop

The conversion is an iteration between the assistant (proposes) and MicroFlow (checks). The checks
are deterministic; the assistant only fixes the rows they flag.

```mermaid
flowchart LR
  A[Assistant: converted.tsv + mapping.tsv] --> B[microflow names check]
  B --> C{Unknown names?}
  C -- yes --> D[Paste check.tsv back; assistant fixes only those rows]
  D --> B
  C -- no --> E[microflow validate + microflow map]
  E --> F{Stop criteria met?}
  F -- no --> D
  F -- yes --> G[microflow wizard / analyze]
```

## Commands for the user

```bash
microflow names check converted.tsv -o check.tsv
microflow validate converted.tsv --metadata samples.csv
microflow map converted.tsv --metadata samples.csv -o placement.tsv
```

`placement.tsv` lists, for every feature, the rank at which it was placed (`resolved_rank`) and its
mean abundance; MicroFlow also prints how much abundance was placed per sample.

## Prompt for round 1

```text
Follow 01_CONTEXT.md, 02_HARNESS.md, 03_SKILL_gtdb_conversion.md and 04_LOOP.md.
Convert the attached table. The GTDB r226 genus vocabulary is attached as gtdb_r226_genus.tsv.
```

## Prompt for round k

```text
Round k. Here is check.tsv (and the validate / map messages). Fix only the rows that are flagged.
Do not change any other row. Return the full converted.tsv and mapping.tsv again with the
column-sum check.
```

## Stop criteria (all must hold)

| Criterion | Where to read it |
|---|---|
| 0 lineages with unknown names | `microflow names check` summary line |
| column sums unchanged for every sample | the assistant's sum check; recompute one sample yourself |
| at least 90% of the abundance placed in every sample (or the reason is understood, e.g. many fungi) | `microflow validate` / `microflow map` messages |
| most abundance resolved to genus or deeper for shotgun data, to family or deeper for 16S data | `resolved_rank` in `placement.tsv` |
| no low-confidence row among the 20 most abundant features | `mapping.tsv` |

Stop after 3 rounds even if a criterion fails: rows that are still uncertain should stay at the
higher rank. Fewer, correct names give a valid analysis; more, guessed names do not.

## Hand-over

```bash
microflow wizard converted.tsv --metadata samples.csv --out design.toml
microflow analyze converted.tsv --metadata samples.csv --design design.toml --out runs/my_study
```

Keep `mapping.tsv` and the last `check.tsv` with the run folder: they document how the names were
obtained.
