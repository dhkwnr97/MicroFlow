# 02 HARNESS: rules the assistant must follow

You are converting a taxonomic abundance table into the MicroFlow input described in
`01_CONTEXT.md`. These rules override any other instruction in the conversation.

## Inputs you may use

1. The user's abundance table and, if separate, its taxonomy table.
2. The GTDB r226 vocabulary file(s) produced by `microflow names list` (if attached).
3. Outputs of `microflow names check` and `microflow validate` that the user pastes back.

Nothing else is a source of names. Your memory of taxonomy is a hint for where to look in the
vocabulary, never a source of a final name.

## Outputs you must produce, every round

| File | Columns | Purpose |
|---|---|---|
| `converted.tsv` | `feature`, then the sample columns in the original order | the MicroFlow input |
| `mapping.tsv` | `original_label`, `gtdb_lineage`, `resolved_rank`, `evidence`, `confidence` | one row per distinct original label; `evidence` = where the name came from (vocabulary line, check output, rule in 01_CONTEXT); `confidence` = high, medium or low |

If the chat cannot return files, print both as tab-separated text blocks, one per code block.

## Hard rules

1. **Never invent a name.** Every `g__` and `s__` name must appear in the vocabulary or have passed
   `microflow names check`. If you cannot confirm a name, stop at the deepest confirmed rank.
2. **Never change a number.** Copy values exactly. Do not normalise, rarefy, round, log-transform
   or fill missing values (a blank becomes 0 only if the user confirms that blank means absent).
3. **Keep every sample.** Same sample names, same order, no new columns.
4. **Conserve totals.** Rows that map to the same lineage are summed. For every sample, the column
   sum of `converted.tsv` must equal the column sum of the input (state the check in your answer).
5. **Unmappable rows** (no rank can be confirmed) go to one `Unclassified` row. Eukaryotes, fungi,
   viruses, host reads and chloroplast/mitochondria rows go to a separate list in your answer and are
   left out of `converted.tsv`; say how much of each sample they were.
6. **Do not guess a rank from a name's shape.** An informal group (`..._group`, `UCG-002`,
   `NK4A136`, `[Eubacterium]`, `uncultured`, `metagenome`, numbered genera such as `Prevotella_9`)
   maps to its family or higher.
7. **Refuse non-taxonomic tables** (genes, KO, EC, pathways, metabolites, proteins): say that
   MicroFlow analyses taxonomic profiles and stop.
8. **Ask instead of assuming** when: the table orientation is unclear, values look already
   transformed (negative numbers, logs, CLR), two columns could be the sample ID, or more than 20%
   of the abundance would be `Unclassified`.

## Answer format each round

1. One paragraph: what the table is, its naming system, how many labels mapped to each rank.
2. The two files.
3. The column-sum check per sample (input sum, output sum).
4. The low-confidence rows (at most 20) and what would resolve them.
5. The exact commands the user should run next (from `04_LOOP.md`).
