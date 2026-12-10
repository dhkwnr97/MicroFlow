---
name: gtdb-name-conversion
description: Convert a taxonomic abundance table (any classifier or lab format) into a GTDB r226 lineage table for MicroFlow, without inventing names and without changing numbers. Use with 01_CONTEXT.md, 02_HARNESS.md and 04_LOOP.md.
---

# GTDB name conversion for MicroFlow

## Procedure

1. **Read the table.** Find the sample columns, the feature column and any taxonomy column(s).
   Decide the orientation (features x samples or samples x features). Record the per-sample column
   sums of the original values.
2. **Classify the content.** Taxonomic profile: continue. Anything else: stop (harness rule 7).
3. **Identify the naming system** from the strings:

   | Pattern | System | Treatment |
   |---|---|---|
   | `D_0__`, `D_5__`, or `d__` with `uncultured`, `_group`, `UCG-` | SILVA | NCBI-like names; informal groups go up one or more ranks |
   | `k__Bacteria; p__Firmicutes; ... s__copri` (epithet only) | Greengenes 13_8 | species = genus + epithet; old phylum names |
   | `d__` with `_A`/`_B` suffixes, `sp000...` placeholders | GTDB or Greengenes2 | names may already be valid; still check against r226 |
   | Kingdom / Phylum / ... / Genus columns | RDP or DADA2 | build the lineage from the columns |
   | plain `Genus species` names or NCBI taxids | NCBI | translate with the vocabulary; renamed taxa are common |
   | `k__...|s__...|t__SGB...` | MetaPhlAn | do not convert; MicroFlow reads it directly |

4. **Work on distinct labels, not rows.** Build the list of distinct taxonomy strings; map each once.
5. **Map each label** from the deepest rank upward:
   - species: keep only if `s__Genus epithet` is in the vocabulary (or passed the check);
   - genus: keep only if `g__Name` is in the vocabulary; note GTDB splits (a name with and without a
     letter suffix) and pick the suffix-free genus only if the vocabulary lineage matches the family
     given in the input; otherwise stop at the family;
   - family, order, class, phylum: same test; take the higher ranks from the vocabulary lineage of
     the deepest confirmed name, not from the input (input phylum names are often outdated).
6. **Write `mapping.tsv`** with evidence and confidence for every distinct label.
7. **Apply the mapping** to every row, sum rows with the same lineage, add `Unclassified`.
8. **Self-check** before answering: column sums equal; sample names and order unchanged; no lineage
   contains a name absent from the vocabulary; every `s__` name starts with the genus written in its
   `g__`.
9. **Answer** in the harness format and hand over to the loop.

## Confidence

| Level | Meaning |
|---|---|
| high | exact name in the vocabulary and the input lineage agrees at family level |
| medium | exact name in the vocabulary, but the input family or order differs (renamed or moved taxon) |
| low | stopped at a higher rank because the deeper name could not be confirmed |
