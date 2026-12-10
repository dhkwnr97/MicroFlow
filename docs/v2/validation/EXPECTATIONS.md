# Blinded end-to-end validation — pre-registered expectations

Written 2026-11-30, **before** any blinded dataset was analysed. The SHA-256 of this file is
recorded in `BLIND_LOG.md` before the analyses start; the file is not edited afterwards.

## Purpose

To check, as a naive user would run it, that MicroFlow v2 (i) reports **no** signal when there is
none, (ii) reports a signal when one is known to exist, (iii) points to the **right group** as the
disease group and to the **right lineages**, and (iv) places a dataset next to the right disease in
the atlas.

## Design

* Sources: public profiles already on disk, each in a different input format: cMD3 CRC (MetaPhlAn 3
  species counts, NCBI names), cMD3 IBD (MetaPhlAn 3 counts), Franzosa 2019 IBD (curated species
  table), HMP2/IBDMDB (MetaPhlAn 2 merged table, earliest sample per subject), Wang 2020 ESRD
  (curated species table).
* Every source yields two blinded datasets: the true labels, and labels permuted within study.
  Datasets get random codes; groups are recoded `A`/`B` with a random choice of which is the case
  group; sample identifiers are replaced; only the coded group, coded study and nothing else is kept.
  The key is written by a script to a file that is not opened until all calls are recorded.
* The analysis of each blinded dataset uses only the public CLI/API defaults (study strata, no
  covariates, B = 9,999) and the **discovery-half** Metalog atlas.
* Calls recorded per dataset before unblinding: signal present (yes/no); which coded group is the
  disease group; most similar atlas disease; the main lineages.

## Decision rules (fixed now)

| Call | Rule |
|---|---|
| Signal present | omnibus permutation $p\le0.01$ **and** at least one edge with BH $q\le0.05$ |
| Disease group | the group into which oral-associated genera (both modules) and facultative anaerobes (Enterobacteriaceae, Enterococcus, Streptococcus) move and from which butyrate producers (Faecalibacterium, Roseburia, Lachnospiraceae, Ruminococcaceae) move out; if this is ambiguous, the call is "undetermined" |
| Atlas match | the atlas disease with the largest calibrated explained share $S$ with $q\le0.05$; none if no $q\le0.05$ |
| Literature concordance | fraction of the expected directions below that the run reproduces among the taxa it reports as significant (TreeBH-selected taxa or BH-significant clades) |

## Pass criteria

1. Specificity: no permuted dataset is called "signal present" (allowing at most 1 of 5).
2. Sensitivity: every true-label dataset with $\ge 100$ samples per group is called "signal present".
3. Direction: the disease group is called correctly in at least 4 of the 5 true-label datasets, and never
   called wrongly with confidence (an "undetermined" call counts as a miss, not an error).
4. Atlas: CRC datasets match CRC or adenoma; IBD datasets match CD or UC; ESRD (not in the atlas) may
   match any disease or none, and this is reported, not scored.
5. Literature: concordance $\ge 0.7$ for each true-label dataset with a signal.

Datasets drawn from the same raw samples as Metalog (cMD3 CRC and IBD, HMP2, Franzosa) are not
independent of the atlas: for them the atlas test is one of **robustness to profiler and taxonomy
mapping** (MetaPhlAn 2/3 with NCBI names mapped by the genome crosswalk, against MetaPhlAn 4 SGBs),
not of external replication. This is stated with the results.

## Expected directions (disease relative to control)

| Disease | Expected higher in disease | Expected lower in disease | Source |
|---|---|---|---|
| CRC | *Fusobacterium*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas*, *Gemella*, *Solobacterium* (oral periodontal module) | carbohydrate-degrading Clostridiales (direction only; no named species in the core set) | [Wirbel 2019](https://doi.org/10.1038/s41591-019-0406-6); [Thomas 2019](https://doi.org/10.1038/s41591-019-0405-7) (not read in full) |
| IBD (CD) | *Escherichia*, *Mediterraneibacter* (*Ruminococcus gnavus* group), *Enterocloster* (*Clostridium clostridioforme*, *C. symbiosum*) | *Roseburia hominis*, *Dorea*, *Blautia* (*Ruminococcus obeum*), *Faecalibacterium* | [Franzosa 2018](https://doi.org/10.1038/s41564-018-0306-4); [Lloyd-Price 2019](https://doi.org/10.1038/s41586-019-1237-9) (not read in full) |
| IBD (UC) | *Bifidobacterium breve*, *Enterocloster* (*C. symbiosum*) | *Roseburia*, *Dorea*, *Blautia* | [Franzosa 2018](https://doi.org/10.1038/s41564-018-0306-4) |
| ESRD | *Eggerthella*, *Flavonifractor*, *Alistipes*, *Fusobacterium* | *Prevotella* (*P. copri*), *Roseburia*, *Faecalibacterium*, *Agathobacter* (*Eubacterium rectale*) | [Wang 2020](https://doi.org/10.1136/gutjnl-2019-319766) |
| PD (atlas only) | *Bifidobacterium*, *Lactobacillus* (incl. *Limosilactobacillus*, *Ligilactobacillus*), *Enterococcus*, *Streptococcus mutans*, *Actinomyces*, *Porphyromonas*, *Klebsiella*, *Escherichia* | *Faecalibacterium*, *Roseburia*, *Agathobacter*, *Blautia*, *Anaerostipes*, *Fusicatenibacter*, *Butyricicoccus*, *Prevotella* (*P. copri*) | [Wallen 2022](https://doi.org/10.1038/s41467-022-34667-x) |
| Shared across diseases | facultative anaerobes and oral-type genera | butyrate producers (Ruminococcaceae, Lachnospiraceae) | [Duvallet 2017](https://doi.org/10.1038/s41467-017-01973-8) (not read in full) |

GTDB r226 renames several NCBI genera (e.g. *Eubacterium rectale* → *Agathobacter*, *Ruminococcus
gnavus* → *Mediterraneibacter*, *Clostridium clostridioforme/symbiosum* → *Enterocloster*,
*Lactobacillus* split into several genera); concordance is scored on the GTDB names in this table.
