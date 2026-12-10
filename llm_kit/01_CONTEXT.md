# 01 CONTEXT: converting a microbiome table to GTDB names for MicroFlow

Give this file, `02_HARNESS.md`, `03_SKILL_gtdb_conversion.md` and `04_LOOP.md` to a chat assistant
(ChatGPT, Claude, Gemini) together with your table, then say: "Follow the four MicroFlow files and
convert my table." This is the route for formats that `microflow convert` does not read.

## When to use this kit

| Your file | What to do |
|---|---|
| MetaPhlAn 2/3/4, curatedMetagenomicData, mOTUs, GMrepo, GTDB lineage tables | none: `microflow analyze` reads them directly |
| BIOM, QIIME 2 `table.qza` + `taxonomy.qza`, ASV/OTU table + taxonomy (SILVA, Greengenes, Greengenes2, RDP, DADA2), Kraken 2 reports, Bracken outputs, GTDB-Tk + CoverM | `microflow convert` (no LLM needed) |
| Any other taxonomic abundance table (other classifiers, lab spreadsheets, LIMS exports, tables with custom names) | this kit |
| Gene, KO, EC, pathway, metabolite, protein or qPCR tables | not convertible: MicroFlow needs a taxonomic profile |

## What MicroFlow needs (the target)

One tab-separated file, UTF-8, with a header row.

| Column | Content |
|---|---|
| first column, header `feature` | a GTDB lineage: rank prefixes `d__`, `p__`, `c__`, `o__`, `f__`, `g__`, `s__`, joined by `;`, from domain down to the deepest rank you are sure of |
| one column per sample | the original numbers, unchanged (counts, percentages or fractions; MicroFlow rescales each sample) |
| last row, optional | `Unclassified`: the sum of everything that cannot be named at any rank |

Example rows:

```text
feature	S01	S02
d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Phocaeicola;s__Phocaeicola vulgatus	1520	88
d__Bacteria;p__Bacillota;c__Clostridia;o__Lachnospirales;f__Lachnospiraceae;g__Blautia_A	310	45
d__Bacteria;p__Bacillota;c__Clostridia;o__Lachnospirales;f__Lachnospiraceae	77	12
Unclassified	40	9
```

MicroFlow places each row at the deepest name that exists in GTDB release 226. A row that stops at a
family is analysed as "somewhere in that family", which is correct and safe. A wrong genus is not safe.

## GTDB r226 naming facts that matter

| Topic | Rule | Checked examples (exist in r226) |
|---|---|---|
| Phylum names | GTDB names, not the older NCBI ones | `p__Bacillota` (not Firmicutes; in r226 Clostridia are also in Bacillota), `p__Bacteroidota`, `p__Pseudomonadota` (not Proteobacteria), `p__Actinomycetota`, `p__Verrucomicrobiota` |
| Letter suffixes | `_A`, `_B`, ... are different genera or species, never typos | `g__Blautia` and `g__Blautia_A` both exist; `s__Blautia_A obeum`, `s__Ruminococcus_B gnavus` |
| Species | `Genus epithet` with one space; the genus part includes its suffix | `s__Agathobacter rectalis`, `s__Clostridioides difficile` |
| Renamed species | use the GTDB name only when you have it from the vocabulary file or from `microflow names check` | NCBI *Bacteroides vulgatus* is `s__Phocaeicola vulgatus`; *Lactobacillus rhamnosus* is `s__Lacticaseibacillus rhamnosus`; *Clostridium difficile* is `s__Clostridioides difficile` |
| Names that do not exist in r226 | stop one rank higher | `f__Prevotellaceae` (GTDB puts these genera in Bacteroidaceae), `s__Bacteroides vulgatus`, `s__Eubacterium rectale` |
| Placeholder names | GTDB uses codes such as `g__CAG-41`, `s__Blautia_A sp000432175`; they are valid only if they are in the vocabulary | |

Do not trust memory for any of these: GTDB changes between releases (for example, *Prevotella copri*
is a valid r226 species name although later releases may rename it). The vocabulary file and the
check command decide.

## Files MicroFlow can give the assistant

| Command (run in your terminal) | What it gives |
|---|---|
| `microflow names list --rank genus -o gtdb_r226_genus.tsv` | every r226 genus with its full lineage (attach it to the chat) |
| `microflow names list --rank family -o gtdb_r226_family.tsv` | the same for families (smaller) |
| `microflow names check converted.tsv -o check.tsv` | which names do not exist in r226 and where each row will be placed |
| `microflow validate converted.tsv --metadata samples.csv` | whether samples, values and metadata fit together |
