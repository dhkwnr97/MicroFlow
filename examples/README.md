# Examples

`toy/` holds a small **simulated** case-control dataset (120 samples, two studies, 129 real GTDB r226
species with their MetaPhlAn 4 SGB identifiers) in two input formats, and `toy_16s/` holds the same
samples as a 16S amplicon study (ASV table + SILVA 138 taxonomy), so that you can try MicroFlow in a
minute and know what the answer should be.

## Check your installation in one command

```bash
python examples/check_examples.py          # about 1-2 minutes; needs `microflow setup` once
```

It needs MicroFlow 2.1.1 or later (`pip install -U microflow-bio`). It converts the 16S example, runs all three examples and prints `PASS` or `FAIL` for each check:
the 120 samples are read, an overall difference is found, the genera called higher in CRC are exactly
the five planted ones, the butyrate producers are lower, the *Prevotella* batch is ignored, no warning
is raised, the report is written, and **the selected clades and their effect sizes match the
reference outputs in `expected/`** (to within $10^{-4}$). It ends with `All checks passed.` and exit
status 0, or with the number of failed checks and exit status 1. Add `--keep` to keep the run folders
(`examples_check/<example>/report.html`).

| Example | Input | Extra step |
|---|---|---|
| `toy_metaphlan4` | `toy/profiles_metaphlan4_merged.tsv` | none |
| `toy_gtdb_lineages` | `toy/profiles_gtdb_lineages.tsv` | none |
| `toy_16s_silva` | `toy_16s/asv_table.tsv` + `toy_16s/taxonomy.tsv` | `microflow convert` (SILVA names → GTDB r226) |

### Reference outputs (`expected/`)

Written from version 2.1.1 with the default seed by `scripts/validation/make_example_expected.py`;
identical on the developers' Ubuntu 24.04 and WSL2 machines.

| File | Content |
|---|---|
| `expected/<example>/summary_key_values.json` | sample count, mean / rank / combined omnibus p, `alpha`, `fdr`, number of significant edges, TreeBH clade count, dispersion ratio, technical-signal flags |
| `expected/<example>/taxa_selected_treebh.tsv` | every clade selected by TreeBH: rank, net change in relative mass, 95 % CI, p, number of tips |
| `expected/<example>/modules.tsv` | the functional modules: net influx, CI, $t$, p, rank $z$ and relative effect |
| `expected/toy_16s_silva/conversion_report.tsv` | what `microflow convert` did with each of the 56 ASVs |

Permutation p-values are exact for a given seed, so with the same version they should match exactly;
a different seed or number of permutations changes p in the third decimal but not the selected genera.

### The 16S example

`toy_16s/` is the toy dataset written as a 16S study: species were summed to genera, the GTDB names
were turned into SILVA 138 names (*Firmicutes* for Bacillota, *Proteobacteria* for Pseudomonadota,
GTDB suffixes such as `_A` removed), counts were drawn at 20,000 reads per sample, and each genus was
split into one to three ASVs. Two ASVs carry typical SILVA placeholders (`g__uncultured`,
`g__Lachnospiraceae_NK4A136_group`), which `microflow convert` places at the deepest name GTDB knows.

```bash
microflow convert examples/toy_16s/asv_table.tsv --taxonomy examples/toy_16s/taxonomy.tsv \
    -o runs/toy16s_profiles.tsv
microflow analyze runs/toy16s_profiles.tsv --metadata examples/toy_16s/samples.csv \
    --design examples/toy_16s/design.toml --out runs/toy16s
```

Genus-level input gives fewer branches (70 TreeBH clades instead of 125), but the same answer: the five
periodontal genera higher in CRC, the butyrate producers lower, *Prevotella* not higher.

## The shotgun example in detail

| File | Content |
|---|---|
| `toy/profiles_metaphlan4_merged.tsv` | merged MetaPhlAn 4 table (percent, `t__SGB` rows) |
| `toy/profiles_gtdb_lineages.tsv` | the same profiles as a samples × taxa table with GTDB lineages as column names |
| `toy/samples.csv` | sample sheet: `sample`, `study`, `disease` (CRC / control), `age`, `sex` |
| `toy/design.toml` | CRC vs control within study, 999 permutations |

Simulated truth: in "CRC" samples the periodontal genera (*Fusobacterium*, *Parvimonas*,
*Peptostreptococcus*, *Porphyromonas*, *Gemella*) are six-fold enriched and the butyrate producers
*Faecalibacterium*, *Roseburia* and *Agathobacter* halved; study B carries three-fold more *Prevotella*
in both groups (a batch effect that the within-study design must ignore).

```bash
microflow analyze examples/toy/profiles_metaphlan4_merged.tsv \
    --metadata examples/toy/samples.csv --design examples/toy/design.toml --out runs/toy
```

Expected (runs in a few seconds once `microflow setup` has been done):

| Output | Value with the default seed | Why |
|---|---|---|
| Overall test | combined $p=0.002$: the mean and the typical-sample omnibus tests are both at the floor of 0.001 for 999 permutations, and the decision doubles the smaller one | a strong simulated shift |
| Periodontal module | $t\approx34$, higher in CRC | the six-fold enrichment |
| TreeBH genera higher in CRC | *Fusobacterium*, *Gemella*, *Parvimonas*, *Peptostreptococcus*, *Porphyromonas* — exactly the five enriched genera | the simulated truth |
| *Faecalibacterium*, *Roseburia*, *Agathobacter* | lower in CRC | the halving |
| Most other genera, *Prevotella* included | slightly lower in CRC | compositionality: when a few genera gain share, every other genus loses share |
| *Prevotella* | **no** increase, although study B carries three times more | its excess is between studies, and the comparison is made within studies |
| Dispersion ratio | about 0.94 (no warning) | the simulation changes location, not spread |
| Effect sizes (2.1) | *Parvimonas* +14.0 percentage points (95% CI +11.9 to +16.0), *Fusobacterium* +12.7 (+10.3 to +15.1), Lachnospiraceae −13.6 (−15.4 to −11.8) | estimates with their uncertainty, shown whether significant or not |
| Detection limits (2.1) | a typical genus would be detected at about a 1.3-fold change (80 % power, named in advance) | 120 samples in a strong, clean simulation |

The compositional row is the lesson of this example: relative-abundance data report redistribution,
so a strong rise of one clade shows up as a small fall of everything else. Read the size of each flow,
not only its significance. The data are synthetic and not derived from any person.
