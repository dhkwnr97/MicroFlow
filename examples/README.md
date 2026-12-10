# Examples

`toy/` holds a small **simulated** case-control dataset (120 samples, two studies, 129 real GTDB r226
species with their MetaPhlAn 4 SGB identifiers) in two input formats, so that you can try MicroFlow in
a minute and know what the answer should be.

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
