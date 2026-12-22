# Study transfer and assignment sensitivity in 2.2.0

## Decision

Keep the observed pooled flow for inference. Offer half of that flow as an optional prediction for an independent study. The multiplier was chosen after exploratory comparisons. These results are development estimates and require prospective replication.

## Study-level validation

Metalog profiles placed on GTDB r226. Remove duplicate run IDs and keep Boktor blocks together. Hold out a complete study block, then estimate the weighted mean flow on the remaining blocks. Compare predictions to the observed contrast in the excluded block. The unit of averaging is the block. Lower mean branch-length weighted absolute error (KR) is better. The zero prediction gives the mean norm of held-out effects. Sample counts are within disease and cannot be added across diseases.

| Disease | Blocks | Samples | Raw | Half | Zero | Nested tuning | Half wins vs raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Colorectal cancer | 13 | 1838 | .382058 | .371267 | .400779 | .372685 | 7 |
| Parkinson's disease | 9 | 1746 | .269935 | .253773 | .283087 | .255454 | 5 |
| Crohn's disease* | 5 | 552 | .598780 | .562412 | .624662 | .619550 | 3 |
| Ulcerative colitis* | 5 | 409 | .531192 | .519364 | .593818 | .550904 | 2 |
| C. difficile infection* | 7 | 331 | 1.363531 | 1.223828 | 1.276729 | 1.247736 | 6 |

Minimum 10 cases and 10 controls per study. Starred rows use a secondary threshold of 5 per arm because only 4, 3 and 4 blocks respectively qualified at 10. Type 2 diabetes had only 3 and 4 blocks, respectively. The benchmark requires four training blocks plus one held out. Crohn's and colitis share controls.

Nested tuning picks the minimum inner leave-one-study-out loss on a grid from 0 to 1 in steps of 0.1. It increased error by 3.47% and 3.71% for Crohn's and colitis. A small training set sometimes favoured strong attenuation before a large aligned effect was held out. Even choosing between 1 and 0.5 by inner loss increased colitis error by 2.88%. Fixed attenuation can also underpredict large effects. Removing one block's loss can reverse the mean benefit for either inflammatory bowel disease, while the sign survives every single loss deletion for colorectal cancer and Parkinson's. This diagnostic keeps fitted predictions fixed. Overlapping training folds preclude treating these losses as independent replicates.

## Reproduction

From the repository root with local Metalog data and r226 reference available, run in the development environment with the package installed. Outputs are audit JSON files under `runs/v220_exploratory` and `runs/v220_extended`.

```bash
mkdir -p runs
python scripts/validation/v220/extract.py
python scripts/validation/v220/benchmark.py --transfer
python scripts/validation/v220/extract.py --extended
python scripts/validation/v220/benchmark.py --transfer --extended
python scripts/validation/v220/benchmark.py --transfer --extended --small
```

## Assignment model

For sample i with residualised exposure weight w and placed abundance x at an unresolved tip, let m and M be the minimum and maximum target scores among compatible genera. Add min(wxm, wxM) to the lower endpoint and max(wxm, wxM) to the upper endpoint. Add known contributions to both. This gives sharp marginal ranges under unrestricted sample-specific splitting within each candidate set. Different targets may require different allocations. With no usable candidates the fallback permits all target scores and zero. The known-only estimate can lie outside the range when every candidate has a nonzero score.

For the direct oral contrast, the genus score is membership in oral_periodontal minus membership in oral_upperGI. Overlap cancels. HC3 uses the joint sample score and full leverage, including nuisance columns. It is unavailable at unit leverage. The ranges describe assignment uncertainty conditional on the selected reference, retained mass and design. They exclude discarded mass, reference errors and sampling uncertainty. No new significance decisions are made.
