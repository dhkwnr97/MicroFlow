# =============================================================================
# cmd_pull_crc.R - pull curatedMetagenomicData (cMD) COLORECTAL CANCER (CRC)
# shotgun studies into MicroFlow-ready species x sample COUNTS + curated metadata.
#
# This is the CRC twin of cmd_pull_ibd.R. It writes the SAME-shaped outputs (just
# CRC-named) so the rest of the IBD pipeline is reused verbatim:
#   prepare_cmd_ibd.py --counts-file/--meta-file  ->  assemble_multistudy_loco.py
#   ->  run_loco_rigorous.py --positive-label crc  ->  run_ibd_pilot.py
#
# Run inside the same conda env that has the package:
#   conda activate Microflow_env
#   cd /mnt/f/Claude_cw/MicroFlow
#   Rscript scripts/cmd_pull_crc.R
#
# Why these settings (identical rationale to the IBD pull):
#   * rownames = "short"  -> species names (e.g. "Fusobacterium nucleatum")
#   * counts   = TRUE     -> relative abundance x read depth, rounded to integers
#                            (same shape/scale as GMrepo + cMD-IBD; engine then
#                            normalizes per sample to fractions p_s = x_s/sum).
#   * one sample per subject (baseline) -> avoids pseudoreplication. CRC cohorts
#     are cross-sectional, so this is a no-op for most but keeps the rule uniform.
#   * CRC vs control ONLY. adenoma (precancerous) and comorbidity-only rows are
#     dropped -> a clean binary case/control label, matching the IBD design and
#     the canonical CRC meta-analysis target (Wirbel 2019 / Thomas 2019).
# Outputs (consumed by scripts/prepare_cmd_ibd.py via --counts-file/--meta-file):
#   microflow_data/raw/cmd_crc/cmd_crc_counts_species.tsv  (feature_id x sample_id)
#   microflow_data/raw/cmd_crc/cmd_crc_metadata.csv        (sample_id, Disease, ...)
# (The authoritative study table is already in docs/cMD_available_studies.csv,
#  written by cmd_pull_ibd.R; not re-emitted here.)
# =============================================================================

suppressMessages({
  library(curatedMetagenomicData)
  library(dplyr)
})

out_dir <- "microflow_data/raw/cmd_crc"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ---- 1) choose CRC stool studies (geographically diverse, all control+CRC) ----
# Sample counts / countries are from docs/cMD_available_studies.csv:
#   ZellerG_2014 FRA 156 | FengQ_2015 AUT 154 | YuJ_2015 CHN 128 |
#   WirbelJ_2018 DEU 125 | VogtmannE_2016 USA 110 | ThomasAM_2018a ITA 80 |
#   YachidaS_2019 JPN 616 (large fold = the cross-study stress test, like
#   gmrepo_mgx was for IBD).
# Expand if you want more geography (each is control+CRC in cMD):
#   HanniganGD_2017 (CAN;USA), ThomasAM_2018b (ITA), ThomasAM_2019_c (JPN),
#   GuptaA_2019 (IND).
target_studies <- c(
  "ZellerG_2014",
  "FengQ_2015",
  "YuJ_2015",
  "WirbelJ_2018",
  "VogtmannE_2016",
  "ThomasAM_2018a",
  "YachidaS_2019"
)

has_cond <- "study_condition" %in% names(sampleMetadata)
sel <- sampleMetadata |>
  filter(study_name %in% target_studies, body_site == "stool") |>
  mutate(
    .dis  = tolower(ifelse(is.na(disease), "", disease)),
    .cond = if (has_cond) tolower(ifelse(is.na(study_condition), "", study_condition)) else "",
    Disease = case_when(
      .cond == "crc"          ~ "crc",
      .cond == "control"      ~ "control",
      has_cond & .cond != ""  ~ NA_character_,  # adenoma / carcinoma_surgery_history /
                                                # few_polyps / comorbidity -> drop (clean binary)
      grepl("\\bcrc\\b", .dis) ~ "crc",         # fallback only when study_condition is absent
      .dis == "healthy"        ~ "control",
      TRUE ~ NA_character_
    )
  ) |>
  filter(!is.na(Disease))

# one sample per subject (baseline): order by collection day if available
order_col <- if ("days_from_first_collection" %in% names(sel)) "days_from_first_collection" else "sample_id"
sel <- sel |>
  group_by(study_name, subject_id) |>
  arrange(.data[[order_col]], .by_group = TRUE) |>
  slice(1) |>
  ungroup() |>
  select(where(~ !all(is.na(.x))))   # drop all-NA metadata columns

message(sprintf("[cmd-crc] selected %d samples (one/subject) across %d studies:",
                nrow(sel), length(unique(sel$study_name))))
print(as.data.frame(table(sel$study_name, sel$Disease)))

# ---- 2) return merged species-level integer counts ---------------------------
tse <- returnSamples(sel, "relative_abundance", counts = TRUE, rownames = "short")

# ---- 3) export matrix + metadata ---------------------------------------------
mat <- as.matrix(SummarizedExperiment::assay(tse, "relative_abundance"))
ab  <- data.frame(feature_id = rownames(mat), mat, check.names = FALSE)
write.table(ab, file.path(out_dir, "cmd_crc_counts_species.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

md <- as.data.frame(SummarizedExperiment::colData(tse))
md <- data.frame(sample_id = rownames(md), md, check.names = FALSE)
write.csv(md, file.path(out_dir, "cmd_crc_metadata.csv"), row.names = FALSE)

message(sprintf("[cmd-crc] wrote %s/cmd_crc_counts_species.tsv (%d species x %d samples) + cmd_crc_metadata.csv",
                out_dir, nrow(mat), ncol(mat)))
