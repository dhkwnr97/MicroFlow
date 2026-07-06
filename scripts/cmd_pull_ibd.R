# =============================================================================
# cmd_pull_ibd.R - pull curatedMetagenomicData (cMD) IBD shotgun studies into
# MicroFlow-ready species x sample COUNTS + curated metadata.
#
# Run inside the conda env that has the package (you installed it):
#   conda activate Microflow_env
#   cd /mnt/f/Claude_cw/MicroFlow
#   Rscript scripts/cmd_pull_ibd.R
#
# Why these settings:
#   * rownames = "short"  -> species names (e.g. "Faecalibacterium prausnitzii")
#   * counts   = TRUE     -> relative abundance x read depth, rounded to integers
#                            => same shape/scale as GMrepo counts (engine then
#                            normalizes per-sample to fractions p_s = x_s/sum).
#   * one sample per subject (baseline) -> cross-sectional-first; avoids
#     longitudinal pseudoreplication (HMP2 is heavily longitudinal).
# Outputs (consumed by scripts/prepare_cmd_ibd.py):
#   microflow_data/raw/cmd/cmd_ibd_counts_species.tsv   (feature_id x sample_id, integer counts)
#   microflow_data/raw/cmd/cmd_ibd_metadata.csv         (sample_id, study_name, Disease, country, ...)
#   docs/cMD_available_studies.csv                      (authoritative study summary)
# =============================================================================

suppressMessages({
  library(curatedMetagenomicData)
  library(dplyr)
})

out_dir <- "microflow_data/raw/cmd"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create("docs", showWarnings = FALSE)

# ---- 0) authoritative available-studies table (save to docs/) ---------------
study_summary <- sampleMetadata |>
  group_by(study_name) |>
  summarise(
    n_samples   = n(),
    body_sites  = paste(sort(unique(body_site)), collapse = ";"),
    diseases    = paste(sort(unique(disease[!is.na(disease)])), collapse = ";"),
    conditions  = if ("study_condition" %in% names(sampleMetadata))
                    paste(sort(unique(study_condition[!is.na(study_condition)])), collapse = ";") else NA_character_,
    countries   = paste(sort(unique(country[!is.na(country)])), collapse = ";"),
    .groups = "drop"
  ) |>
  arrange(desc(n_samples))
write.csv(study_summary, "docs/cMD_available_studies.csv", row.names = FALSE)
message(sprintf("[cmd] wrote docs/cMD_available_studies.csv (%d studies)", nrow(study_summary)))

# ---- 1) choose IBD stool studies (edit target_studies to add QinJ_2010 etc.) -
target_studies <- c("HMP_2019_ibdmdb","NielsenHB_2014","HallAB_2017","IjazUZ_2017")

has_cond <- "study_condition" %in% names(sampleMetadata)
sel <- sampleMetadata |>
  filter(study_name %in% target_studies, body_site == "stool") |>
  mutate(
    .dis = tolower(ifelse(is.na(disease), "", disease)),
    .cond = if (has_cond) tolower(ifelse(is.na(study_condition), "", study_condition)) else "",
    Disease = case_when(
      grepl("ibd|crohn|ulcerative|\\bcd\\b|\\buc\\b", .dis) ~ "ibd",
      .cond %in% c("cd", "uc", "ibd")                        ~ "ibd",
      .dis == "healthy" | .cond == "control"                ~ "healthy",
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

message(sprintf("[cmd] selected %d samples (one/subject) across %d studies:",
                nrow(sel), length(unique(sel$study_name))))
print(as.data.frame(table(sel$study_name, sel$Disease)))

# ---- 2) return merged species-level integer counts --------------------------
tse <- returnSamples(sel, "relative_abundance", counts = TRUE, rownames = "short")

# ---- 3) export matrix + metadata --------------------------------------------
mat <- as.matrix(SummarizedExperiment::assay(tse, "relative_abundance"))
ab  <- data.frame(feature_id = rownames(mat), mat, check.names = FALSE)
write.table(ab, file.path(out_dir, "cmd_ibd_counts_species.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

md <- as.data.frame(SummarizedExperiment::colData(tse))
md <- data.frame(sample_id = rownames(md), md, check.names = FALSE)
write.csv(md, file.path(out_dir, "cmd_ibd_metadata.csv"), row.names = FALSE)

message(sprintf("[cmd] wrote %s/cmd_ibd_counts_species.tsv (%d species x %d samples) + cmd_ibd_metadata.csv",
                out_dir, nrow(mat), ncol(mat)))
