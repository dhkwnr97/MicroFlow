# Install: install.packages("BiocManager"); BiocManager::install("curatedMetagenomicData")
library(curatedMetagenomicData)

# G1 LOCO IBD cohort list
ibd_studies <- c(
  "NielsenHB_2014",
  "HMP_2019_ibdmdb",
  "KosticAD_2015",
  "SchirmerM_2016"
)

for (s in ibd_studies) {
    query <- paste0(s, ".relative_abundance")
    tse <- curatedMetagenomicData(query, dryrun = FALSE, counts = FALSE)
    
    # species abundance matrix → TSV
    mat <- assay(tse[[1]])
    meta <- as.data.frame(colData(tse[[1]]))
    
    write.table(mat,  paste0("data/raw/wgs_profiles/cmd_tsvs/", s, "_abundance.tsv"), 
                sep="\t", quote=FALSE)
    write.csv(meta, paste0("data/raw/wgs_profiles/cmd_tsvs/", s, "_metadata.csv"))
}