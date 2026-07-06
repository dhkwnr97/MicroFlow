"""FASTQ -> ASV table via DADA2 (Linux subprocess wrapper).

We invoke DADA2 through ``Rscript`` on a small generated R script -
this is more portable than the ``rpy2`` route (which is hard to install
correctly across distributions). The user installs DADA2 once
(``BiocManager::install("dada2")``) and the wrapper detects it.

Outputs an :class:`ASVTable` (long format) suitable for the rest of
the MicroFlow pipeline.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from microflow.concepts.tables import ASVTable
from microflow.errors import MCPToolError

__all__ = ["DADA2Result", "run_dada2"]


@dataclass(frozen=True)
class DADA2Result:
    """Result of a DADA2 run."""

    asv_table: ASVTable
    asv_sequences: dict[str, str]
    n_reads_in: int
    n_reads_out: int


_R_SCRIPT_TEMPLATE = textwrap.dedent(
    """\
    library(dada2)
    args <- commandArgs(trailingOnly = TRUE)
    fastq_dir <- args[[1]]
    out_table <- args[[2]]
    out_seqs <- args[[3]]
    fwd_files <- sort(list.files(fastq_dir, pattern = "_R1_.*fastq.*", full.names = TRUE))
    rev_files <- sort(list.files(fastq_dir, pattern = "_R2_.*fastq.*", full.names = TRUE))
    if (length(fwd_files) == 0L) {
        stop("No _R1_*.fastq files found under ", fastq_dir)
    }
    sample_names <- gsub("_R1_.*$", "", basename(fwd_files))

    filt_fwd <- file.path(fastq_dir, "filtered", paste0(sample_names, "_F.fastq.gz"))
    filt_rev <- file.path(fastq_dir, "filtered", paste0(sample_names, "_R.fastq.gz"))
    out_filter <- filterAndTrim(fwd_files, filt_fwd, rev_files, filt_rev,
                                truncLen = c(240, 160), maxN = 0, maxEE = c(2, 2),
                                truncQ = 2, rm.phix = TRUE, compress = TRUE, multithread = TRUE)
    err_fwd <- learnErrors(filt_fwd, multithread = TRUE)
    err_rev <- learnErrors(filt_rev, multithread = TRUE)
    dada_fwd <- dada(filt_fwd, err = err_fwd, multithread = TRUE)
    dada_rev <- dada(filt_rev, err = err_rev, multithread = TRUE)
    merged <- mergePairs(dada_fwd, filt_fwd, dada_rev, filt_rev, verbose = TRUE)
    seqtab <- makeSequenceTable(merged)
    seqtab_nochim <- removeBimeraDenovo(seqtab, method = "consensus", multithread = TRUE)
    rownames(seqtab_nochim) <- sample_names

    # Write a long-format CSV for MicroFlow.
    long <- data.frame(sample_id = character(), feature_id = character(), count = integer())
    for (s in seq_len(nrow(seqtab_nochim))) {
        sname <- rownames(seqtab_nochim)[s]
        for (f in seq_len(ncol(seqtab_nochim))) {
            cnt <- as.integer(seqtab_nochim[s, f])
            if (cnt > 0L) {
                fname <- sprintf("ASV%05d", f)
                long <- rbind(long, data.frame(sample_id = sname, feature_id = fname, count = cnt))
            }
        }
    }
    write.csv(long, out_table, row.names = FALSE)

    # Sequence fasta: ASV id -> sequence.
    seqs <- colnames(seqtab_nochim)
    fasta_lines <- character()
    for (i in seq_along(seqs)) {
        fasta_lines <- c(fasta_lines, sprintf(">ASV%05d", i), seqs[[i]])
    }
    writeLines(fasta_lines, out_seqs)
    """
)


def run_dada2(
    *,
    fastq_dir: str | Path,
    output_dir: str | Path | None = None,
    rscript_executable: str = "Rscript",
) -> DADA2Result:
    """Run DADA2 on a directory of paired-end FASTQ files.

    Args:
        fastq_dir: Directory containing FASTQ files named
            ``<sample>_R1_*.fastq[.gz]`` and ``<sample>_R2_*.fastq[.gz]``.
        output_dir: Where to write the intermediate ASV CSV + sequence FASTA.
            None -> a temp directory.
        rscript_executable: Name of the ``Rscript`` executable on PATH.

    Returns:
        :class:`DADA2Result`.

    Raises:
        MCPToolError: ``Rscript`` is missing or DADA2 fails.
    """
    if shutil.which(rscript_executable) is None:
        raise MCPToolError(
            f"Cannot find {rscript_executable} on PATH. Install R and DADA2 first.",
            recoverable=False,
            tool_name="run_dada2",
        )

    fastq_path = Path(fastq_dir).expanduser().resolve()
    if not fastq_path.is_dir():
        raise MCPToolError(
            f"FASTQ directory does not exist: {fastq_path}",
            recoverable=False,
            tool_name="run_dada2",
        )

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="microflow_dada2_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_table = out_dir / "asv_long.csv"
    out_seqs = out_dir / "asv_sequences.fa"
    script_path = out_dir / "_dada2_runner.R"
    script_path.write_text(_R_SCRIPT_TEMPLATE, encoding="utf-8")

    cmd = [rscript_executable, str(script_path), str(fastq_path), str(out_table), str(out_seqs)]
    try:
        proc = subprocess.run(  # noqa: S603 - args are constructed, not user-shelled.
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=60 * 60 * 6,  # 6 hours.
        )
    except subprocess.TimeoutExpired as exc:
        raise MCPToolError(
            "DADA2 timed out after 6h. Reduce sample count or increase TIMEOUT.",
            recoverable=False,
            tool_name="run_dada2",
        ) from exc
    if proc.returncode != 0:
        raise MCPToolError(
            f"DADA2 failed (exit={proc.returncode}). stderr tail:\n{proc.stderr[-2000:]}",
            recoverable=False,
            tool_name="run_dada2",
        )

    long = pd.read_csv(out_table)
    table = ASVTable(counts=long)

    # Parse the sequence FASTA.
    seqs: dict[str, str] = {}
    current_id: str | None = None
    current_parts: list[str] = []
    for line in out_seqs.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if current_id is not None:
                seqs[current_id] = "".join(current_parts)
            current_id = line[1:].strip()
            current_parts = []
        else:
            current_parts.append(line.strip())
    if current_id is not None:
        seqs[current_id] = "".join(current_parts)

    return DADA2Result(
        asv_table=table,
        asv_sequences=seqs,
        n_reads_in=-1,  # populated from the filterAndTrim stats in a future revision.
        n_reads_out=int(long["count"].sum()),
    )
