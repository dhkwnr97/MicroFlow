"""MicroFlow command line (``microflow ...``).

Typical session for a biologist::

    microflow init myproject                       # folders + instructions
    microflow inspect myproject/input/profiles.tsv # what is in my file?
    microflow wizard  myproject/input/profiles.tsv --metadata myproject/input/samples.csv
    microflow analyze myproject/input/profiles.tsv --metadata myproject/input/samples.csv \\
                      --design design.toml --out myproject/runs/first
    microflow report  myproject/runs/first         # (re)write report.html

Every command prints problems as a short explanation with a suggested fix;
add ``--debug`` (``microflow --debug analyze ...``) to see the full traceback.
"""

from __future__ import annotations

import functools
import inspect as _inspect
import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from microflow.version import __version__

app = typer.Typer(
    name="microflow",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
    help="MicroFlow: which lineages of the microbial tree shift between groups of samples.",
)
atlas_app = typer.Typer(
    no_args_is_help=True, help="Compare a run with the reference atlas, or build an atlas."
)
app.add_typer(atlas_app, name="atlas")
names_app = typer.Typer(
    no_args_is_help=True,
    help="GTDB name list and checks for tables converted outside MicroFlow (e.g. with an LLM).",
)
app.add_typer(names_app, name="names")

console = Console()
err_console = Console(stderr=True)
_STATE = {"debug": bool(os.environ.get("MICROFLOW_DEBUG"))}


class CLIError(Exception):
    """An error with a plain-language message and a suggested fix."""

    def __init__(self, message: str, suggestion: str = "") -> None:
        super().__init__(message)
        self.suggestion = suggestion


@app.callback()
def _root(
    debug: Annotated[bool, typer.Option("--debug", help="Show full error tracebacks.")] = False,
) -> None:
    _STATE["debug"] = debug or bool(os.environ.get("MICROFLOW_DEBUG"))


# ------------------------------------------------------------------ errors
def _explain_error(e: BaseException) -> tuple[str, str]:
    from pydantic import ValidationError

    from microflow.io.readers import ProfileReadError

    if isinstance(e, CLIError | ProfileReadError):
        return str(e), e.suggestion or "Check the inputs named above."
    if isinstance(e, ValidationError):
        lines = []
        for er in e.errors()[:6]:
            loc = ".".join(str(x) for x in er.get("loc", ()))
            lines.append(f"  - {loc or 'design'}: {er.get('msg', '')}")
        return (
            "The analysis design is not valid:\n" + "\n".join(lines),
            "Fix the listed fields in the design file, or create a new one with 'microflow wizard'.",
        )
    if type(e).__name__ == "TOMLDecodeError":
        return (
            f"The design file is not valid TOML ({e}).",
            "Check quotes and brackets near the line mentioned, or create a new file with 'microflow wizard'.",
        )
    if isinstance(e, FileNotFoundError):
        what = e.filename or str(e)
        return (
            f"A file or folder was not found: {what}",
            "Check the path (put quotes around paths that contain spaces) and the folder you run from.",
        )
    if isinstance(e, PermissionError):
        return (
            f"MicroFlow is not allowed to read or write {e.filename or e}.",
            "Choose a folder you can write to, or close the file in other programs (e.g. Excel).",
        )
    if isinstance(e, ImportError):
        name = getattr(e, "name", None) or str(e)
        return (
            f"An optional component is not installed ({name}).",
            "Install the extras, e.g. pip install 'microflow[mcp,llm,excel]'.",
        )
    if isinstance(e, KeyError):
        return f"Not found: {e}", "Check the names given on the command line."
    if isinstance(e, ValueError):
        return str(e), "Check the inputs; run again with --debug for technical details."
    return (
        f"Unexpected error ({type(e).__name__}): {e}",
        "Run again with --debug and send the output to the MicroFlow developers.",
    )


def friendly(fn):
    """Turn exceptions into a readable panel with a suggested fix (traceback only with --debug)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort, KeyboardInterrupt):
            raise
        except Exception as e:
            if _STATE["debug"]:
                raise
            msg, hint = _explain_error(e)
            err_console.print(
                Panel(
                    f"{escape(msg)}\n\n[bold]How to fix:[/bold] {escape(hint)}",
                    title="MicroFlow could not finish",
                    border_style="red",
                    expand=False,
                )
            )
            raise typer.Exit(1) from None

    return wrapper


# ------------------------------------------------------------------ helpers
def _read(profile: Path, metadata: Path | None, fmt: str, sample_column: str | None):
    from microflow.io.readers import read_any

    with console.status("Reading profiles ..."):
        return read_any(profile, metadata, fmt=fmt, sample_column=sample_column)


def _print_reader_notes(prof) -> None:
    src = prof.source or {}
    head = f"Read {prof.X.shape[0]} samples x {prof.X.shape[1]} taxa"
    if src.get("profiler"):
        head += f" ({src['profiler']}"
        head += f", {src['database']})" if src.get("database") else ")"
    console.print(f"[bold]{escape(head)}[/bold]")
    for n in src.get("notes", []):
        console.print(f"  [dim]-[/dim] {escape(str(n))}")


def _print_issues(issues) -> None:
    if not issues:
        console.print("[green]No problems found.[/green]")
        return
    tab = Table(show_header=True, header_style="bold", expand=False)
    tab.add_column("")
    tab.add_column("problem")
    tab.add_column("what to do")
    for i in issues:
        mark = "[red]error[/red]" if i.severity == "error" else "[yellow]warning[/yellow]"
        tab.add_row(mark, escape(i.message), escape(i.suggestion))
    console.print(tab)


def _validate_or_stop(prof) -> list:
    from microflow.io.validate import has_errors, validate

    issues = validate(prof)
    _print_issues(issues)
    if has_errors(issues):
        raise CLIError(
            "The input has errors (listed above) that would make the analysis wrong.",
            "Fix the problems in the profile or metadata file and run the command again.",
        )
    return issues


def _check_design(spec, samples: pd.DataFrame) -> None:
    import difflib

    cols = [str(c) for c in samples.columns]
    problems = []
    for c in spec.contrasts:
        needed = (
            [("variable", c.variable)]
            + ([("stratum", c.stratum)] if c.stratum else [])
            + [("covariate", v) for v in c.covariates]
        )
        for role, name in needed:
            if name not in samples.columns:
                close = difflib.get_close_matches(name, cols, n=2)
                problems.append(
                    f"'{c.name}': {role} column '{name}' is not in the metadata"
                    + (f" (did you mean {', '.join(repr(x) for x in close)}?)" if close else "")
                )
        if c.variable in samples.columns and c.kind in ("binary", "paired"):
            present = set(samples[c.variable].dropna().astype(str))
            missing = [v for v in c.case_values + c.control_values if v not in present]
            if missing:
                problems.append(
                    f"'{c.name}': value(s) {', '.join(repr(m) for m in missing)} do not occur in column "
                    f"'{c.variable}' (values: {', '.join(sorted(present)[:8])})"
                )
    if problems:
        raise CLIError(
            "The design does not match the metadata:\n" + "\n".join(f"  - {p}" for p in problems),
            "Edit the design file (column and value names are case-sensitive) or re-run "
            "'microflow wizard'.",
        )


def _placement_qc(prof, placement, min_fraction: float) -> dict:
    X = np.asarray(prof.X, dtype=float)
    fids = prof.features["feature_id"].astype(str).to_numpy()
    Xt = placement.aggregate(X, fids)
    total = X.sum(axis=1)
    per = np.divide(Xt.sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    mean_ab = pd.Series(X.mean(axis=0), index=fids)
    tab = placement.table.set_index("feature_id")
    meth = tab.reindex(fids)["method"].fillna("unplaced").to_numpy()
    tip = tab.reindex(fids)["tip"].fillna("").to_numpy()
    meth = np.where(tip == "", "unplaced", meth)
    by_method = pd.Series(mean_ab.to_numpy(), index=meth).groupby(level=0).sum() / max(
        mean_ab.sum(), 1e-300
    )
    unplaced = mean_ab[tip == ""].sort_values(ascending=False)
    rank = tab.reindex(fids)["resolved_rank"].fillna("").to_numpy()
    rank = np.where(tip == "", "", rank)
    by_rank = pd.Series(mean_ab.to_numpy(), index=rank).groupby(level=0).sum() / max(
        mean_ab.sum(), 1e-300
    )
    qc = {
        "placed_mass_fraction": float(Xt.sum() / max(X.sum(), 1e-300)),
        "per_sample_median": float(np.median(per)) if per.size else 0.0,
        "per_sample_p10": float(np.quantile(per, 0.1)) if per.size else 0.0,
        "n_samples_below_min": int((per < min_fraction).sum()),
        "min_placed_fraction": float(min_fraction),
        "by_method": {str(k): float(v) for k, v in by_method.items()},
        "top_unplaced": [str(x) for x in unplaced.index[:5]],
        "n_features_unplaced": int((tip == "").sum()),
        "by_resolved_rank": {str(k): float(v) for k, v in by_rank.items() if k},
    }
    t = Table(title="Placement on the GTDB tree", show_header=False, expand=False)
    t.add_column("")
    t.add_column("")
    t.add_row("abundance placed (all samples)", f"{100 * qc['placed_mass_fraction']:.1f}%")
    t.add_row(
        "per sample: median / 10th percentile",
        f"{100 * qc['per_sample_median']:.1f}% / {100 * qc['per_sample_p10']:.1f}%",
    )
    for k, v in sorted(qc["by_method"].items(), key=lambda kv: -kv[1]):
        t.add_row(f"  via {escape(str(k))}", f"{100 * v:.1f}%")
    br = qc["by_resolved_rank"]
    if br:
        sp_ = br.get("species", 0.0)
        ge_ = br.get("genus", 0.0)
        hi_ = sum(v for k, v in br.items() if k not in ("species", "genus"))
        t.add_row(
            "resolved to species / genus / higher rank",
            f"{100 * sp_:.1f}% / {100 * ge_:.1f}% / {100 * hi_:.1f}%",
        )
    t.add_row(
        f"samples below {100 * min_fraction:.0f}% placed (excluded)", str(qc["n_samples_below_min"])
    )
    console.print(t)
    if qc["top_unplaced"]:
        console.print(
            f"  [dim]Most abundant taxa that could not be placed: {escape(', '.join(qc['top_unplaced']))}[/dim]"
        )
    if qc["per_sample_median"] < 0.8:
        console.print(
            "[yellow]Less than 80% of a typical sample could be placed on the tree; results describe only "
            "the placed part. Taxon ids (taxids) or GTDB lineages place better than names.[/yellow]"
        )
    return qc


def _input_record(path: Path | None) -> dict | None:
    from microflow.api import file_sha256

    if path is None:
        return None
    p = Path(path)
    rec: dict = {"path": str(p.resolve()) if p.exists() else str(p)}
    if p.is_file():
        rec["sha256"] = file_sha256(p)
    elif p.is_dir():
        rec["files"] = {q.name: file_sha256(q) for q in sorted(p.iterdir()) if q.is_file()}
    return rec


def _analyze_impl(
    profile: Path,
    metadata: Path | None,
    design: Path,
    out: Path,
    *,
    permutations: int | None,
    seed: int | None,
    fmt: str,
    sample_column: str | None,
    make_report: bool,
    overwrite: bool,
    command: str,
) -> Path:
    from microflow import api
    from microflow.agent.wizard import read_design_toml, write_design_toml
    from microflow.concepts.design import AnalysisSpec

    out = Path(out)
    if (out / "manifest.json").exists() and not overwrite:
        raise CLIError(
            f"{out} already contains a MicroFlow run.",
            "Choose a new --out folder, or add --overwrite to replace it.",
        )
    spec = read_design_toml(design)
    upd = {}
    if permutations is not None:
        upd["permutations"] = permutations
    if seed is not None:
        upd["seed"] = seed
    if upd:
        spec = AnalysisSpec.model_validate({**spec.model_dump(), **upd})
    prof = _read(profile, metadata, fmt, sample_column)
    _print_reader_notes(prof)
    if prof.samples.shape[1] == 0:
        raise CLIError(
            "No sample metadata was given, so the groups to compare are unknown.",
            "Add --metadata samples.csv (one row per sample).",
        )
    _validate_or_stop(prof)
    _check_design(spec, prof.samples)
    with console.status("Loading the GTDB reference tree ..."):
        ref = api.load_reference()
    with console.status("Placing taxa on the tree ..."):
        placement = api.place(prof, ref)
    qc = _placement_qc(prof, placement, spec.min_placed_fraction)
    if qc["placed_mass_fraction"] <= 0:
        raise CLIError(
            "None of the taxa could be placed on the GTDB tree.",
            "Check the taxon names; GTDB lineages, MetaPhlAn 4 SGB ids or NCBI taxids work best.",
        )
    inputs = {
        "profile": _input_record(profile),
        "metadata": _input_record(metadata),
        "design": _input_record(design),
        "format": fmt,
        "sample_column": sample_column,
        "command": command,
        "placement_qc": qc,
    }
    n_c = len(spec.contrasts)
    with console.status(f"Analysing {n_c} comparison(s) with {spec.permutations} permutations ..."):
        run_dir = api.run(prof, spec, placement, out, inputs=inputs)
    write_design_toml(spec, Path(run_dir) / "design.toml")
    console.print(f"[green]Analysis saved to[/green] {escape(str(run_dir))}")
    if make_report:
        try:
            path = api.report(run_dir)
            console.print(f"[green]Report:[/green] {escape(str(path))}")
        except ImportError as e:
            console.print(
                f"[yellow]The HTML report component is not available ({escape(str(e))}); results are saved "
                f"as tables in {escape(str(run_dir))}.[/yellow]"
            )
        except Exception as e:  # the analysis itself is saved; do not fail the command
            if _STATE["debug"]:
                raise
            console.print(
                f"[yellow]The analysis finished, but the report could not be written ({type(e).__name__}: "
                f"{escape(str(e))}). Try 'microflow report {escape(str(run_dir))}'.[/yellow]"
            )
    return Path(run_dir)


# ------------------------------------------------------------------ commands
_README = """\
MicroFlow project folder
========================

input/  Put your files here:
        - the profile table from your profiler (MetaPhlAn 4 output files or merged table,
          MetaPhlAn 3 / curatedMetagenomicData table, mOTUs profile, GMrepo table,
          or any table of taxa x samples as CSV / TSV / Excel);
        - a sample table (metadata) with one row per sample: a column with the sample
          names used in the profile table, the group of each sample (e.g. disease /
          control) and, if the samples come from several studies, a study column.
runs/   MicroFlow writes one folder per analysis here (tables, figures, report.html).

Next steps (run in a terminal inside this folder):
  microflow inspect  input/<profile file>
  microflow wizard   input/<profile file> --metadata input/<sample table> --out design.toml
  microflow analyze  input/<profile file> --metadata input/<sample table> --design design.toml --out runs/first
"""


@app.command()
@friendly
def init(directory: Annotated[Path, typer.Argument(help="Project folder to create.")]) -> None:
    """Create a project folder with input/ and runs/ and a README explaining where files go."""
    d = Path(directory)
    (d / "input").mkdir(parents=True, exist_ok=True)
    (d / "runs").mkdir(parents=True, exist_ok=True)
    readme = d / "README.txt"
    if not readme.exists():
        readme.write_text(_README)
    console.print(
        f"[green]Created[/green] {escape(str(d))} (input/, runs/, README.txt). Put your files into "
        f"{escape(str(d / 'input'))}."
    )


@app.command()
@friendly
def setup(
    data: Annotated[
        Path,
        typer.Option("--data", help="Data folder (default: $MICROFLOW_DATA or ./microflow_data)."),
    ] = None,
    ncbi: Annotated[
        bool,
        typer.Option(
            "--ncbi/--no-ncbi",
            help="Also fetch GTDB genome metadata (~240 MB), needed "
            "for NCBI-named inputs such as MetaPhlAn 3, mOTUs or GMrepo.",
        ),
    ] = True,
    build: Annotated[
        bool,
        typer.Option("--build/--no-build", help="Build and cache the reference tree afterwards."),
    ] = True,
    atlas: Annotated[
        bool,
        typer.Option(
            "--atlas/--no-atlas",
            help="Also download the reference disease atlas (~4 MB, ODbL-1.0).",
        ),
    ] = False,
) -> None:
    """Download the public reference files (GTDB r226 trees, species clusters, MetaPhlAn SGB tables) once."""
    from microflow.api import data_root, load_reference
    from microflow.utils.download import fetch, reference_files

    root = Path(data) if data else data_root()
    os.environ["MICROFLOW_DATA"] = str(root)
    console.print(
        f"Reference files go to [bold]{escape(str(root / 'raw'))}[/bold] (existing files are kept)."
    )
    fetch(reference_files(ncbi=ncbi), root, progress=lambda m: console.print("  " + escape(m)))
    if build:
        ref = load_reference()
        console.print(
            f"[green]Reference ready:[/green] GTDB r{ref.release}, {ref.tree.n_tips:,} genomes, "
            f"cached under {escape(str(root / 'reference'))}."
        )
        if ncbi:
            from microflow.taxonomy.ncbi_crosswalk import NCBICrosswalk

            NCBICrosswalk.load(ref)
            console.print("[green]NCBI -> GTDB crosswalk ready.[/green]")
    if atlas:
        from microflow.utils.download import fetch_atlas

        a = fetch_atlas(root, progress=lambda m: console.print("  " + escape(m)))
        console.print(
            f"[green]Atlas ready:[/green] {escape(str(a))} (use it with "
            f"[bold]microflow atlas compare RUN --atlas {escape(str(a))}[/bold])."
        )


@app.command("inspect")
@friendly
def inspect_cmd(
    file: Annotated[Path, typer.Argument(help="Profile file, folder or bundle.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")] = False,
) -> None:
    """Describe a profile file: format, samples, taxa, value scale, notes."""
    from microflow.io.detect import inspect_file

    info = inspect_file(file)
    if as_json:
        typer.echo(json.dumps(info, indent=2, default=str))
        if not info["ok"]:
            raise typer.Exit(1)
        return
    if not info["ok"]:
        raise CLIError(
            info["notes"][0] if info["notes"] else "The file could not be read.",
            info.get("suggestion", ""),
        )
    t = Table(show_header=False, expand=False, title=str(file))
    t.add_column("")
    t.add_column("")
    for k in (
        "format",
        "profiler",
        "database",
        "orientation",
        "n_samples",
        "n_features",
        "value_scale",
        "leaf_rank",
    ):
        if info.get(k) not in ("", None):
            t.add_row(k.replace("_", " "), escape(str(info[k])))
    t.add_row("most abundant", escape("\n".join(info["example_features"])))
    console.print(t)
    for n in info["notes"]:
        console.print(f"  - {escape(str(n))}")


@app.command("validate")
@friendly
def validate_cmd(
    profile: Annotated[Path, typer.Argument(help="Profile file, folder or bundle.")],
    metadata: Annotated[Path | None, typer.Option("--metadata", "-m", help="Sample table.")] = None,
    sample_column: Annotated[
        str | None, typer.Option(help="Metadata column with sample names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Input format (default: auto).")] = "auto",
) -> None:
    """Check a profile table (and metadata) for problems before analysis."""
    from microflow.io.readers import ProfileReadError
    from microflow.io.validate import Issue, has_errors, validate

    try:
        prof = _read(profile, metadata, fmt, sample_column)
    except ProfileReadError as e:
        _print_issues(
            [Issue(severity="error", code="unreadable", message=str(e), suggestion=e.suggestion)]
        )
        raise typer.Exit(1) from None
    _print_reader_notes(prof)
    issues = validate(prof)
    _print_issues(issues)
    if has_errors(issues):
        raise typer.Exit(1)


@app.command()
@friendly
def wizard(
    profile: Annotated[Path, typer.Argument(help="Profile file, folder or bundle.")],
    metadata: Annotated[Path | None, typer.Option("--metadata", "-m", help="Sample table.")] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Design file to write.")] = Path(
        "design.toml"
    ),
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Accept all suggestions without asking.")
    ] = False,
    sample_column: Annotated[
        str | None, typer.Option(help="Metadata column with sample names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Input format (default: auto).")] = "auto",
) -> None:
    """Suggest an analysis design from the metadata, let you confirm it, and save it as TOML."""
    from microflow.agent.wizard import interactive_wizard, suggest_design, write_design_toml
    from microflow.concepts.design import AnalysisSpec

    prof = _read(profile, metadata, fmt, sample_column)
    samples = prof.samples.drop(
        columns=[
            c for c in ("unclassified_fraction", "eukaryote_fraction") if c in prof.samples.columns
        ]
    )
    if samples.shape[1] == 0:
        raise CLIError(
            "The wizard needs a sample table (metadata) to know which groups exist.",
            "Add --metadata samples.csv (one row per sample, e.g. columns sample, study, disease).",
        )
    if yes:
        sug = suggest_design(prof.samples)
        for e in sug["explanations"]:
            console.print(f"  - {escape(str(e))}")
        if sug["spec"] is None:
            raise CLIError(
                "No comparison could be suggested automatically.",
                "Run the wizard without --yes to choose the groups yourself.",
            )
        spec = AnalysisSpec.model_validate(sug["spec"])
    else:
        spec = interactive_wizard(prof.samples, console=console)
    path = write_design_toml(spec, out)
    console.print(
        f"[green]Design saved to[/green] {escape(str(path))} ({len(spec.contrasts)} comparison(s)). Next:"
    )
    meta = f" --metadata {shlex.quote(str(metadata))}" if metadata else ""
    console.print(
        f"  microflow analyze {shlex.quote(str(profile))}{meta} --design {shlex.quote(str(path))} "
        "--out runs/first"
    )


def _analyze_command(
    profile: Annotated[Path, typer.Argument(help="Profile file, folder or bundle.")],
    design: Annotated[
        Path, typer.Option("--design", "-d", help="Design file from 'microflow wizard'.")
    ],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Folder for the results (one per analysis).")
    ],
    metadata: Annotated[Path | None, typer.Option("--metadata", "-m", help="Sample table.")] = None,
    permutations: Annotated[
        int | None, typer.Option(help="Override the number of permutations.")
    ] = None,
    seed: Annotated[int | None, typer.Option(help="Override the random seed.")] = None,
    sample_column: Annotated[
        str | None, typer.Option(help="Metadata column with sample names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Input format (default: auto).")] = "auto",
    report: Annotated[
        bool, typer.Option("--report/--no-report", help="Write report.html at the end.")
    ] = True,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing run in --out.")] = False,
) -> None:
    """Read, check, place on the GTDB tree, analyse every comparison in the design, and write the report."""
    parts = ["microflow", "analyze", str(profile), "--design", str(design), "--out", str(out)]
    if metadata:
        parts += ["--metadata", str(metadata)]
    for k, v in (
        ("--permutations", permutations),
        ("--seed", seed),
        ("--sample-column", sample_column),
    ):
        if v is not None:
            parts += [k, str(v)]
    if fmt != "auto":
        parts += ["--format", fmt]
    command = shlex.join(parts)
    _analyze_impl(
        profile,
        metadata,
        design,
        out,
        permutations=permutations,
        seed=seed,
        fmt=fmt,
        sample_column=sample_column,
        make_report=report,
        overwrite=overwrite,
        command=command,
    )


analyze = app.command("analyze")(friendly(_analyze_command))
run = app.command("run", help="Same as 'analyze' (kept for compatibility).")(
    friendly(_analyze_command)
)


@app.command("convert")
@friendly
def convert_cmd(
    table: Annotated[
        Path,
        typer.Argument(
            help="Feature table: BIOM (.biom), QIIME 2 table.qza, ASV/OTU table (TSV/CSV/XLSX), a "
            "folder of Kraken 2 reports or Bracken outputs, or a GTDB-Tk summary."
        ),
    ],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Profile table to write (.tsv or .csv).")
    ] = Path("profiles_gtdb.tsv"),
    taxonomy: Annotated[
        Path | None,
        typer.Option(
            "--taxonomy",
            "-t",
            help="Taxonomy: QIIME 2 taxonomy.qza / taxonomy.tsv, or a DADA2 taxonomy table.",
        ),
    ] = None,
    abundance: Annotated[
        Path | None,
        typer.Option(help="GTDB-Tk input only: genome x sample abundance table (e.g. CoverM)."),
    ] = None,
    fmt: Annotated[
        str, typer.Option("--from", help="Input format (default: auto-detect).")
    ] = "auto",
    style: Annotated[
        str,
        typer.Option(help="Naming system of the taxonomy: auto, gtdb, silva, greengenes, ncbi."),
    ] = "auto",
    check: Annotated[
        bool, typer.Option("--check/--no-check", help="Check names against GTDB r226.")
    ] = True,
) -> None:
    """Convert a first-processed table (16S/ITS ASV tables, BIOM, QIIME 2, Kraken 2, Bracken,
    GTDB-Tk MAGs) into a profile table that MicroFlow places on the GTDB tree."""
    from microflow import api
    from microflow.io.convert import CONVERT_FORMATS, STYLES, ConvertError, convert

    if fmt not in CONVERT_FORMATS:
        raise CLIError(f"Unknown --from {fmt!r}.", f"Choose one of: {', '.join(CONVERT_FORMATS)}.")
    if style not in STYLES:
        raise CLIError(f"Unknown --style {style!r}.", f"Choose one of: {', '.join(STYLES)}.")
    ref = None
    if check:
        try:
            with console.status("Loading the GTDB reference tree ..."):
                ref = api.load_reference()
        except FileNotFoundError as e:
            raise CLIError(
                "The GTDB reference is not installed, so names cannot be checked.",
                "Run 'microflow setup' once, or add --no-check to convert without checking.",
            ) from e
    try:
        res = convert(table, taxonomy=taxonomy, abundance=abundance, fmt=fmt, style=style, ref=ref)
    except ConvertError as e:
        raise CLIError(str(e), e.suggestion) from e
    path, rep = res.write(out)
    for n in res.notes:
        console.print(f"  - {escape(n)}")
    t = Table(title="Conversion")
    t.add_column("item")
    t.add_column("value")
    t.add_row("input format", res.source_format)
    t.add_row("naming system", res.style)
    t.add_row("features in / out", f"{len(res.report)} / {len(res.table)}")
    t.add_row("samples", str(res.table.shape[1]))
    console.print(t)
    console.print(f"[green]Profile table written to[/green] {escape(str(path))}")
    console.print(f"What happened to every feature: {escape(str(rep))}")
    console.print(
        "Next: microflow validate "
        + escape(str(path))
        + " --metadata <samples.csv>, then microflow wizard / analyze with the same file."
    )


@names_app.command("list")
@friendly
def names_list(
    rank: Annotated[
        str, typer.Option(help="Rank: phylum, class, order, family, genus, species.")
    ] = "genus",
    out: Annotated[Path, typer.Option("--out", "-o", help="File to write (.tsv).")] = Path(
        "gtdb_r226_genus.tsv"
    ),
) -> None:
    """Write every GTDB name of one rank with its lineage (the allowed vocabulary for conversions)."""
    from microflow import api
    from microflow.taxonomy.gtdb import RANK_NAMES
    from microflow.taxonomy.names import gtdb_names

    if rank not in RANK_NAMES:
        raise CLIError(f"Unknown rank {rank!r}.", f"Choose one of: {', '.join(RANK_NAMES)}.")
    with console.status("Loading the GTDB reference tree ..."):
        ref = api.load_reference()
    tab = gtdb_names(ref, rank)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out, sep="\t", index=False)
    console.print(f"[green]{len(tab)} {rank} names written to[/green] {escape(str(out))}")


@names_app.command("check")
@friendly
def names_check(
    table: Annotated[
        Path,
        typer.Argument(
            help="Profile table whose first column holds GTDB lineages, or a mapping table with a "
            "'gtdb_lineage' or 'microflow_feature' column."
        ),
    ],
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write the per-name check (.tsv).")
    ] = None,
) -> None:
    """Check that every name in a converted table exists in GTDB r226 (catches invented names)."""
    from microflow import api
    from microflow.taxonomy.names import check_lineages

    sep = "," if table.suffix.lower() == ".csv" else "\t"
    df = pd.read_csv(table, sep=sep, dtype=str)
    col = next((c for c in ("gtdb_lineage", "microflow_feature") if c in df.columns), df.columns[0])
    labels = df[col].fillna("").astype(str)
    labels = labels[labels.str.contains("__")]
    if labels.empty:
        raise CLIError(
            f"No GTDB-style lineages (d__...;g__...) found in column {col!r} of {table.name}.",
            "Lineages must use rank prefixes, e.g. d__Bacteria;p__Bacillota_A;...;g__Blautia_A.",
        )
    with console.status("Loading the GTDB reference tree ..."):
        ref = api.load_reference()
    res = check_lineages(ref, labels)
    bad = res[~res["ok"]]
    console.print(
        f"{len(res)} lineages checked: {int(res['ok'].sum())} fully valid, {len(bad)} with names that "
        "are not in GTDB r226 (placed at a higher rank or not at all)."
    )
    if len(bad):
        t = Table(title="Names not found in GTDB r226 (first 20)")
        for c in ("label", "placed_at", "unknown_names"):
            t.add_column(c)
        for _, r in bad.head(20).iterrows():
            t.add_row(escape(r["label"][-70:]), r["placed_at"], escape(r["unknown_names"]))
        console.print(t)
    if out:
        res.to_csv(out, sep="\t", index=False)
        console.print(f"Full check written to {escape(str(out))}")


@app.command("map")
@friendly
def map_cmd(
    profile: Annotated[Path, typer.Argument(help="Profile file, folder or bundle.")],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Placement table to write (.parquet or .tsv).")
    ] = Path("placement.parquet"),
    metadata: Annotated[Path | None, typer.Option("--metadata", "-m", help="Sample table.")] = None,
    sample_column: Annotated[
        str | None, typer.Option(help="Metadata column with sample names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Input format (default: auto).")] = "auto",
    min_placed: Annotated[
        float, typer.Option(help="Placed share below which a sample would be excluded.")
    ] = 0.5,
) -> None:
    """Place the taxa of a profile on the GTDB tree and write the placement table."""
    from microflow import api

    prof = _read(profile, metadata, fmt, sample_column)
    _print_reader_notes(prof)
    with console.status("Loading the GTDB reference tree ..."):
        ref = api.load_reference()
    with console.status("Placing taxa on the tree ..."):
        placement = api.place(prof, ref)
    _placement_qc(prof, placement, min_placed)
    tab = placement.table.copy()
    if "lineage" in tab:
        tab["lineage"] = tab["lineage"].map(
            lambda v: (
                ";".join(x for x in v if x) if isinstance(v, list | tuple | np.ndarray) else str(v)
            )
        )
    ab = pd.Series(prof.X.mean(axis=0), index=prof.features["feature_id"].astype(str))
    tab["mean_abundance"] = tab["feature_id"].astype(str).map(ab).fillna(0.0).to_numpy()
    tab["prevalence"] = (
        tab["feature_id"]
        .astype(str)
        .map(pd.Series((prof.X > 0).mean(axis=0), index=ab.index))
        .fillna(0.0)
        .to_numpy()
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in (".tsv", ".txt", ".csv"):
        tab.to_csv(out, sep="," if out.suffix.lower() == ".csv" else "\t", index=False)
    else:
        tab.to_parquet(out, index=False)
    console.print(
        f"[green]Placement table written to[/green] {escape(str(out))} ({len(tab)} taxa)."
    )


@app.command()
@friendly
def report(
    run_dir: Annotated[Path, typer.Argument(help="Run folder from 'microflow analyze'.")],
) -> None:
    """(Re)write the HTML report of a run."""
    from microflow import api

    if not (Path(run_dir) / "manifest.json").exists():
        raise CLIError(
            f"{run_dir} is not a MicroFlow run folder (no manifest.json).",
            "Give the folder that 'microflow analyze --out' created.",
        )
    try:
        path = api.report(run_dir)
    except ImportError as e:
        raise CLIError(
            f"The HTML report component is not available ({e}).",
            "Reinstall MicroFlow with its default dependencies (pip install microflow).",
        ) from e
    console.print(f"[green]Report:[/green] {escape(str(path))}")


@app.command()
@friendly
def explain(
    run_dir: Annotated[Path, typer.Argument(help="Run folder from 'microflow analyze'.")],
    contrast: Annotated[
        str | None, typer.Option("--contrast", "-c", help="One comparison (default: all).")
    ] = None,
) -> None:
    """Explain the results of a run in plain language."""
    from microflow.results import RunResult

    run_ = RunResult.load(run_dir)
    names = run_.contrast_names
    if contrast is not None:
        match = [n for n in names if n == contrast or n.lower() == contrast.lower()]
        if not match:
            raise CLIError(
                f"No comparison named '{contrast}' in this run.", f"Available: {', '.join(names)}."
            )
        names = match
    for name in names:
        text, source = _explain_one(run_, name)
        console.print(
            Panel(escape(text), title=escape(name), subtitle=escape(source), expand=False)
        )


def _explain_one(run_, name: str) -> tuple[str, str]:
    try:
        from microflow.analyst import explain_detailed

        r = explain_detailed(run_, name)
        return r.text, f"{r.source}: {r.reason}" if getattr(r, "reason", "") else r.source
    except ImportError:
        pass
    try:
        from microflow.report.common import contrast_context
        from microflow.report.narrative import contrast_summary

        ctx = contrast_context(run_.manifest, run_.summary, name)
        sents = contrast_summary(
            run_.summary["contrasts"][name],
            run_.table(name, "edges"),
            run_.table(name, "taxa"),
            ctx=ctx,
        )
        return " ".join(sents), "deterministic narrative"
    except ImportError:
        s = run_.summary["contrasts"][name]
        return (
            f"{s.get('n_samples')} samples; overall shift p = "
            f"{s.get('p_omnibus_combined', s.get('p_omnibus'))}; "
            f"{s.get('n_edges_q05')} branches with q <= {s.get('fdr', 0.05)}.",
            "summary",
        )


@app.command()
@friendly
def reproduce(
    run_dir: Annotated[Path, typer.Argument(help="Run folder from 'microflow analyze'.")],
    execute: Annotated[bool, typer.Option("--execute", help="Re-run the analysis now.")] = False,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Folder for the re-run (default: <run>_reproduced)."),
    ] = None,
) -> None:
    """Show exactly how a run was made (inputs, design, command); re-run it with --execute."""
    from microflow.agent.wizard import write_design_toml
    from microflow.api import file_sha256
    from microflow.concepts.design import AnalysisSpec

    run_dir = Path(run_dir)
    mpath = run_dir / "manifest.json"
    if not mpath.exists():
        raise CLIError(
            f"{run_dir} is not a MicroFlow run folder (no manifest.json).",
            "Give the folder that 'microflow analyze --out' created.",
        )
    man = json.loads(mpath.read_text())
    spec = AnalysisSpec.model_validate(man["spec"])
    inputs = man.get("inputs") or {}
    console.print(
        f"Run made with MicroFlow {man.get('microflow_version')} on {man.get('created_utc')} "
        f"(this is MicroFlow {__version__}); reference {man.get('reference')}."
    )
    t = Table(title="Inputs", expand=False)
    t.add_column("input")
    t.add_column("path")
    t.add_column("status")
    ok = True
    for key in ("profile", "metadata", "design"):
        rec = inputs.get(key)
        if not rec:
            continue
        p = Path(rec.get("path", ""))
        if not p.exists():
            status, ok = "[red]missing[/red]", ok and key == "design"
        elif rec.get("sha256") and p.is_file():
            same = file_sha256(p) == rec["sha256"]
            status = "[green]unchanged[/green]" if same else "[red]changed since the run[/red]"
            ok = ok and (same or key == "design")
        else:
            status = "present"
        t.add_row(key, escape(str(p)), status)
    console.print(t)
    if man.get("microflow_version") != __version__:
        console.print(
            "[yellow]The MicroFlow version differs from the one that made the run; results may differ "
            "slightly.[/yellow]"
        )
    design_file = run_dir / "design.toml"
    shown = design_file if design_file.exists() else Path("<design.toml below>")
    prof = (inputs.get("profile") or {}).get("path", "<profile>")
    meta = (inputs.get("metadata") or {}).get("path")
    target = out or Path(f"{run_dir}_reproduced")
    parts = ["microflow", "analyze", str(prof), "--design", str(shown), "--out", str(target)]
    if meta:
        parts += ["--metadata", str(meta)]
    if inputs.get("format") and inputs.get("format") != "auto":
        parts += ["--format", str(inputs["format"])]
    if inputs.get("sample_column"):
        parts += ["--sample-column", str(inputs["sample_column"])]
    console.print("[bold]Command:[/bold] " + escape(shlex.join(parts)))
    if inputs.get("command"):
        console.print(f"[dim]Original command: {escape(str(inputs['command']))}[/dim]")
    if not design_file.exists():
        import tomli_w

        console.print("[bold]Design:[/bold]")
        console.print(tomli_w.dumps(spec.model_dump(exclude_none=True)), markup=False)
    if not execute:
        console.print("Add --execute to run it now.")
        return
    if not ok or not Path(prof).exists():
        raise CLIError(
            "The original input files are missing or have changed, so the run cannot be reproduced "
            "exactly.",
            "Restore the original files (the SHA-256 checksums are in manifest.json).",
        )
    with tempfile.TemporaryDirectory() as td:
        dpath = write_design_toml(spec, Path(td) / "design.toml")
        new = _analyze_impl(
            Path(prof),
            Path(meta) if meta else None,
            dpath,
            target,
            permutations=None,
            seed=None,
            fmt=inputs.get("format") or "auto",
            sample_column=inputs.get("sample_column"),
            make_report=False,
            overwrite=True,
            command=shlex.join(parts),
        )
    a = pd.read_parquet(run_dir / "flows.parquet")
    b = pd.read_parquet(new / "flows.parquet")
    cols = [c for c in a.columns if c not in ("edge", "node", "clade", "n_tips", "branch_length")]
    if a.shape == b.shape and all(c in b for c in cols):
        diff = max(
            (float(np.max(np.abs(a[c].to_numpy() - b[c].to_numpy()))) for c in cols), default=0.0
        )
        verdict = "identical" if diff < 1e-9 else f"differ (largest difference {diff:.3g})"
        console.print(f"Flows of the re-run are {verdict}.")
    else:
        console.print(
            "[yellow]The re-run has a different tree or comparisons; compare the folders by hand.[/yellow]"
        )


@app.command()
@friendly
def bundle(
    profile: Annotated[Path, typer.Argument(help="Profile file, folder or bundle.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Bundle folder to write.")],
    metadata: Annotated[Path | None, typer.Option("--metadata", "-m", help="Sample table.")] = None,
    sample_column: Annotated[
        str | None, typer.Option(help="Metadata column with sample names.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Input format (default: auto).")] = "auto",
) -> None:
    """Convert a profile table + metadata into a MicroFlow bundle (parquet + TSV + manifest)."""
    from microflow.io.bundle import write_bundle

    prof = _read(profile, metadata, fmt, sample_column)
    _print_reader_notes(prof)
    _validate_or_stop(prof)
    files = [Path(profile)] + ([Path(metadata)] if metadata else [])
    path = write_bundle(prof, out, source_files=files)
    console.print(f"[green]Bundle written to[/green] {escape(str(path))}")


@app.command()
@friendly
def serve() -> None:
    """Start the MicroFlow MCP server (for Claude Desktop and other LLM clients) on stdio."""
    try:
        from microflow.agent.server import main as server_main
    except ImportError as e:
        err_console.print(
            Panel(
                f"The MCP server is not available in this installation ({escape(str(e))}).\n\n"
                "[bold]How to fix:[/bold] pip install 'microflow\\[mcp]'",
                title="MicroFlow",
                border_style="yellow",
                expand=False,
            )
        )
        raise typer.Exit(1) from None
    try:
        server_main()
    except ImportError as e:
        err_console.print(
            Panel(
                f"The MCP server needs the 'mcp' package ({escape(str(e))}).\n\n[bold]How to fix:[/bold] "
                "pip install 'microflow\\[mcp]'",
                title="MicroFlow",
                border_style="yellow",
                expand=False,
            )
        )
        raise typer.Exit(1) from None


@app.command()
def version() -> None:
    """Print the MicroFlow version (and key library versions)."""
    import platform

    libs = []
    for mod in ("numpy", "scipy", "pandas", "pyarrow", "duckdb", "pydantic"):
        try:
            libs.append(f"{mod} {__import__(mod).__version__}")
        except Exception:
            libs.append(f"{mod} (not installed)")
    typer.echo(f"MicroFlow {__version__} (Python {platform.python_version()}; {', '.join(libs)})")


# ------------------------------------------------------------------ atlas
def _call_with_supported(fn, *args, **kwargs):
    params = _inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _atlas_unavailable(what: str, e: Exception) -> None:
    err_console.print(
        Panel(
            f"The reference atlas ({what}) is not available in this installation ({escape(str(e))}).",
            title="MicroFlow",
            border_style="yellow",
            expand=False,
        )
    )
    raise typer.Exit(1)


@atlas_app.command("compare")
@friendly
def atlas_compare(
    run_dir: Annotated[Path, typer.Argument(help="Run folder from 'microflow analyze'.")],
    atlas: Annotated[Path, typer.Option("--atlas", "-a", help="Atlas folder.")],
    profiles: Annotated[
        Path | None,
        typer.Option("--profiles", help="The run's profile table: adds permutation p-values."),
    ] = None,
    metadata: Annotated[
        Path | None, typer.Option("--metadata", "-m", help="The run's sample table.")
    ] = None,
    design: Annotated[
        Path | None, typer.Option("--design", "-d", help="The run's design file.")
    ] = None,
    permutations: Annotated[int, typer.Option(help="Label permutations for the p-values.")] = 999,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Also save the table (.csv/.tsv).")
    ] = None,
    top: Annotated[int, typer.Option(help="Rows to show.")] = 20,
) -> None:
    """Compare the flows of a run with the reference atlas.

    With --profiles, --metadata and --design, every similarity gets a permutation p-value and a
    BH q-value (the run's labels are permuted within strata); otherwise the table is descriptive.
    """
    try:
        from microflow.atlas.project import compare_run
    except ImportError as e:
        _atlas_unavailable("comparison", e)
        return
    calibrated = profiles is not None
    if calibrated:
        if metadata is None or design is None:
            raise typer.BadParameter("--profiles needs --metadata and --design as well.")
        from microflow.agent.wizard import read_design_toml
        from microflow.analyze import prepare
        from microflow.api import load_reference, place, read_profiles
        from microflow.atlas import Atlas, compare_with_null

        spec = read_design_toml(design)
        ps = read_profiles(profiles, metadata)
        ref = load_reference()
        data = prepare(ps, place(ps, ref), min_placed_fraction=spec.min_placed_fraction)
        a = Atlas.load(atlas)
        df = pd.concat(
            [
                compare_with_null(data, c, a, ref, B=permutations, seed=spec.seed)
                for c in spec.contrasts
            ],
            ignore_index=True,
        )
        df = df.sort_values(["user_contrast", "explained"], ascending=[True, False])
        cols = [
            c
            for c in (
                "user_contrast",
                "atlas_contrast",
                "explained",
                "lambda",
                "p_explained",
                "q_explained",
                "atlas_n_studies",
            )
            if c in df.columns
        ]
    else:
        from microflow.atlas import Atlas
        from microflow.atlas.project import add_atlas_support

        df = compare_run(run_dir, atlas)
        if not isinstance(df.index, pd.RangeIndex):
            df = df.reset_index()
        if "atlas_contrast" in df.columns:
            try:
                df = add_atlas_support(df, Atlas.load(atlas))
            except (OSError, ValueError, KeyError):
                pass  # an atlas without a manifest: no study counts to show
        cols = list(df.columns[:8])
    t = Table(
        title=f"Run vs atlas ({len(df)} rows{', calibrated' if calibrated else ', descriptive'})",
        expand=False,
    )
    for c in cols:
        t.add_column(escape(str(c)))
    for _, r in df.head(top).iterrows():
        t.add_row(*[f"{r[c]:.3g}" if isinstance(r[c], float) else escape(str(r[c])) for c in cols])
    console.print(t)
    try:
        summ = json.loads((Path(run_dir) / "summary.json").read_text())["contrasts"]
        alpha = max(float(v.get("alpha") or 0.05) for v in summ.values()) if summ else 0.05
        weak = [
            n
            for n, v in summ.items()
            if not (
                (
                    v.get("p_omnibus_combined")
                    if v.get("p_omnibus_combined") is not None
                    else v.get("p_omnibus", 1.0)
                )
                <= float(v.get("alpha") or 0.05)
            )
        ]
    except (OSError, KeyError, ValueError):
        weak, alpha = [], 0.05
    if weak:
        console.print(
            f"[yellow]No overall difference (omnibus p > {alpha:g}) for: "
            + escape(", ".join(weak))
            + ". A similarity with the atlas is not interpretable without a difference.[/yellow]"
        )
    if "atlas_n_studies" in df.columns:
        few = sorted(
            {
                str(d)
                for d, k in zip(df["atlas_contrast"], df["atlas_n_studies"], strict=True)
                if k is not None and pd.notna(k) and int(k) < 4
            }
        )
        if few:
            console.print(
                "[yellow]Atlas entries resting on fewer than 4 studies (treat similarities with them as "
                "provisional): " + escape(", ".join(few)) + ".[/yellow]"
            )
    if not calibrated:
        console.print(
            "[dim]Descriptive similarity only; add --profiles, --metadata and --design for "
            "permutation p-values.[/dim]"
        )
    console.print(
        "[dim]Similar flows are similar patterns of relative abundance, not evidence of a shared "
        "cause.[/dim]"
    )
    if out is not None:
        df.to_csv(
            out, sep="\t" if Path(out).suffix.lower() in (".tsv", ".txt") else ",", index=False
        )
        console.print(f"Saved {escape(str(out))}")


@atlas_app.command("build")
@friendly
def atlas_build(
    run_dir: Annotated[Path, typer.Argument(help="Run folder to turn into an atlas.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Atlas folder to write.")],
    license_: Annotated[
        str | None, typer.Option("--license", help="Data licence, e.g. ODbL-1.0.")
    ] = None,
    source: Annotated[str | None, typer.Option(help="Where the data came from.")] = None,
    description: Annotated[str | None, typer.Option(help="Short description.")] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing atlas folder.")] = False,
) -> None:
    """Build a reference atlas folder from a finished run."""
    try:
        from microflow.atlas.build import build_atlas
    except ImportError as e:
        _atlas_unavailable("builder", e)
        return
    kw = {"license": license_, "source": source, "description": description, "overwrite": overwrite}
    kw = {k: v for k, v in kw.items() if v is not None}
    path = _call_with_supported(build_atlas, run_dir, out, **kw)
    console.print(f"[green]Atlas written to[/green] {escape(str(path))}")


def main() -> None:  # pragma: no cover - console entry point helper
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
