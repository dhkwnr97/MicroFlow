"""MicroFlow MCP server: typed tools for LLM clients (Claude Desktop, Claude Code, ...).

Run with ``python -m microflow.agent.server`` (stdio transport).  Tools:

  mf_inspect_input   what a file is and how MicroFlow would read it
  mf_design_suggest  proposed contrasts for a profile table + metadata (to confirm with the user)
  mf_run_flow        full analysis: read -> place on GTDB -> transport flows -> HTML report
  mf_summarize_run   key numbers and plain-language sentences of a finished run
  mf_top_clades      leading significant clades of one contrast
  mf_render_report   (re)build the self-contained HTML report
  mf_compare_atlas   compare a run with the MicroFlow reference atlas
  mf_explain         plain-language explanation of one contrast (guarded LLM or deterministic)

Every number returned is read from the run folder (or the input files); nothing is estimated here.
The plain functions below can also be called directly from Python.
"""

from __future__ import annotations

import csv
import dataclasses
import functools
import math
from pathlib import Path
from typing import Any

from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.concepts.tools import (
    GUIDANCE,
    AtlasComparison,
    ContrastNumbers,
    DesignSuggestion,
    ExplainResult,
    InspectResult,
    ReportResult,
    RunRequest,
    RunSummary,
    TopClade,
    TopCladesResult,
)
from microflow.report.common import (
    as_run,
    clade_display,
    contrast_context,
    direction_words,
    fmt_pp,
    is_num,
    resolve_contrast,
    run_clade_descriptions,
    with_readable,
)

__all__ = [
    "build_server",
    "main",
    "TOOLS",
    "INSTRUCTIONS",
    "inspect_input",
    "design_suggest",
    "run_flow",
    "summarize_run",
    "top_clades",
    "render_report",
    "compare_atlas",
    "explain_contrast",
]

INSTRUCTIONS = (
    "MicroFlow analyses microbiome profiles on the GTDB tree of life and reports which lineages have higher or "
    "lower RELATIVE abundance between groups (phylogenetic transport flows). When you relay results: "
    "(1) say 'higher/lower relative abundance', never 'more/fewer bacteria' - the data are compositional; "
    "(2) describe associations, never causes; (3) cite the q-value (FDR) for every clade you name and the p-value "
    "for overall tests; (4) quote numbers exactly as the tools return them and do not compute new statistics; "
    "(5) before mf_run_flow, confirm the comparison (cases, controls, study column, covariates) with the user, "
    "starting from mf_design_suggest."
)


# ------------------------------------------------------------------ helpers
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple | set):
        return [_jsonable(v) for v in o]
    if hasattr(o, "item") and callable(o.item) and not isinstance(o, str | bytes):
        try:
            o = o.item()
        except (ValueError, TypeError):
            return str(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, str | int | float | bool) or o is None:
        return o
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _as_dict(obj: Any) -> dict:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, dict):
        return dict(obj)
    return {"result": str(obj)}


def _int(x) -> int | None:
    return int(x) if is_num(x) else None


def _float(x) -> float | None:
    return float(x) if is_num(x) else None


def _sniff_sep(line: str) -> str:
    counts = {sep: line.count(sep) for sep in ("\t", ",", ";")}
    return max(counts, key=counts.get) if max(counts.values()) > 0 else "\t"


def _basic_inspect(p: Path) -> InspectResult:
    res = InspectResult(path=str(p), exists=p.exists())
    if not p.exists():
        res.messages.append("The file does not exist. Check the path (absolute paths are safest).")
        return res
    if p.is_dir():
        res.kind = "directory"
        res.details["files"] = sorted(x.name for x in p.iterdir())[:50]
        res.messages.append(
            "This is a folder; MicroFlow reads one profile table (or bundle) at a time."
        )
        return res
    suf = "".join(p.suffixes).lower()
    res.details["size_bytes"] = p.stat().st_size
    if suf.endswith(".parquet"):
        import pyarrow.parquet as pq

        meta = pq.ParquetFile(p)
        res.format, res.n_rows = "parquet", meta.metadata.num_rows
        res.columns = meta.schema_arrow.names[:40]
        res.n_columns = len(meta.schema_arrow.names)
        return res
    if suf.endswith(".biom"):
        res.format = "biom"
        res.messages.append("BIOM table: features x samples with optional taxonomy metadata.")
        return res
    if suf.endswith((".xlsx", ".xls")):
        res.format = "excel"
        res.messages.append("Excel file: export the sheet as TSV/CSV if reading fails.")
        return res
    opener = open
    if suf.endswith(".gz"):
        import gzip

        opener = gzip.open
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        head = []
        for _ in range(400):
            line = fh.readline()
            if not line:
                break
            head.append(line.rstrip("\n"))
        n_more = sum(1 for _ in fh)
    comments = [h for h in head if h.startswith("#")]
    body = [h for h in head if h and not h.startswith("#")]
    if any("mpa_v" in c or "MetaPhlAn" in c for c in comments) or (
        body and body[0].startswith("clade_name")
    ):
        res.format = "metaphlan"
    if not body:
        res.messages.append("No table rows were found.")
        return res
    sep = _sniff_sep(body[0])
    header = next(csv.reader([body[0]], delimiter=sep))
    res.columns = header[:40]
    res.n_columns = len(header)
    res.n_rows = len(body) - 1 + n_more
    res.format = res.format or {"\t": "tsv", ",": "csv", ";": "csv-semicolon"}[sep]
    res.details["delimiter"] = {"\t": "tab", ",": "comma", ";": "semicolon"}[sep]
    res.messages.append(
        "Basic inspection only (the full format detector is not available in this installation)."
    )
    return res


def _read_metadata(path: str) -> Any:
    import pandas as pd

    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    with open(p, encoding="utf-8", errors="replace") as fh:
        first = next((ln for ln in fh if ln.strip() and not ln.startswith("#")), "")
    return pd.read_csv(p, sep=_sniff_sep(first), comment=None, dtype=str)


_CONTROL_WORDS = ("control", "healthy", "ctrl", "normal", "hc", "non-disease", "nondisease")
_STRATUM_WORDS = (
    "study",
    "cohort",
    "dataset",
    "project",
    "batch",
    "subject",
    "patient",
    "individual",
    "site",
    "center",
    "centre",
)


def _fallback_design(profile_path: str, metadata_path: str | None) -> DesignSuggestion:
    out = DesignSuggestion(
        profile_path=profile_path, metadata_path=metadata_path, source="fallback"
    )
    out.notes.append(
        "The design wizard is not available in this installation; these are simple suggestions "
        "from the metadata columns. Confirm every contrast with the user before running."
    )
    if not metadata_path:
        out.notes.append(
            "No metadata file was given; a metadata table with one row per sample is needed."
        )
        return out
    md = _read_metadata(metadata_path)
    for c in md.columns:
        lev = md[c].dropna().astype(str)
        uniq = lev.unique()
        out.metadata_columns[str(c)] = [str(x) for x in uniq[:12]]
        lc = str(c).lower()
        if any(w in lc for w in _STRATUM_WORDS) and 1 < len(uniq) < max(len(md), 2):
            out.candidate_strata.append(str(c))
    stratum = out.candidate_strata[0] if out.candidate_strata else None
    for c in md.columns:
        uniq = [str(x) for x in md[c].dropna().astype(str).unique()]
        ctrl = [u for u in uniq if u.strip().lower() in _CONTROL_WORDS]
        if ctrl and 2 <= len(uniq) <= 12:
            cases = [u for u in uniq if u not in ctrl]
            for case in cases[:6]:
                try:
                    out.contrasts.append(
                        ContrastSpec(
                            name=f"{case} vs {'/'.join(ctrl)}",
                            variable=str(c),
                            case_values=[case],
                            control_values=ctrl,
                            stratum=stratum,
                        )
                    )
                except ValueError:
                    continue
    if out.contrasts:
        out.spec = AnalysisSpec(contrasts=out.contrasts)
    else:
        out.notes.append(
            "No column with a recognisable control group (e.g. 'control', 'healthy') was found; "
            "ask the user which column and values define cases and controls."
        )
    return out


# ------------------------------------------------------------------ tools (plain functions)
def inspect_input(path: str) -> InspectResult:
    """Inspect a profile table, metadata table or bundle and say how MicroFlow would read it.

    Use this first on any file the user mentions. It reads only the file header and counts rows;
    it does not run an analysis.
    """
    p = Path(path).expanduser()
    try:
        from microflow.io.detect import inspect_file
    except ImportError:
        return _basic_inspect(p)
    if not p.exists():
        return _basic_inspect(p)
    d = _jsonable(_as_dict(inspect_file(p)))
    res = InspectResult(path=str(p), exists=True)
    res.kind = d.pop("kind", None) or d.pop("role", None)
    res.format = d.pop("format", None) or d.pop("fmt", None)
    res.n_rows = _int(d.pop("n_rows", None) if "n_rows" in d else d.get("n_samples"))
    res.n_columns = _int(d.pop("n_columns", None) if "n_columns" in d else d.get("n_features"))
    cols = d.pop("columns", None)
    res.columns = [str(c) for c in cols][:40] if isinstance(cols, list) else []
    for k in ("messages", "warnings", "notes", "hints"):
        v = d.pop(k, None)
        if isinstance(v, list):
            res.messages.extend(str(x) for x in v)
        elif isinstance(v, str) and v:
            res.messages.append(v)
    res.details = d
    return res


def design_suggest(profile_path: str, metadata_path: str | None = None) -> DesignSuggestion:
    """Suggest contrasts (cases vs controls, continuous variables) and the study/batch column for a dataset.

    The suggestion is a starting point: show it to the user in plain words and confirm the case values,
    control values, stratum (study) column and covariates before calling mf_run_flow with the spec.
    """
    try:
        from microflow.agent.wizard import suggest_design as _wizard
    except ImportError:
        return _fallback_design(profile_path, metadata_path)
    raw = _wizard(profile_path, metadata_path)
    out = DesignSuggestion(profile_path=profile_path, metadata_path=metadata_path, source="wizard")
    if isinstance(raw, AnalysisSpec):
        out.spec = raw
    elif isinstance(raw, DesignSuggestion):
        return raw
    else:
        d = _as_dict(raw)
        spec = d.get("spec")
        if isinstance(spec, AnalysisSpec):
            out.spec = spec
        elif isinstance(spec, dict):
            out.spec = AnalysisSpec.model_validate(spec)
        elif "contrasts" in d:
            try:
                out.spec = AnalysisSpec.model_validate({"contrasts": d["contrasts"]})
            except ValueError:
                out.notes.append(
                    "The wizard's contrasts could not be validated; review them manually."
                )
        for k in ("candidate_strata", "strata", "stratum_candidates"):
            if isinstance(d.get(k), list):
                out.candidate_strata = [str(x) for x in d[k]]
                break
        for k in ("notes", "messages", "warnings", "questions"):
            if isinstance(d.get(k), list):
                out.notes.extend(str(x) for x in d[k])
        if isinstance(d.get("metadata_columns"), dict):
            out.metadata_columns = {
                str(k): [str(x) for x in v][:12] for k, v in d["metadata_columns"].items()
            }
    if out.spec is not None:
        out.contrasts = list(out.spec.contrasts)
    return out


def summarize_run(run_dir: str) -> RunSummary:
    """Key numbers and plain-language sentences of a finished MicroFlow run.

    Results are RELATIVE abundances and associations (not causes). When you report a clade, cite its q-value;
    when you report the overall shift, cite the omnibus p-value. Quote the sentences and numbers as given.
    """
    from microflow.report import narrative as N

    run = as_run(Path(run_dir).expanduser())
    S, M = run.summary, run.manifest
    fdr = float((M.get("spec") or {}).get("fdr", 0.05) or 0.05)
    desc = run_clade_descriptions(run)
    cons = []
    for name in run.contrast_names:
        s = S["contrasts"][name]
        ctx = contrast_context(M, S, name)
        sentences = N.contrast_summary(
            s,
            with_readable(run.table(name, "edges"), desc),
            run.table(name, "taxa"),
            ctx=ctx,
            modules=run.table(name, "modules"),
        )
        cons.append(
            ContrastNumbers(
                name=name,
                kind=s.get("kind", "binary"),
                n_samples=_int(s.get("n_samples")),
                n_strata=_int(s.get("n_strata")),
                dropped_strata=[str(x) for x in s.get("dropped_strata") or []],
                covariates=[str(x) for x in s.get("covariates") or []],
                permutations=_int(s.get("permutations")),
                p_omnibus=_float(s.get("p_omnibus")),
                p_omnibus_rank=_float(s.get("p_omnibus_rank")),
                p_omnibus_combined=_float(s.get("p_omnibus_combined")),
                n_edges_q05_rank=_int(s.get("n_edges_q05_rank")),
                kr_norm=_float(s.get("kr_norm")),
                kr_norm_crossfit=_float(s.get("kr_norm_crossfit")),
                n_edges_q05=_int(s.get("n_edges_q05")),
                n_taxa_treebh=_int(s.get("n_taxa_treebh")),
                coherence=_float(s.get("coherence")),
                coherence_ratio_N2=_float(s.get("coherence_ratio_N2")),
                coherence_p_N2=_float(s.get("coherence_p_N2")),
                coherence_p_calibrated=_float(s.get("coherence_p_calibrated")),
                coherence_ratio_noise_median=_float(s.get("coherence_ratio_noise_median")),
                concentration=_float(s.get("concentration")),
                concentration_tau=_float(s.get("concentration_tau")),
                gini=_float(s.get("gini")),
                depth_profile={
                    k: float(v) for k, v in (s.get("depth_profile") or {}).items() if is_num(v)
                },
                narrative=sentences,
            )
        )
    report = run.run_dir / "report.html"
    return RunSummary(
        run_dir=str(run.run_dir),
        microflow_version=M.get("microflow_version"),
        reference=None if M.get("reference") is None else str(M.get("reference")),
        created_utc=M.get("created_utc"),
        n_samples_total=_int(S.get("n_samples_total")),
        n_tips=_int(S.get("n_tips")),
        n_edges=_int(S.get("n_edges")),
        placed_fraction_median=_float(S.get("placed_fraction_median")),
        placed_fraction_p10=_float(S.get("placed_fraction_p10")),
        fdr=fdr,
        contrasts=cons,
        overview=N.overview(S, M),
        shared=N.shared_summary(
            S,
            with_readable(run.optional("shared_edges"), desc),
            distances=run.optional("distances"),
            fdr=fdr,
        ),
        shared_fraction_lp=_float((S.get("consensus_lp") or {}).get("shared_fraction")),
        shared_fraction_core=_float((S.get("consensus_core") or {}).get("shared_fraction")),
        caveats=N.caveats(S, M),
        report_path=str(report) if report.exists() else None,
    )


def top_clades(run_dir: str, contrast: str, n: int = 20) -> TopCladesResult:
    """Leading significant clades of one contrast (top of each significant lineage, q_bh <= FDR), ranked by
    their share of the transport.

    'flow' is a difference in RELATIVE abundance (fraction; change_text gives percentage points). Always cite
    q_bh when naming a clade, say 'higher/lower relative abundance', and do not imply causation.
    """
    import pandas as pd

    run = as_run(Path(run_dir).expanduser())
    name = resolve_contrast(run, contrast)
    ctx = contrast_context(run.manifest, run.summary, name)
    n = max(1, min(int(n), 200))
    e = run.table(name, "edges")
    q = pd.to_numeric(e["q_bh"], errors="coerce")
    m = q <= ctx.fdr
    if "top_clade" in e:
        m &= e["top_clade"].astype(bool)
    sig = e[m].sort_values("kr_contribution", ascending=False, kind="stable")
    desc = run_clade_descriptions(run) if len(sig) else None
    rows = []
    for _, r in sig.head(n).iterrows():
        f = float(r["flow"])
        ed = int(r["edge"])
        rows.append(
            TopClade(
                edge=ed,
                clade=str(r["clade"]),
                clade_readable=str(desc[ed])
                if desc is not None and 0 <= ed < len(desc)
                else clade_display(r["clade"]),
                direction="higher" if f > 0 else "lower",
                direction_text=direction_words(f, ctx),
                flow=f,
                change_text=fmt_pp(f, unit=" percentage points") + ctx.per_unit,
                q_bh=_float(r.get("q_bh")),
                p_gpd=_float(r.get("p_gpd")),
                n_tips=_int(r.get("n_tips")),
                kr_contribution=_float(r.get("kr_contribution")),
            )
        )
    note = (
        ""
        if len(sig)
        else f"No branch passed the FDR {ctx.fdr:g} threshold for this contrast; do not name "
        "individual clades as changed."
    )
    if len(sig) > n:
        note = f"Showing {n} of {len(sig)} significant top clades."
    return TopCladesResult(
        run_dir=str(run.run_dir),
        contrast=name,
        fdr=ctx.fdr,
        n_significant_top=int(len(sig)),
        clades=rows,
        note=note,
    )


def render_report(run_dir: str) -> ReportResult:
    """Build (or rebuild) the self-contained HTML report ``<run_dir>/report.html`` and return its path plus a
    Markdown summary. The report works offline; give the user the file path."""
    from microflow.report.html import render_markdown_summary
    from microflow.report.html import render_report as _render

    path = _render(Path(run_dir).expanduser())
    return ReportResult(
        run_dir=str(Path(run_dir).expanduser()),
        report_path=str(path),
        size_bytes=path.stat().st_size,
        markdown_summary=render_markdown_summary(path.parent),
    )


def run_flow(request: RunRequest) -> RunSummary:
    """Run the full MicroFlow analysis and return its summary (this can take minutes to hours on large data).

    Steps: read the profile table and metadata, place taxa on the GTDB reference tree, compute phylogenetic
    transport flows with within-study permutation tests for every contrast in request.spec, save the run folder,
    and (by default) write report.html. Only call this after the user has confirmed the design. Report results as
    RELATIVE abundance associations and cite q-values.
    """
    from microflow import api

    out = Path(request.out_dir).expanduser()
    if (out / "manifest.json").exists():
        raise ValueError(f"{out} already contains a MicroFlow run; choose a new out_dir")
    prof = api.read_profiles(
        request.profile_path,
        request.metadata_path,
        fmt=request.format,
        sample_column=request.sample_column,
    )
    ref = api.load_reference(request.gtdb_dir, request.release)
    placement = api.place(prof, ref, metaphlan_utils=request.metaphlan_utils)
    inputs = {}
    for key, pth in (("profile", request.profile_path), ("metadata", request.metadata_path)):
        if pth and Path(pth).is_file():
            inputs[key] = {"path": str(Path(pth).resolve()), "sha256": api.file_sha256(pth)}
    run_dir = api.run(prof, request.spec, placement, out, inputs=inputs)
    if request.render_report:
        api.report(run_dir)
    return summarize_run(str(run_dir))


def compare_atlas(run_dir: str, atlas_dir: str) -> AtlasComparison:
    """Compare the flows of a run with the MicroFlow reference atlas of published disease contrasts.

    Descriptive only (similarity of flows on a common tree, no permutation null). Similar flows are an
    association between patterns, not evidence of a shared cause.
    """
    res = AtlasComparison(run_dir=str(run_dir), atlas_dir=str(atlas_dir), available=False)
    try:
        from microflow.atlas.project import compare_run
    except ImportError as e:
        res.message = f"The MicroFlow reference atlas is not available in this installation ({e})."
        return res
    try:
        df = compare_run(Path(run_dir).expanduser(), Path(atlas_dir).expanduser())
    except FileNotFoundError as e:
        res.message = f"Atlas comparison not available: a required file was not found ({e})."
        return res
    except (KeyError, ValueError) as e:
        res.message = f"Atlas comparison not available: {e}"
        return res
    import pandas as pd

    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    res.available = True
    res.columns = [str(c) for c in df.columns]
    res.rows = [_jsonable(r) for r in df.head(500).to_dict(orient="records")]
    if len(df) > 500:
        res.message = f"Showing 500 of {len(df)} rows."
    return res


def explain_contrast(run_dir: str, contrast: str) -> ExplainResult:
    """Plain-language explanation of one contrast. Uses the guarded LLM Analyst when configured (API key set),
    otherwise the deterministic narrative; 'source' says which. Relay it as relative-abundance associations."""
    from microflow.analyst import explain_detailed

    run = as_run(Path(run_dir).expanduser())
    name = resolve_contrast(run, contrast)
    r = explain_detailed(run, name)
    return ExplainResult(
        run_dir=str(run.run_dir), contrast=name, text=r.text, source=r.source, reason=r.reason
    )


TOOLS: dict[str, Any] = {
    "mf_inspect_input": inspect_input,
    "mf_design_suggest": design_suggest,
    "mf_run_flow": run_flow,
    "mf_summarize_run": summarize_run,
    "mf_top_clades": top_clades,
    "mf_render_report": render_report,
    "mf_compare_atlas": compare_atlas,
    "mf_explain": explain_contrast,
}
_READ_ONLY = {
    "mf_inspect_input",
    "mf_design_suggest",
    "mf_summarize_run",
    "mf_top_clades",
    "mf_compare_atlas",
}


# ------------------------------------------------------------------ server
def _server_class():
    try:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x
    except ImportError:
        try:
            from mcp.server import MCPServer as FastMCP  # mcp 2.x
        except ImportError as e:
            raise ImportError(
                "The MicroFlow MCP server needs the 'mcp' package: pip install 'microflow[mcp]'"
            ) from e
    return FastMCP


def _tool_error_class():
    for mod in ("mcp.server.mcpserver.exceptions", "mcp.server.fastmcp.exceptions"):
        try:
            return __import__(mod, fromlist=["ToolError"]).ToolError
        except (ImportError, AttributeError):
            continue
    return None


def _annotations(read_only: bool):
    try:
        from mcp.types import ToolAnnotations
    except ImportError:
        return None
    for kw in (
        {"read_only_hint": read_only, "open_world_hint": False},
        {"readOnlyHint": read_only, "openWorldHint": False},
    ):
        try:
            return ToolAnnotations(**kw)
        except (TypeError, ValueError):
            continue
    return None


def _friendly(fn, tool_error):
    """Turn expected user errors into MCP tool errors whose message reaches the client."""
    if tool_error is None:
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (FileNotFoundError, KeyError, ValueError, ImportError) as e:
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            raise tool_error(f"{type(e).__name__}: {msg}") from e

    return wrapper


def build_server():
    """Create the MCP server with all MicroFlow tools registered."""
    cls = _server_class()
    server = cls("microflow", instructions=INSTRUCTIONS + " " + GUIDANCE)
    tool_error = _tool_error_class()
    for name, fn in TOOLS.items():
        kw = {"name": name, "description": (fn.__doc__ or "").strip()}
        ann = _annotations(name in _READ_ONLY)
        if ann is not None:
            kw["annotations"] = ann
        server.add_tool(_friendly(fn, tool_error), **kw)
    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
