r"""Generate an LLM-written report from a finished MicroFlow run — OUTPUT-ONLY.

Reads a ``*_pilot`` run directory **read-only** (transport_flow.parquet; and, if
present, the sibling ``*_loco_rigorous`` summary, ``permanova.json``,
``edge_rank_cutoff.json``) and writes a *new* report under ``<run-dir>/report/``.
It never edits the run's own artifacts, biology, math, or statistics.

Foundation model: drop a key in ``./.env`` (e.g. ``GEMINI_API_KEY`` +
``MICROFLOW_GEMINI_MODEL=gemini-2.5-flash-lite``). Provider/model are auto-resolved.

Two report paths:
  * **MCP-agent (default when servers are configured):** builds a pydantic_ai
    Agent wired to the MCP servers in ``microflow_mcp_servers.json`` and lets the
    model CALL them (pubmed concordance, web search, sequential reasoning, ... —
    whatever the user registered) to ground a narrative report. The agent is told
    every MicroFlow number/clade/direction is fixed input it must not change.
  * **Structured fallback (``--no-mcp`` or no servers):** the 3-step
    :func:`run_analyst` (PMID-validated biomarker interpretations), no tools.

Usage:
    uv run python scripts/microflow_report.py \
        --run-dir runs/crc_shotgun_multistudy_v1_pilot \
        --positive-label crc --negative-label control \
        --cohort-summary "7 cMD CRC shotgun studies (FRA/AUT/CHN/DEU/USA/ITA/JPN); leave-one-study-out."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from microflow.analyst.mcp_client.config import load_mcp_config
from microflow.config.secrets import load_dotenv_if_present


# --------------------------------------------------------------------------- #
# Shared: pull the fixed MicroFlow results out of a run dir (read-only).
# --------------------------------------------------------------------------- #
def _top_table(flow_path: Path, *, positive_label: str, top_k: int, q_max: float | None) -> pd.DataFrame:
    df = pd.read_parquet(flow_path)
    if q_max is not None and "bh_q" in df.columns:
        df = df[df["bh_q"] <= q_max]
    df = df.sort_values("w_e", ascending=False).head(top_k).copy()
    df["name"] = df["clade_label"] if "clade_label" in df.columns else df["clade_name"]
    return df


def _build_context_markdown(
    run_dir: Path, flow_path: Path, *, positive_label: str, negative_label: str,
    top_k: int, q_max: float | None,
) -> str:
    """Compact, fixed-results Markdown the report agent must not alter."""
    df = _top_table(flow_path, positive_label=positive_label, top_k=top_k, q_max=q_max)
    up = f"up_in_{positive_label}"
    lines = [
        f"Disease (positive class): {positive_label}   Control: {negative_label}",
        f"Top {len(df)} transport-flow clades (FDR q<= {q_max}), ranked by W1 contribution w_e = b_e*|f_e|:",
        "",
        "| rank | clade | direction | f_e | w_e | BH q |",
        "|---|---|---|---|---|---|",
    ]
    for i, (_, r) in enumerate(df.iterrows(), 1):
        direction = "up in " + (positive_label if str(r["direction"]) == up else negative_label)
        q = f"{float(r['bh_q']):.2g}" if "bh_q" in df.columns else "n/a"
        lines.append(f"| {i} | {r['name']} | {direction} | {float(r['f_e']):+.4f} | {float(r['w_e']):.4g} | {q} |")
    lines.append("")

    # sibling leave-one-study-out summary (…_pilot -> …_loco_rigorous)
    loco = run_dir.parent / run_dir.name.replace("_pilot", "_loco_rigorous") / "loco_rigorous_summary.json"
    if loco.exists():
        s = json.loads(loco.read_text())
        lines += [
            "Cross-study LOCO (leakage-clean, per-fold DEBIAS-M):",
            f"- macro AUROC: AutoGluon {s.get('macro_auroc_autogluon')}, RF {s.get('macro_auroc_rf')}",
            f"- macro AUPRC: AutoGluon {s.get('macro_auprc_autogluon')}, RF {s.get('macro_auprc_rf')}",
            "",
        ]
    perm = run_dir / "permanova.json"
    if perm.exists():
        p = json.loads(perm.read_text())
        bits = [f"{k}: R2={v.get('r2'):.4f}, p={v.get('p_value')}" for k, v in p.items()]
        lines += ["PERMANOVA (tree-Wasserstein): " + "; ".join(bits), ""]
    cutoff = run_dir / "edge_rank_cutoff.json"
    if cutoff.exists():
        c = json.loads(cutoff.read_text())
        knee = c.get("knee_kneedle", {})
        lines += [f"Edge-rank knee (Kneedle): top-{knee.get('k')} edges carry "
                  f"{knee.get('cum_w1_fraction')} of W1.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Model-string resolution (for the MCP agent path).
# --------------------------------------------------------------------------- #
def _resolve_model_string(provider_arg: str) -> str:
    from microflow.analyst.provider.pydantic_agent import (
        _resolve_model_for_provider,
        select_default_provider,
    )

    pa = provider_arg.strip()
    if pa.lower() == "auto":
        chosen = select_default_provider()
        if chosen is None:
            raise SystemExit("[report] no API key found. Put GEMINI_API_KEY / ANTHROPIC_API_KEY / "
                             "OPENAI_API_KEY in ./.env (and optionally MICROFLOW_GEMINI_MODEL).")
        return chosen[1]
    if ":" in pa:
        return pa  # already a pydantic_ai model string
    if pa.lower() in ("gemini", "anthropic", "openai"):
        return _resolve_model_for_provider(pa.lower())
    raise SystemExit(f"[report] unknown --provider {pa!r}.")


# --------------------------------------------------------------------------- #
# Structured fallback (no MCP tools): the existing 3-step Analyst.
# --------------------------------------------------------------------------- #
def _run_structured(args, run_dir: Path, flow_path: Path, mcp_servers: list[str]) -> str:
    from microflow.analyst.provider import get_provider
    from microflow.analyst.runner import run_analyst

    df = _top_table(flow_path, positive_label=args.positive_label, top_k=args.top_k, q_max=args.q_max)
    up = f"up_in_{args.positive_label}"
    top_features = [
        {
            "feature_id": str(r.get("edge_id", r["name"])),
            "feature_name": str(r["name"]),
            "direction": "up_in_case" if str(r["direction"]) == up else "down_in_case",
            "effect_size": float(r["w_e"]),
            "q_value": float(r["bh_q"]) if "bh_q" in df.columns else None,
        }
        for _, r in df.iterrows()
    ]
    provider = get_provider(args.provider)
    out = run_analyst(
        provider=provider, top_features=top_features,
        target_label_positive=args.positive_label, target_label_negative=args.negative_label,
        cohort_summary=args.cohort_summary, conformal_coverage_kind=args.conformal_kind,
        empirical_coverage=args.empirical_coverage, abstention_rate=args.abstention_rate,
        n_samples=args.n_samples, cohort_population_summary=args.population_summary,
        cache_dir=str(run_dir / "report" / ".analyst_cache"),
    )
    (run_dir / "report").mkdir(parents=True, exist_ok=True)
    (run_dir / "report" / "analyst_output.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    head = [f"# MicroFlow report — {run_dir.name}",
            f"_model: {getattr(provider, 'model_name', args.provider)} · structured (no MCP) · "
            f"research-use-only_", "", f"## Headline\n\n{out.headline}", "", "## Key findings", ""]
    head += [f"{i}. {kf}" for i, kf in enumerate(out.key_findings, 1)]
    head += ["", "## Biomarker interpretations", ""]
    for bi in out.biomarker_interpretations:
        head += [f"### {bi.feature_name} ({bi.direction})", "", bi.narrative]
        for c in bi.citations:
            head.append(f"- PMID {c.pmid} — {c.title} ({', '.join(c.authors)}, {c.year})")
        head.append("")
    head += ["## Caveats", ""] + [f"- **[{cv.severity}/{cv.category}]** {cv.message}" for cv in out.caveats]
    return "\n".join(head)


def main() -> int:
    ap = argparse.ArgumentParser(description="Output-only LLM report from a MicroFlow run (MCP-tool-using).")
    ap.add_argument("--run-dir", required=True, help="a *_pilot run dir (read-only).")
    ap.add_argument("--positive-label", default="crc")
    ap.add_argument("--negative-label", default="control")
    ap.add_argument("--cohort-summary", required=True, help="one-paragraph cohort description.")
    ap.add_argument("--population-summary", default="Multiple countries; cross-study LOCO design.")
    ap.add_argument("--provider", default="auto", help="'auto' | gemini | anthropic | openai | 'prov:model'.")
    ap.add_argument("--mcp-config", default="src/microflow/config/microflow_mcp_servers.json")
    ap.add_argument("--no-mcp", action="store_true", help="skip MCP tools; use the structured Analyst.")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--q-max", type=float, default=0.05, help="only feed FDR-significant clades to the LLM.")
    ap.add_argument("--max-output-tokens", type=int, default=6000)
    # structured-fallback conformal context (prose only):
    ap.add_argument("--conformal-kind", default="per_cohort_diagnostic")
    ap.add_argument("--empirical-coverage", type=float, default=None)
    ap.add_argument("--abstention-rate", type=float, default=0.1)
    ap.add_argument("--n-samples", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    flow_path = run_dir / "transport_flow.parquet"
    if not flow_path.exists():
        raise SystemExit(f"[report] {flow_path} not found — point --run-dir at a *_pilot run.")

    load_dotenv_if_present()  # read ./.env so the API key + MICROFLOW_*_MODEL are in env
    mcp_cfg = load_mcp_config(args.mcp_config)
    mcp_servers = sorted(mcp_cfg.servers)
    use_mcp = bool(mcp_servers) and not args.no_mcp
    report_dir = run_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    if use_mcp:
        from microflow.reporting.agent_report import compose_report_sync

        model_string = _resolve_model_string(args.provider)
        print(f"[report] MCP path · model={model_string} · servers={mcp_servers}")
        context_md = _build_context_markdown(
            run_dir, flow_path, positive_label=args.positive_label,
            negative_label=args.negative_label, top_k=args.top_k, q_max=args.q_max,
        )
        (report_dir / "context.md").write_text(context_md, encoding="utf-8")  # provenance of fixed inputs
        try:
            md = compose_report_sync(
                model_string=model_string, config=mcp_cfg, context_markdown=context_md,
                max_output_tokens=args.max_output_tokens,
            )
        except ImportError as exc:
            raise SystemExit(f"[report] MCP path needs pydantic-ai + mcp extras: {exc}. "
                             f"Install with `uv sync --extra analyst`, or pass --no-mcp.") from exc
        header = (f"# MicroFlow report — {run_dir.name}\n"
                  f"_model: {model_string} · MCP: {', '.join(mcp_servers)} · research-use-only_\n\n")
        (report_dir / "analyst_report.md").write_text(header + md, encoding="utf-8")
    else:
        print(f"[report] structured path (no MCP) · servers={mcp_servers or 'none'}")
        md = _run_structured(args, run_dir, flow_path, mcp_servers)
        (report_dir / "analyst_report.md").write_text(md, encoding="utf-8")

    print(f"[report] wrote {report_dir}/analyst_report.md (+ context.md / analyst_output.json). "
          f"The run's own artifacts were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
