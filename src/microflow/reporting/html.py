"""HTML report renderer using Jinja2.

Renders ``templates/report.html.j2`` from a :class:`ReportData`.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Final

from microflow.reporting.figures import (
    render_conformal_set_size_histogram_png,
    render_per_cohort_coverage_png,
    render_shap_top_features_png,
)
from microflow.reporting.language import (
    CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT,
    CONFORMAL_COVERAGE_MARGINAL_DESCRIPTION,
    RESEARCH_USE_ONLY_NOTICE,
)
from microflow.version import __version__

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from microflow.reporting.assemble import ReportData
# ===================================================================


__all__ = ["render_html_report"]


_TEMPLATE_PACKAGE: Final[str] = "microflow.reporting.templates"
_TEMPLATE_NAME: Final[str] = "report.html.j2"


@dataclass(frozen=True)
class _ShapFigureBundle:
    r"""Per-sample SHAP figure data for the HTML template."""

    sample_id: str
    png_data_uri: str


def _load_template_source() -> str:
    r"""Return the Jinja2 source string for ``report.html.j2``."""
    try:
        return (
            resources.files(_TEMPLATE_PACKAGE).joinpath(_TEMPLATE_NAME).read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError, AttributeError):
        # Fallback: locate via __file__.
        from microflow.reporting import templates as _tplmod  # type: ignore

        path = Path(_tplmod.__file__).parent / _TEMPLATE_NAME
        return path.read_text(encoding="utf-8")


def render_html_report(
    report_data: ReportData,
    *,
    output_path: str | Path | None = None,
    max_shap_samples: int = 6,
) -> str:
    r"""Render the report HTML.

    Args:
        report_data: Output of :func:`microflow.reporting.assemble_report_data`.
        output_path: If provided, write the HTML to this path.
        max_shap_samples: Cap on the number of SHAP figures to render
            (rendering one figure per sample is too heavy for large
            cohorts). Default 6 - the top-ranked samples are shown.

    Returns:
        The rendered HTML string.

    Raises:
        ImportError: jinja2 / matplotlib not installed.
    """
    try:
        from jinja2 import BaseLoader, Environment, select_autoescape
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.reporting.html requires jinja2; install with `[basic]` extra."
        ) from exc

    env = Environment(
        loader=BaseLoader(),
        autoescape=select_autoescape(enabled_extensions=("html", "j2", "html.j2")),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.from_string(_load_template_source())

    # Conformal set-size figure (always shown).
    conformal_set_size_figure = (
        render_conformal_set_size_histogram_png(list(report_data.conformal_sets))
        if report_data.conformal_sets
        else None
    )

    per_cohort_coverage_figure = (
        render_per_cohort_coverage_png(
            report_data.per_cohort_coverage, target_alpha=report_data.target_alpha
        )
        if report_data.per_cohort_coverage
        else None
    )

    shap_figures = [
        _ShapFigureBundle(
            sample_id=exp.sample_id,
            png_data_uri=render_shap_top_features_png(exp),
        )
        for exp in list(report_data.shap_explanations)[:max_shap_samples]
    ]

    html = template.render(
        title=report_data.title,
        generated_at=report_data.generated_at,
        target_alpha=report_data.target_alpha,
        qc_verdicts=report_data.qc_verdicts,
        analyst_output=report_data.analyst_output,
        conformal_set_size_figure=conformal_set_size_figure,
        per_cohort_coverage_figure=per_cohort_coverage_figure,
        shap_figures=shap_figures,
        conformal_coverage_diagnostic_caveat=CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT,
        conformal_coverage_marginal_description=CONFORMAL_COVERAGE_MARGINAL_DESCRIPTION,
        research_use_only_notice=RESEARCH_USE_ONLY_NOTICE,
        microflow_version=__version__,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
    return html
