r"""Report generation: PDF + HTML output for biologists.

The user-visible *deliverable* of MicroFlow. Inputs are the typed
concepts produced upstream (predictions, conformal sets, SHAP, the
AnalystOutput); outputs are an HTML file and a PDF rendered from it.

Submodules:
    language:  Verbatim caveat blocks (FINAL_AUDIT section E1 -
               load-bearing copy that must not drift).
    figures:   matplotlib renderers for SHAP, abstention curve,
               per-cohort coverage, conformal-set-size distribution.
    assemble:  Gather typed concepts into a single :class:`ReportData`.
    html:      Jinja2 -> HTML.
    pdf:       WeasyPrint HTML -> PDF.
"""

from __future__ import annotations

from microflow.reporting.assemble import (
    ReportData,
    assemble_report_data,
)
from microflow.reporting.html import render_html_report
from microflow.reporting.language import (
    CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT,
    CONFORMAL_COVERAGE_MARGINAL_DESCRIPTION,
    RESEARCH_USE_ONLY_NOTICE,
)
from microflow.reporting.pdf import render_pdf_report

__all__ = [
    "CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT",
    "CONFORMAL_COVERAGE_MARGINAL_DESCRIPTION",
    "RESEARCH_USE_ONLY_NOTICE",
    "ReportData",
    "assemble_report_data",
    "render_html_report",
    "render_pdf_report",
]
