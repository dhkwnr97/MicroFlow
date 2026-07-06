r"""PDF renderer (HTML -> PDF via WeasyPrint).

The HTML rendered by :func:`microflow.reporting.html.render_html_report`
is self-contained (inline base64 images), so WeasyPrint can convert it
in one shot without external asset lookup.
"""

from __future__ import annotations

from pathlib import Path

from microflow.reporting.assemble import ReportData
from microflow.reporting.html import render_html_report

__all__ = ["render_pdf_report"]


def render_pdf_report(
    report_data: ReportData,
    *,
    output_path: str | Path,
    max_shap_samples: int = 6,
) -> Path:
    r"""Render the report HTML and convert to PDF.

    Args:
        report_data: Output of :func:`microflow.reporting.assemble_report_data`.
        output_path: Destination ``.pdf`` path.
        max_shap_samples: Cap on SHAP figures (see
            :func:`render_html_report`).

    Returns:
        The path to the written PDF.

    Raises:
        ImportError: weasyprint not installed.
    """
    try:
        from weasyprint import HTML  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.reporting.pdf requires weasyprint; install with `[basic]` extra. "
            "Note that WeasyPrint also requires the cairo/pango system libraries."
        ) from exc

    html_str = render_html_report(report_data, max_shap_samples=max_shap_samples)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    HTML(string=html_str).write_pdf(str(out))
    return out
