"""Reports: deterministic narrative, self-contained HTML report and Markdown summary.

Main entry point: :func:`microflow.report.html.render_report`.
"""


def render_report(*args, **kwargs):
    from microflow.report.html import render_report as _render

    return _render(*args, **kwargs)


def render_markdown_summary(*args, **kwargs):
    from microflow.report.html import render_markdown_summary as _md

    return _md(*args, **kwargs)


__all__ = ["render_report", "render_markdown_summary"]
