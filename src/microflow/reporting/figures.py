r"""Matplotlib figure generators for the report.

All figures are produced from typed concepts so the renderer surface is
narrow: an :class:`SHAPExplanation` becomes a bar chart, a list of
:class:`ConformalPredictionSet` becomes an abstention curve and a
set-size distribution, etc.

Each function returns a base64-encoded PNG string that the HTML
template embeds inline (``<img src="data:image/png;base64,...">``).
That keeps the report self-contained - a single file, no external
asset directory.
"""

from __future__ import annotations

import base64
import io
from collections import Counter

# ====================== TYPE CHECKING IMPORTS ======================
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from microflow.concepts.prediction import (
        ConformalPredictionSet,
        SHAPExplanation,
    )
# ===================================================================

__all__ = [
    "render_abstention_curve_png",
    "render_conformal_set_size_histogram_png",
    "render_per_cohort_coverage_png",
    "render_shap_top_features_png",
]


def _matplotlib_to_base64() -> tuple[object, object]:
    r"""Lazy matplotlib import."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.reporting.figures requires matplotlib; install with `[basic]` extra."
        ) from exc
    return matplotlib, plt


def _fig_to_png_base64(fig: object) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)  # type: ignore[attr-defined]
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_shap_top_features_png(explanation: SHAPExplanation, *, top_k: int = 15) -> str:
    r"""Horizontal bar chart of the top-k SHAP features for one sample."""
    _, plt = _matplotlib_to_base64()
    top = explanation.top_k(top_k)
    names = [name for name, _ in reversed(top)]
    values = [val for _, val in reversed(top)]

    fig, ax = plt.subplots(figsize=(7.0, 0.35 * len(top) + 1.0))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in values]
    ax.barh(names, values, color=colors)
    ax.axvline(0.0, linewidth=0.8, color="black")
    ax.set_xlabel("SHAP value (red = up, blue = down)")
    ax.set_title(f"Top {len(top)} features for sample {explanation.sample_id}")
    fig.tight_layout()
    png = _fig_to_png_base64(fig)
    plt.close(fig)
    return png


def render_abstention_curve_png(
    prediction_sets: list[ConformalPredictionSet], *, alpha_grid: tuple[float, ...] | None = None
) -> str:
    r"""Abstention rate vs. target miscoverage alpha.

    Because we have prediction sets only at the *fitted* alpha (not at
    every alpha), this function plots the empirical set-size distribution
    at the fitted alpha rather than a true alpha sweep. A title clarifies
    the interpretation. (A true sweep requires re-calibrating at each
    alpha and is out-of-scope for the report.)
    """
    _, plt = _matplotlib_to_base64()
    if not prediction_sets:
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        ax.text(0.5, 0.5, "No prediction sets to plot", ha="center", va="center")
        ax.axis("off")
        png = _fig_to_png_base64(fig)
        plt.close(fig)
        return png

    set_sizes = [ps.set_size for ps in prediction_sets]
    abstention_rate = sum(1 for s in set_sizes if s != 1) / len(set_sizes)
    alpha = prediction_sets[0].alpha
    sizes = Counter(set_sizes)
    keys = sorted(sizes.keys())
    counts = [sizes[k] for k in keys]

    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.bar([str(k) for k in keys], counts, color="#4c72b0")
    ax.set_xlabel("Conformal prediction-set size")
    ax.set_ylabel("Number of test samples")
    ax.set_title(
        f"Conformal set-size distribution at alpha={alpha:.2f}\n"
        f"(abstention rate = {abstention_rate:.1%})"
    )
    fig.tight_layout()
    png = _fig_to_png_base64(fig)
    plt.close(fig)
    return png


def render_conformal_set_size_histogram_png(
    prediction_sets: list[ConformalPredictionSet],
) -> str:
    r"""Alias for :func:`render_abstention_curve_png`."""
    return render_abstention_curve_png(prediction_sets)


def render_per_cohort_coverage_png(
    per_cohort_coverage: dict[str, float],
    *,
    target_alpha: float,
) -> str:
    r"""Per-cohort empirical coverage diagnostic (NOT a guarantee under cohort shift).

    The y-axis is labeled "empirical coverage (diagnostic)" - the wording
    matters; see :data:`microflow.reporting.language.CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT`.
    A horizontal line at ``1 - alpha`` shows the marginal target.
    """
    _, plt = _matplotlib_to_base64()
    cohorts = list(per_cohort_coverage.keys())
    values = [per_cohort_coverage[c] for c in cohorts]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.5 * len(cohorts) + 2.0), 3.5))
    ax.bar(cohorts, values, color="#55a868")
    ax.axhline(
        1.0 - target_alpha,
        color="black",
        linestyle="--",
        linewidth=0.8,
        label=f"target marginal = 1 - alpha = {1.0 - target_alpha:.2f}",
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("empirical coverage (diagnostic)")
    ax.set_xlabel("cohort")
    ax.set_title("Per-cohort empirical coverage (diagnostic of cohort-shift severity)")
    ax.legend(loc="lower right")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    png = _fig_to_png_base64(fig)
    plt.close(fig)
    return png
