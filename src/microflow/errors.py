r"""Domain-specific exception types raised by MicroFlow code.

Per ``.claude/rules/mcp-server-conventions.md`` line 40, MCP tool functions
raise :class:`MCPToolError(message, recoverable)` rather than
``ValueError``/``assert``/``return None``. The agent layer dispatches on
``recoverable`` to decide whether to replan or to halt.

Pipeline-level errors (DataFrame schema violation, manifest mismatch,
cache miss) get more specific subclasses below so callers can catch
narrowly without scraping error strings.

A note on Pydantic ``ValidationError``: this is raised by Pydantic itself
during concept construction and is not a MicroFlow type. Calling code that
wants to convert a Pydantic ``ValidationError`` into one of our types must
do so explicitly via :func:`wrap_validation_error`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from pydantic import ValidationError
# ===================================================================

__all__ = [
    "AnalystBudgetExceededError",
    "AnalystCopyrightError",
    "ConformalCalibrationError",
    "DataSchemaError",
    "MCPToolError",
    "ManifestConflictError",
    "ManifoldNumericError",
    "MicroFlowError",
    "wrap_validation_error",
]


class MicroFlowError(Exception):
    r"""Root of MicroFlow's exception hierarchy.

    All MicroFlow-raised exceptions inherit from this, so callers can catch
    everything we raise (and nothing third-party) with a single ``except``.
    """


class MCPToolError(MicroFlowError):
    r"""Raised by every MCP tool function on user-visible failure.

    Attributes:
        message: Human-readable description (also passed to ``Exception``).
        recoverable: If True, the LangGraph agent layer should re-plan
            around this failure (e.g., retry with different parameters).
            If False, halt the state machine and surface the error.
        tool_name: Name of the tool function that failed (optional).
        payload: Arbitrary diagnostic payload (optional).
    """

    def __init__(
        self,
        message: str,
        *,
        recoverable: bool,
        tool_name: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.recoverable = recoverable
        self.tool_name = tool_name
        self.payload = payload or {}

    def __repr__(self) -> str:
        return (
            f"MCPToolError(message={self.message!r}, recoverable={self.recoverable!r}, "
            f"tool_name={self.tool_name!r})"
        )


class DataSchemaError(MicroFlowError):
    r"""Raised when a DataFrame fails its Pandera schema check.

    Used by I/O helpers that want to surface schema errors with a
    biologist-friendly suffix (which file, which column, suggested fix).
    """


class ManifestConflictError(MicroFlowError):
    r"""Raised when writing to a ``data/processed/`` path would overwrite an
    artifact whose existing manifest disagrees with the new run's input hash.

    See ``.claude/rules/data-cache-manifest.md`` line 83 ("No silent
    overwrites").
    """


class ConformalCalibrationError(MicroFlowError):
    r"""Raised when a conformal-predictor's calibration set is too small or
    invalid for the requested ``alpha`` (e.g., calibration fold has fewer
    samples than ``1/alpha``).
    """


class ManifoldNumericError(MicroFlowError):
    r"""Raised when a Poincare-ball operation produces a NaN/inf gradient or
    a point that violates the inside-ball invariant.

    The :mod:`microflow.generative.manifold.numerics` layer raises this; the
    ``manifold-debugger`` agent uses it as a dispatch signal.
    """


class AnalystCopyrightError(MicroFlowError):
    r"""Raised when the Analyst output violates one of the hard copyright
    invariants (quote length, one-per-PMID).

    These are also enforced as Pydantic validators at the
    :class:`microflow.concepts.analyst.Citation` and
    :class:`microflow.concepts.analyst.AnalystOutput` boundaries; this
    exception is the higher-level form that the Analyst runner raises
    after catching the Pydantic ValidationError.
    """


class AnalystBudgetExceededError(MicroFlowError):
    r"""Raised when an Analyst call would push the cumulative per-provider
    spend above the configured ceiling.

    See ``.claude/hooks/anthropic-budget.sh`` for the hard ceiling
    (currently $8 of $10 program budget).
    """


def wrap_validation_error(exc: ValidationError, *, prefix: str | None = None) -> DataSchemaError:
    r"""Convert a Pydantic ValidationError into a DataSchemaError.

    Useful at I/O boundaries where we want to add biologist-friendly
    context (file path, row number) without losing the Pydantic error
    details.
    """
    head = f"{prefix}: " if prefix else ""
    return DataSchemaError(f"{head}{exc!s}")
