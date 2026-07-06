r"""Pydantic schema for the configuration TOML.

Loads ``microflow/config/defaults.toml`` and optionally merges a
user-supplied ``microflow.toml`` at the project root. Returns a
strict, frozen :class:`MicroFlowConfig` that every consumer reads from
- nobody touches the TOML directly.
"""

from __future__ import annotations

import os
import tomllib
from importlib import resources
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "AnalystConfig",
    "AutoMLConfig",
    "CLRConfig",
    "ConformalConfig",
    "EncoderConfig",
    "ManifoldConfig",
    "MicroFlowConfig",
    "RFMConfig",
    "ReproducibilityConfig",
    "SinkhornConfig",
    "load_config",
]


DEFAULT_CONFIG_PATH: Final[str] = "microflow/config/defaults.toml"


_CONFIG_MODEL_CONFIG = ConfigDict(strict=True, frozen=True, extra="forbid")


class ManifoldConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    latent_dim: int = Field(32, gt=0)
    curvature: float = Field(1.0, gt=0.0)
    boundary_buffer: float = Field(1e-5, gt=0.0, lt=1.0)


class RFMConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    num_layers: int = Field(4, ge=2)
    hidden_width: int = Field(256, gt=0)
    base_sigma: float = Field(0.7, gt=0.0)
    cfg_drop_prob: float = Field(0.1, ge=0.0, le=1.0)
    cfg_guidance_scale: float = Field(1.5, ge=0.0)
    sampling_num_steps: int = Field(50, ge=1)
    loss_weighted: bool = True


class SinkhornConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    blur: float = Field(0.05, gt=0.0)
    p: int = Field(2, ge=1)
    lambda_dist: float = Field(0.5, ge=0.0)
    lambda_pair: float = Field(1.0, ge=0.0)


class EncoderConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    hidden_width: int = Field(256, gt=0)
    depth: int = Field(3, ge=1)


class ConformalConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    alpha: float = Field(0.1, gt=0.0, lt=1.0)
    coverage_interpretation: Literal["marginal", "per_cohort_diagnostic"] = "marginal"


class AnalystConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    default_provider: Literal["anthropic", "openai", "gemini"] = "gemini"
    default_anthropic_model: str = "claude-sonnet-4-6"
    default_openai_model: str = "gpt-4o"
    default_gemini_model: str = "gemini-3.0-flash"
    budget_ceiling_usd: float = Field(1.0, gt=0.0)
    prompt_template_version: str = "analyst-v0.1"


class CLRConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    pseudocount: float = Field(0.5, gt=0.0)


class AutoMLConfig(BaseModel):
    r"""FLAML auto-tuning settings for the LightGBM baseline classifier.

    v5 defaults (per ``v5_03 section 5`` / ``v5_05 lines 121-184``):
        * ``metric="ap"`` (AUPRC) - appropriate under cohort class imbalance.
          Calibration-aware enough to feed split-conformal downstream.
        * ``time_budget_seconds=600`` (10 min per outer fold).
        * ``enabled=True`` so biologists get tuning for free.

    The CLI flag ``--tune-seconds`` lets biologists shorten the budget for a
    coffee-break analyze run. ``class_weight="balanced"`` is enforced in
    ``downstream/baseline.py`` and is not configurable here.
    """

    model_config = _CONFIG_MODEL_CONFIG
    enabled: bool = True
    time_budget_seconds: int = Field(600, ge=5)
    metric: Literal["log_loss", "roc_auc", "accuracy", "f1", "ap"] = "ap"


class ReproducibilityConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    seed: int = Field(20260514)


class MicroFlowConfig(BaseModel):
    model_config = _CONFIG_MODEL_CONFIG
    manifold: ManifoldConfig = ManifoldConfig()
    rfm: RFMConfig = RFMConfig()
    sinkhorn: SinkhornConfig = SinkhornConfig()
    encoders: EncoderConfig = EncoderConfig()
    conformal: ConformalConfig = ConformalConfig()
    analyst: AnalystConfig = AnalystConfig()
    clr: CLRConfig = CLRConfig()
    automl: AutoMLConfig = AutoMLConfig()
    reproducibility: ReproducibilityConfig = ReproducibilityConfig()


def _load_defaults() -> dict[str, object]:
    r"""Read the packaged defaults.toml as a dict."""
    try:
        text = (
            resources.files("microflow.config")
            .joinpath("defaults.toml")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, AttributeError):  # pragma: no cover
        from microflow import config as _cfg

        text = (Path(_cfg.__file__).parent / "defaults.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def _merge(a: dict[str, object], b: dict[str, object]) -> dict[str, object]:
    r"""Recursively merge ``b`` into ``a`` (b overrides). Pure function."""
    out: dict[str, object] = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)  # type: ignore[arg-type]
        else:
            out[k] = v
    return out


def _apply_env_overrides(config: MicroFlowConfig) -> MicroFlowConfig:
    r"""Apply MICROFLOW_* environment overrides after TOML validation."""
    updates: dict[str, object] = {}

    provider = os.environ.get("MICROFLOW_ANALYST_PROVIDER", "").strip()
    if provider:
        updates["default_provider"] = provider

    gemini_model = os.environ.get("MICROFLOW_GEMINI_MODEL", "").strip()
    if gemini_model:
        updates["default_gemini_model"] = gemini_model

    anthropic_model = os.environ.get("MICROFLOW_ANTHROPIC_MODEL", "").strip()
    if anthropic_model:
        updates["default_anthropic_model"] = anthropic_model

    openai_model = os.environ.get("MICROFLOW_OPENAI_MODEL", "").strip()
    if openai_model:
        updates["default_openai_model"] = openai_model

    if not updates:
        return config

    return config.model_copy(update={"analyst": config.analyst.model_copy(update=updates)})


def load_config(override_path: str | Path | None = None) -> MicroFlowConfig:
    r"""Load defaults plus an optional override TOML.

    Args:
        override_path: Optional ``microflow.toml`` at the project root.

    Returns:
        Validated :class:`MicroFlowConfig`.
    """
    defaults = _load_defaults()
    if override_path is not None:
        p = Path(override_path)
        if p.exists():
            with p.open("rb") as fh:
                user = tomllib.load(fh)
            defaults = _merge(defaults, user)
    config = MicroFlowConfig.model_validate(defaults)
    return _apply_env_overrides(config)
