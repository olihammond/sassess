"""Single-curve automated SAS fitting engine with parallel candidate search.

Everything lives in memory on :class:`AnalysisState`: no on-disk session scratch
directories, no per-call subprocesses. Candidate models run in parallel via
``ProcessPoolExecutor`` when ``workers > 1`` and fall back to in-process
execution for single candidates or ``workers=1``.
"""

from __future__ import annotations

import builtins
import concurrent.futures
import copy
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from iquana import IQuana

from sassess.data import (
  AssessmentError,
  FitTimeout,
  active_arrays,
  configure_fitter_data,
  deserialize_data,
  drop_points_without_uncertainty,
  dropped_points_note,
  inspect_data,
  invalid_points_note,
  load_example,
  load_file,
  normalize_value,
  quiet_science,
  resolution_type,
  round_sig,
  serialize_data,
  time_limit,
)
from sassess.diagnostics import (
  RUNS_Z_SYSTEMATIC,
  assess_fit,
  baseline_models,
  describe_features,
  is_undetermined,
  residual_diagnostics,
)
from sassess.guess import CAUTION, GuessUnavailable, guess_status, suggest_models
from sassess.ranking import (
  CONTRAST_NOTE,
  alternative_starts,
  apply_scale_cap,
  bic,
  default_free_parameters,
  expression_of,
  fit_contrast_instead_of_scale,
  hard_limits,
  merge_fixed_parameters,
  parse_fixed_parameters,
  parse_init_parameters,
  parse_parameter_bounds,
  particle_slds,
  rank_candidates,
  ranking_note,
  rescale_contrast,
  scale_limit,
  solve_scale_background,
  split_models,
  validate_model_names,
  validate_parameter_constraints,
)

MAX_CANDIDATES = 6
MAX_BASELINES = 2
CANDIDATE_FIT_SECONDS = 20.0
CANDIDATE_METHOD_SECONDS = 30.0
FIT_SECONDS = 60.0
EXTRA_STARTS = 6
RESTART_SECONDS = 25.0
RESTART_MAX_CURVE_SECONDS = 0.5
DEFAULT_FIT_STEPS = 200
LIMITED_FIT_STEPS = 30
DEGENERATE_CORRELATION = 0.999
PREFACTOR_NAMES = ("volfraction", "vol_frac")
PREFACTOR_CORRELATION = 0.95
STRONG_CORRELATION = 0.95
VALID_FIT_METHODS = frozenset({"lm", "amoeba", "de"})
VALID_PD_DISTRIBUTIONS = frozenset(
  {"gaussian", "schulz", "lognormal", "rectangle", "boltzmann", "uniform"}
)

SINGLE_SHELL_COUNTERPART = {
  "multilayer_vesicle": ("n_shells", "vesicle"),
  "onion": ("n_shells", "core_shell_sphere"),
  "core_multi_shell": ("n", "core_shell_sphere"),
}
COUNTERPART_PARAMETERS = {
  "vesicle": {"thick_shell": "thickness"},
  "core_shell_sphere": {
    "radius_core": "radius",
    "thickness1": "thickness",
    "sld_out1": "sld_shell",
    "sld1": "sld_shell",
  },
}

_NON_ACTIONABLE_WARNINGS = frozenset(
  {"Deprecated: use of problem.fitness will be removed at some point"}
)
_NON_ACTIONABLE_PREFIXES = (
  "Support for the 'engine' argument is deprecated",
  "Setting the shape on a NumPy array has been deprecated",
)


def default_workers() -> int:
  """Default parallel worker count for candidate fitting."""
  raw = os.environ.get("SASSESS_WORKERS")
  if raw is not None:
    try:
      return max(1, int(raw))
    except ValueError:
      pass
  return max(1, min(4, (os.cpu_count() or 2)))


def filter_warnings(messages: list[str]) -> list[str]:
  out: list[str] = []
  for msg in messages:
    text = msg.strip()
    if not text or text in _NON_ACTIONABLE_WARNINGS:
      continue
    if text.startswith(_NON_ACTIONABLE_PREFIXES):
      continue
    out.append(text)
  return list(dict.fromkeys(out))


def strong_correlations(fit_result: dict[str, Any]) -> list[dict[str, Any]]:
  """Return parameter pairs with |correlation| >= 0.95 from the covariance matrix."""
  cov = fit_result.get("cov")
  labels = fit_result.get("cov_labels")
  if cov is None or not labels:
    return []
  try:
    rows = [[float(v) for v in row] for row in cov]
  except (TypeError, ValueError):
    return []
  if len(rows) != len(labels) or any(len(row) != len(labels) for row in rows):
    return []
  pairs: list[dict[str, Any]] = []
  for i in range(len(labels)):
    for j in range(i + 1, len(labels)):
      denom = math.sqrt(abs(rows[i][i] * rows[j][j]))
      if not denom or not math.isfinite(denom):
        continue
      corr = rows[i][j] / denom
      if math.isfinite(corr) and abs(corr) >= STRONG_CORRELATION:
        pairs.append(
          {
            "parameters": [str(labels[i]), str(labels[j])],
            "correlation": round(corr, 4),
          }
        )
  return pairs[:50]


def format_fit_result(fit_result: dict[str, Any]) -> dict[str, Any]:
  """Normalize an IQuana fit result into plain JSON-friendly fields."""
  fields = (
    "engine",
    "method",
    "chisq",
    "reduced_chisq",
    "n_points",
    "n_free",
    "dof",
    "converged",
    "message",
    "weighting_note",
    "cov_source",
    "on_bounds",
    "parameters",
  )
  out: dict[str, Any] = {
    key: normalize_value(fit_result[key]) for key in fields if key in fit_result
  }
  pairs = strong_correlations(fit_result)
  if pairs:
    out["strong_correlations"] = pairs
  return out


def parameter_table(fitter: IQuana, *, descriptions: bool = False) -> dict[str, Any]:
  table: dict[str, Any] = {}
  for name, config in fitter.params.items():
    row: dict[str, Any] = {
      "value": round_sig(config.get("value")),
      "min": round_sig(config.get("min")),
      "max": round_sig(config.get("max")),
      "vary": bool(config.get("vary", False)),
    }
    if descriptions and config.get("description"):
      row["description"] = str(config["description"])
    table[str(name)] = row
  return table


def _safe_pd_param(fitter: IQuana, name: str) -> dict[str, Any]:
  try:
    return dict(fitter.get_pd_param(name))
  except Exception:
    return {}


def polydispersity_table(fitter: IQuana) -> dict[str, Any]:
  table: dict[str, Any] = {}
  if not fitter.is_polydispersity_enabled():
    return table
  for name in fitter.get_polydisperse_parameters():
    config = _safe_pd_param(fitter, str(name))
    if not config.get("pd"):
      continue
    table[str(name)] = {
      "width": round_sig(config.get("pd")),
      "distribution": config.get("pd_type"),
      "vary": bool(config.get("vary", False)),
    }
  return table


def fit_residuals(fitter: IQuana) -> tuple[dict[str, Any], bool]:
  arrays = active_arrays(fitter.data)
  theory = np.asarray(fitter.calculate(), dtype=float)
  index = arrays["index"]
  if theory.shape == index.shape:
    theory = theory[index]
  elif theory.shape != arrays["q"].shape:
    return {}, "di" in arrays
  return (
    residual_diagnostics(arrays["q"], arrays["i"], theory, arrays.get("di")),
    "di" in arrays,
  )


def summarize_fit(
  fitter: IQuana,
  fit_result: dict[str, Any],
  conditional_on: list[str] | None = None,
  expression: str | None = None,
) -> dict[str, Any]:
  """Reduce an IQuana fit result to statistics, parameters, and a verdict."""
  formatted = format_fit_result(fit_result)
  residuals, has_uncertainties = fit_residuals(fitter)
  fitted: dict[str, Any] = {}
  fixed: dict[str, Any] = {}
  for name, entry in (formatted.get("parameters") or {}).items():
    if not isinstance(entry, dict):
      continue
    if entry.get("fixed"):
      fixed[name] = round_sig(entry.get("value"))
    else:
      fitted[name] = {
        "value": round_sig(entry.get("value")),
        "stderr": round_sig(entry.get("stderr")),
      }
      if is_undetermined(entry.get("value"), entry.get("stderr")):
        fitted[name]["undetermined"] = True
  statistics = {
    key: round_sig(formatted.get(key))
    for key in (
      "method",
      "reduced_chisq",
      "chisq",
      "dof",
      "n_points",
      "n_free",
      "converged",
    )
    if key in formatted
  }
  chisq, n_points, n_free = (
    formatted.get("chisq"),
    formatted.get("n_points"),
    formatted.get("n_free"),
  )
  if (
    isinstance(chisq, (int, float))
    and isinstance(n_points, int)
    and isinstance(n_free, int)
  ):
    statistics["bic"] = round_sig(chisq + n_free * math.log(max(n_points, 1)))
  return {
    "statistics": statistics,
    "fitted": fitted,
    "fixed": fixed,
    "polydispersity": polydispersity_table(fitter),
    "diagnostics": assess_fit(
      formatted,
      residuals,
      has_uncertainties=has_uncertainties,
      conditional_on=conditional_on,
      scale_cap=scale_limit(expression),
    ),
    "conditional_on": list(conditional_on or []),
    "residuals": residuals,
  }


def _dump_fitter_json(fitter: IQuana) -> str:
  with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
    tmp = Path(handle.name)
  try:
    fitter.save_analysis(str(tmp))
    return tmp.read_text(encoding="utf-8")
  finally:
    tmp.unlink(missing_ok=True)


def _load_fitter_json(payload: str) -> IQuana:
  with tempfile.NamedTemporaryFile(
    mode="w", suffix=".json", encoding="utf-8", delete=False
  ) as handle:
    handle.write(payload)
    tmp = Path(handle.name)
  try:
    return IQuana.load_analysis(str(tmp))
  finally:
    tmp.unlink(missing_ok=True)


def _trial_copy(fitter: IQuana) -> IQuana:
  return _load_fitter_json(_dump_fitter_json(fitter))


def _fit_budget(
  fitter: IQuana, *, budget_seconds: float = CANDIDATE_FIT_SECONDS
) -> tuple[dict[str, Any], float, int]:
  fitter.calculate()
  timer = time.perf_counter()
  fitter.calculate()
  per_curve = max(time.perf_counter() - timer, 1e-4)
  free = sum(1 for row in fitter.params.values() if row.get("vary"))
  steps = int(budget_seconds / (per_curve * (free + 2)))
  return {"steps": max(2, min(steps, DEFAULT_FIT_STEPS))}, per_curve, free


def _copy_free_params(source: IQuana, target: IQuana) -> None:
  """Transfer fitted free parameter values from a fast pre-fit into ``target``."""
  for name, row in target.params.items():
    if not row.get("vary") or name not in source.params:
      continue
    val = source.params[name].get("value")
    if not isinstance(val, (int, float)) or not math.isfinite(val):
      continue
    low, high = row.get("min"), row.get("max")
    if isinstance(low, (int, float)) and math.isfinite(low):
      val = max(val, float(low))
    if isinstance(high, (int, float)) and math.isfinite(high):
      val = min(val, float(high))
    try:
      target.set_param(str(name), value=float(val))
    except Exception:
      continue
  solve_scale_background(target, keep_bounds=True)


def _seed_from_guinier(
  fitter: IQuana,
  expression: str,
  rg_hint: float | None,
  known: dict[str, float],
) -> None:
  """Seed default size parameters from Guinier Rg when no library start exists."""
  if rg_hint is None or not math.isfinite(rg_hint) or rg_hint <= 0:
    return
  limits = hard_limits(expression)
  sphere_r = rg_hint * math.sqrt(5.0 / 3.0)
  has_length = "length" in fitter.params
  has_radius = "radius" in fitter.params or "radius_core" in fitter.params
  seeds: dict[str, float] = {
    "rg": rg_hint,
    "radius": rg_hint * 0.6 if has_length else sphere_r,
    "radius_polar": sphere_r,
    "radius_equatorial": sphere_r,
    "radius_minor": sphere_r,
    "radius_major": sphere_r,
    "radius_a": sphere_r,
    "radius_b": sphere_r,
    "radius_c": sphere_r,
    "radius_core": sphere_r * 0.85,
    "length": rg_hint * 2.5,
  }
  if not has_radius:
    seeds["thickness"] = rg_hint * 0.5
  for name, seed in seeds.items():
    if name in known or name not in fitter.params:
      continue
    hard_low, hard_high = limits.get(name, (0.0, math.inf))
    val = min(max(seed, max(hard_low, 1e-3)), hard_high)
    if not math.isfinite(val) or val <= 0:
      continue
    current = fitter.params[name]
    low, high = current.get("min"), current.get("max")
    try:
      fitter.set_param(
        name,
        value=val,
        min=min(float(low), val) if low is not None else None,
        max=max(float(high), val) if high is not None else None,
      )
    except Exception:
      pass


def configure_candidate(
  fitter: IQuana,
  expression: str,
  start: dict[str, Any] | None,
  fixed: dict[str, float] | None = None,
  *,
  init: dict[str, float] | None = None,
  bounds: dict[str, tuple[float, float]] | None = None,
  fit_contrast: bool = True,
  rg_hint: float | None = None,
) -> list[str]:
  """Apply starting values, fixed parameters, initial guesses, and bounded free parameters."""
  notes: list[str] = []
  values = dict((start or {}).get("parameters") or {})
  ordered = sorted(values, key=lambda name: not name.startswith("n_"))
  for name in ordered:
    if name.endswith("_mode") or name not in fitter.params:
      continue
    value = values[name]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
      continue
    current = fitter.params[name]
    low, high = current.get("min"), current.get("max")
    try:
      fitter.set_param(
        name,
        value=float(value),
        min=min(float(low), float(value)) if low is not None else None,
        max=max(float(high), float(value)) if high is not None else None,
      )
    except Exception as exc:
      notes.append(f"Start value for {name} was not applied: {exc}")

  for name, setting in ((start or {}).get("polydispersity") or {}).items():
    try:
      fitter.enable_polydispersity(True)
      fitter.set_pd_param(
        name, pd_width=float(setting["width"]), pd_type=setting["distribution"]
      )
    except Exception as exc:
      notes.append(f"Polydispersity for {name} was not applied: {exc}")

  known = {
    name: value for name, value in (fixed or {}).items() if name in fitter.params
  }
  for name, value in known.items():
    current = fitter.params[name]
    low, high = current.get("min"), current.get("max")
    fitter.set_param(
      name,
      value=value,
      min=min(float(low), value) if low is not None else None,
      max=max(float(high), value) if high is not None else None,
      vary=False,
    )

  user_init = {
    name: value
    for name, value in (init or {}).items()
    if name in fitter.params and name not in known
  }
  for name, value in user_init.items():
    current = fitter.params[name]
    low, high = current.get("min"), current.get("max")
    try:
      fitter.set_param(
        name,
        value=float(value),
        min=min(float(low), float(value)) if low is not None else None,
        max=max(float(high), float(value)) if high is not None else None,
      )
    except Exception as exc:
      notes.append(f"Initial value for {name} was not applied: {exc}")

  user_bounds = {
    name: pair
    for name, pair in (bounds or {}).items()
    if name in fitter.params and name not in known
  }

  if not values:
    _seed_from_guinier(fitter, expression, rg_hint, {**known, **user_init})
  if not values or known or user_init:
    solve_scale_background(
      fitter,
      fix_scale="scale" in known,
      fix_background="background" in known,
    )

  limits = hard_limits(expression)
  spread = 4.0 if start is not None else 10.0
  scale_spread = 10.0 if start is not None else 100.0
  arrays = active_arrays(fitter.data)
  typical = float(np.median(np.abs(arrays["i"]))) if arrays["i"].size else 1.0
  free_names = list(default_free_parameters(fitter, expression))
  for name in user_init:
    if name not in free_names:
      free_names.append(name)
  for name in free_names:
    if name in known:
      continue
    value = float(fitter.params[name]["value"])
    hard_low, hard_high = limits.get(name, (-math.inf, math.inf))
    if name == "background":
      span = max(abs(value), typical * 1e-3, 1e-6)
      low, high = value - 3 * span, value + 3 * span
    elif name == "scale":
      if value <= 0:
        continue
      low, high = value / scale_spread, value * scale_spread
    elif value > 0:
      low, high = value / spread, value * spread
    elif name in user_init:
      span = max(abs(value), 1.0)
      low, high = value - span, value + span
    else:
      continue
    low, high = max(low, hard_low), min(high, hard_high)
    if name == "scale":
      cap = scale_limit(expression)
      if cap is not None:
        high = min(high, cap)
      value = min(value, high)
      low = min(low, value / 10.0)
      if not low < high:
        continue
      fitter.set_param(name, value=value, min=low, max=high, vary=True)
      continue
    if not (low < high and low <= value <= high):
      continue
    fitter.set_param(name, min=low, max=high, vary=True)

  apply_scale_cap(fitter, expression)

  for name, (req_low, req_high) in user_bounds.items():
    hard_low, hard_high = limits.get(name, (-math.inf, math.inf))
    low = max(req_low, hard_low)
    high = min(req_high, hard_high)
    if not low < high:
      notes.append(
        f"Bounds for {name} ({req_low:g}:{req_high:g}) fall outside model limits."
      )
      continue
    val = float(fitter.params[name]["value"])
    if name in user_init:
      val = min(max(user_init[name], low), high)
    elif not (low <= val <= high):
      val = math.sqrt(low * high) if low > 0 else 0.5 * (low + high)
    fitter.set_param(name, value=val, min=low, max=high, vary=True)

  if fit_contrast and "scale" not in user_bounds and "scale" not in user_init:
    fit_contrast_instead_of_scale(fitter, expression, known)
  return notes


def _degenerate_with_scale(
  fit_result: dict[str, Any], intensity: tuple[str, ...] = ("scale",)
) -> list[str]:
  labels = [str(label) for label in fit_result.get("cov_labels") or []]
  cov = fit_result.get("cov")
  references = [labels.index(name) for name in intensity if name in labels]
  if cov is None or not references:
    return []
  matrix = np.asarray(cov, dtype=float)
  if matrix.shape != (len(labels), len(labels)):
    return []
  names: list[str] = []
  for other, label in enumerate(labels):
    if other in references or label == "background":
      continue
    limit = (
      PREFACTOR_CORRELATION
      if label.startswith(PREFACTOR_NAMES)
      else DEGENERATE_CORRELATION
    )
    for index in references:
      denom = math.sqrt(abs(matrix[index, index] * matrix[other, other]))
      if denom and abs(matrix[index, other] / denom) >= limit:
        names.append(label)
        break
  return names


def _resolve_scale_degeneracy(
  fitter: IQuana,
  fit_result: dict[str, Any],
  initial: dict[str, float],
  options: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
  intensity: tuple[str, ...] = ("scale",)
  if not fitter.params.get("scale", {}).get("vary", True):
    intensity = tuple(
      name
      for name, row in fitter.params.items()
      if row.get("vary") and name.startswith("sld") and "solvent" not in name
    )
  names = _degenerate_with_scale(fit_result, intensity)
  if not names:
    return fit_result, []
  for name in names:
    fitter.set_param(
      name, value=initial.get(name, fitter.params[name]["value"]), vary=False
    )
  with time_limit(CANDIDATE_METHOD_SECONDS):
    refit = fitter.fit(engine="bumps", method="lm", **options)
  notes = [
    f"{name} only rescales the intensity in this model, so it cannot be "
    f"separated from {' / '.join(intensity)}. It is held at "
    f"{fitter.params[name]['value']:.4g} (its starting value); only the "
    "product with scale is determined."
    for name in names
  ]
  return refit, notes


def _with_fitted_spread(
  fitter: IQuana,
  start: dict[str, Any] | None,
  fit_result: dict[str, Any],
) -> tuple[IQuana, dict[str, Any]]:
  spreads = (start or {}).get("polydispersity") or {}
  supported = {str(name) for name in fitter.get_polydisperse_parameters()}
  target = next(
    (
      name
      for name in spreads
      if name in supported and fitter.params.get(name, {}).get("vary")
    ),
    None,
  )
  if target is None:
    return fitter, fit_result
  try:
    trial = _trial_copy(fitter)
    trial.enable_polydispersity(True)
    trial.set_pd_param(
      target,
      pd_width=0.1,
      pd_type=str(spreads[target].get("distribution") or "schulz"),
      vary=True,
    )
    pd_options, pd_cost, _ = _fit_budget(trial)
    if pd_cost > RESTART_MAX_CURVE_SECONDS:
      return fitter, fit_result
    with time_limit(CANDIDATE_METHOD_SECONDS):
      refit = trial.fit(engine="bumps", method="lm", **pd_options)
  except Exception:
    return fitter, fit_result
  width = float(_safe_pd_param(trial, target).get("pd") or 0.0)
  if width <= 1e-3:
    return fitter, fit_result
  reduced = float(fit_result.get("reduced_chisq") or 1.0)
  scale = reduced if (math.isfinite(reduced) and reduced > 2.0) else 1.0
  base_chisq = float(fit_result.get("chisq") or math.inf)
  trial_chisq = float(refit.get("chisq") or math.inf)
  points = max(float(fit_result.get("n_points") or 1.0), 1.0)
  delta_bic = (trial_chisq - base_chisq) / scale + math.log(points)
  if math.isfinite(delta_bic) and delta_bic < -2.0:
    return trial, refit
  return fitter, fit_result


def _drop_fixed_polydispersity(
  fitter: IQuana,
  fit_result: dict[str, Any],
) -> tuple[IQuana, dict[str, Any], list[str]]:
  if not fitter.is_polydispersity_enabled():
    return fitter, fit_result, []
  notes: list[str] = []
  for name in [str(item) for item in fitter.get_polydisperse_parameters()]:
    setting = _safe_pd_param(fitter, name)
    width = float(setting.get("pd") or 0.0)
    if width <= 0 or setting.get("vary"):
      continue
    try:
      trial = _trial_copy(fitter)
      trial.set_pd_param(
        name, pd_width=0.0, pd_type=str(setting.get("pd_type") or "gaussian")
      )
      options, _, _ = _fit_budget(trial)
      with time_limit(CANDIDATE_METHOD_SECONDS):
        trial_result = trial.fit(engine="bumps", method="lm", **options)
    except Exception:
      continue
    if bic(trial_result) < bic(fit_result) - 2.0:
      fitter, fit_result = trial, trial_result
      notes.append(
        f"The fixed {width:.0%} polydispersity on {name} supplied by the curve "
        "library was removed: the fit is better without it (BIC improved)."
      )
  return fitter, fit_result, notes


def _refine_polydispersity(
  fitter: IQuana,
  fit_result: dict[str, Any],
) -> tuple[IQuana, dict[str, Any], str | None]:
  residuals, _ = fit_residuals(fitter)
  if not residuals or (residuals.get("runs_z") or 0.0) >= RUNS_Z_SYSTEMATIC:
    return fitter, fit_result, None
  supported = [str(name) for name in fitter.get_polydisperse_parameters()]
  free = {name for name, row in fitter.params.items() if row.get("vary")}
  active = [
    name
    for name in supported
    if fitter.is_polydispersity_enabled() and _safe_pd_param(fitter, name).get("pd")
  ]
  target = next(iter(active), None) or next(
    (name for name in supported if name in free), None
  )
  if target is None:
    return fitter, fit_result, None
  try:
    trial = _trial_copy(fitter)
    trial.enable_polydispersity(True)
    current = _safe_pd_param(trial, target)
    trial.set_pd_param(
      target,
      pd_width=float(current.get("pd") or 0.1),
      pd_type=str(current.get("pd_type") or "gaussian"),
      vary=True,
    )
    trial_options, _, _ = _fit_budget(trial)
    with time_limit(CANDIDATE_METHOD_SECONDS):
      trial_result = trial.fit(engine="bumps", method="lm", **trial_options)
  except Exception:
    return fitter, fit_result, None
  width = float(_safe_pd_param(trial, target).get("pd") or 0.0)
  if width <= 1e-3:
    return fitter, fit_result, None
  reduced = float(fit_result.get("reduced_chisq") or 1.0)
  scale = reduced if (math.isfinite(reduced) and reduced > 2.0) else 1.0
  base_chisq = float(fit_result.get("chisq") or math.inf)
  trial_chisq = float(trial_result.get("chisq") or math.inf)
  points = max(float(fit_result.get("n_points") or 1.0), 1.0)
  delta_bic = (trial_chisq - base_chisq) / scale + math.log(points)
  if math.isfinite(delta_bic) and delta_bic < -2.0:
    return (
      trial,
      trial_result,
      f"The polydispersity of {target} was fitted ({width:.3g} relative width) "
      "because the residuals were systematic; BIC improved.",
    )
  return fitter, fit_result, None


def _build_fitter(
  data: Any,
  model: str,
  structure_factor: str | None,
  q_range: dict[str, float | None],
) -> IQuana:
  fitter = IQuana()
  configure_fitter_data(
    fitter, data, q_min=q_range.get("q_min"), q_max=q_range.get("q_max")
  )
  fitter.set_model(model)
  if structure_factor:
    fitter.set_structure_factor(structure_factor)
  if resolution_type(fitter.data) == "none":
    fitter.set_resolution("none")
  return fitter


def _fit_candidate_worker(payload: dict[str, Any]) -> dict[str, Any]:
  """Picklable worker: fit one candidate model (with restarts & PD checks)."""
  data = deserialize_data(payload["data"])
  model = str(payload["model"])
  structure_factor = payload.get("structure_factor")
  start = payload.get("start")
  library_chisq_n = payload.get("library_chisq_n")
  origin = str(payload["origin"])
  fixed = payload.get("fixed") or {}
  init = payload.get("init") or {}
  bounds = payload.get("bounds") or {}
  q_range = payload.get("q_range") or {}
  start_note = payload.get("start_note")
  rg_hint = payload.get("rg_hint")

  expression = expression_of(model, structure_factor)
  candidate: dict[str, Any] = {"model": expression, "origin": origin}
  if start_note:
    candidate["note"] = start_note
  if library_chisq_n is not None:
    candidate["library_chisq_n"] = library_chisq_n
  warnings_out: list[str] = []
  started = time.perf_counter()

  try:
    with quiet_science(warnings_out):
      fitter = _build_fitter(data, model, structure_factor, q_range)
      notes = configure_candidate(
        fitter, expression, start, fixed, init=init, bounds=bounds, rg_hint=rg_hint
      )
      initial = {
        str(name): float(row["value"])
        for name, row in fitter.params.items()
        if isinstance(row.get("value"), (int, float))
      }
      methods = ("lm", "amoeba") if start is not None else ("amoeba", "lm")
      options, per_curve, free = _fit_budget(fitter)
      prefit_fitter: IQuana | None = None
      prefit_result: dict[str, Any] | None = None
      prefit_converged = False

      # Two-stage pre-fit for slow evaluations (typically multi-axis library PD or
      # pinhole-smeared 2D integrals): find the parameter basin on a fast
      # monodisperse/unsmeared copy first, then polish the full model.
      if options["steps"] < LIMITED_FIT_STEPS:
        has_pd = fitter.is_polydispersity_enabled()
        has_res = resolution_type(fitter.data) != "none"
        if has_pd or has_res:
          try:
            fast = _build_fitter(data, model, structure_factor, q_range)
            plain_start = {**start, "polydispersity": {}} if start is not None else None
            configure_candidate(
              fast,
              expression,
              plain_start if has_pd else start,
              fixed,
              init=init,
              bounds=bounds,
              rg_hint=rg_hint,
            )
            if not has_pd and has_res:
              fast.set_resolution("none")
            fast_options, fast_cost, _ = _fit_budget(fast)
            if fast_cost < per_curve * 0.5:
              with time_limit(CANDIDATE_METHOD_SECONDS):
                fast_res = fast.fit(engine="bumps", method="lm", **fast_options)
              _copy_free_params(fast, fitter)
              prefit_converged = fast_options["steps"] >= LIMITED_FIT_STEPS
              if has_pd:
                prefit_fitter, prefit_result = fast, fast_res
          except Exception:
            pass

      if options["steps"] < LIMITED_FIT_STEPS and not prefit_converged:
        notes.append(
          f"{expression} is slow to evaluate ({per_curve:.2f} s per curve): its "
          f"automatic fit was limited to {options['steps']} iterations."
        )
        candidate["limited_iterations"] = True
      fit_result: dict[str, Any] | None = None
      for method in methods:
        try:
          with time_limit(CANDIDATE_METHOD_SECONDS):
            fit_result = fitter.fit(engine="bumps", method=method, **options)
        except Exception as exc:
          notes.append(f"{expression}: {method} failed: {str(exc)[:160]}")
          continue
        if start is not None:
          break
      prefit_adopted = False
      if prefit_fitter is not None and prefit_result is not None:
        if fit_result is None or bic(prefit_result) < bic(fit_result) - 2.0:
          fitter, fit_result = prefit_fitter, prefit_result
          per_curve = _fit_budget(fitter)[1]
          prefit_adopted = True
          candidate.pop("limited_iterations", None)
          notes.append(
            f"{expression} fit faster and better without the library's fixed "
            "polydispersity (monodisperse pre-fit adopted)."
          )
      if fit_result is None:
        raise RuntimeError("; ".join(notes) or "no fit result")

      restarts = 0
      has_spread = bool((start or {}).get("polydispersity"))
      if free >= 2 and (per_curve <= RESTART_MAX_CURVE_SECONDS or has_spread):
        best_bic = bic(fit_result)
        deadline = time.perf_counter() + RESTART_SECONDS
        trials: list[dict[str, float]] = (
          [] if prefit_adopted else ([{}] if has_spread else [])
        )
        trials += alternative_starts(fitter.params, expression, EXTRA_STARTS)
        plain = {**start, "polydispersity": {}} if start is not None else None
        for trial in trials:
          if time.perf_counter() > deadline:
            break
          restarts += 1
          try:
            other = _build_fitter(data, model, structure_factor, q_range)
            configure_candidate(
              other,
              expression,
              plain,
              fixed,
              init=init,
              bounds=bounds,
              rg_hint=rg_hint,
            )
            for name, value in trial.items():
              if name not in other.params:
                continue
              row = other.params[name]
              lo, hi = row.get("min"), row.get("max")
              val = float(value)
              if isinstance(lo, (int, float)) and math.isfinite(lo):
                val = max(val, float(lo))
              if isinstance(hi, (int, float)) and math.isfinite(hi):
                val = min(val, float(hi))
              other.set_param(name, value=val)
            rescale_contrast(other)
            solve_scale_background(other, keep_bounds=True)
            other_options, other_cost, _ = _fit_budget(other)
            if other_cost > RESTART_MAX_CURVE_SECONDS:
              break
            with time_limit(CANDIDATE_METHOD_SECONDS):
              other_result = other.fit(engine="bumps", method="lm", **other_options)
          except Exception:
            continue
          if has_spread and time.perf_counter() <= deadline:
            other, other_result = _with_fitted_spread(other, start, other_result)
          other_bic = bic(other_result)
          if math.isfinite(other_bic) and other_bic < best_bic - 1e-4 * max(
            abs(best_bic), 1.0
          ):
            best_bic, fitter, fit_result = other_bic, other, other_result
            candidate["improved_by_restart"] = True
            candidate.pop("limited_iterations", None)
      candidate["starts_tried"] = restarts + 1

      procedure_notes: list[str] = []
      contrast = [
        name
        for name in particle_slds(expression)
        if fitter.params.get(name, {}).get("vary")
      ]
      if contrast and not fitter.params.get("scale", {}).get("vary", True):
        procedure_notes.append(
          CONTRAST_NOTE.format(
            cap=float(fitter.params["scale"]["value"]), names=", ".join(contrast)
          )
        )
        candidate["contrast_fitted"] = contrast
      final_options, _, _ = _fit_budget(fitter)
      fit_result, degenerate = _resolve_scale_degeneracy(
        fitter, fit_result, initial, final_options
      )
      procedure_notes += degenerate
      fitter, fit_result, dropped = _drop_fixed_polydispersity(fitter, fit_result)
      procedure_notes += dropped
      fitter, fit_result, spread_note = _refine_polydispersity(fitter, fit_result)
      if spread_note:
        procedure_notes.append(spread_note)
      summary = summarize_fit(fitter, fit_result, None, expression)
      if procedure_notes:
        candidate["procedure_notes"] = procedure_notes
      analysis_json = _dump_fitter_json(fitter)
      theory = np.asarray(fitter.calculate(), dtype=float).tolist()
  except Exception as exc:
    candidate["error"] = f"fit failed: {str(exc)[:200]}"
    return {"candidate": candidate}

  statistics = summary["statistics"]
  candidate.update(
    {
      "reduced_chisq": statistics.get("reduced_chisq"),
      "chisq": statistics.get("chisq"),
      "n_points": statistics.get("n_points"),
      "bic": statistics.get("bic"),
      "n_free": statistics.get("n_free"),
      "verdict": summary["diagnostics"]["verdict"],
      "fitted": {name: entry["value"] for name, entry in summary["fitted"].items()},
      "issues": summary["diagnostics"]["issues"][:3],
      "started_from": "curve library" if start is not None else "model defaults",
      "seconds": round(time.perf_counter() - started, 1),
    }
  )
  clean_notes = filter_warnings(
    [
      *notes,
      *(
        item
        for item in warnings_out
        if not item.startswith("Fitted parameter(s) at a bound")
        and "encountered in" not in item
      ),
    ]
  )
  return {
    "candidate": candidate,
    "summary": summary,
    "analysis_json": analysis_json,
    "theory": theory,
    "notes": clean_notes,
  }


def _single_shell_start(
  model: str, start: dict[str, Any] | None
) -> tuple[str, dict[str, Any]] | None:
  entry = SINGLE_SHELL_COUNTERPART.get(model)
  if entry is None or not start:
    return None
  count_name, simpler = entry
  params = dict(start.get("parameters") or {})
  shells = params.get(count_name)
  if not isinstance(shells, (int, float)) or shells > 1.5:
    return None
  mapping = COUNTERPART_PARAMETERS.get(simpler, {})
  translated: dict[str, Any] = {}
  for name, value in params.items():
    if name == count_name:
      continue
    key = mapping.get(name, name)
    if key is not None:
      translated[key] = value
  spreads = {
    (mapping.get(name, name) or name): value
    for name, value in (start.get("polydispersity") or {}).items()
  }
  return simpler, {"parameters": translated, "polydispersity": spreads}


@dataclass
class AnalysisState:
  """Complete in-memory state for a single 1D SAS dataset assessment."""

  data: Any
  source: dict[str, Any]
  data_info: dict[str, Any]
  features: dict[str, Any]
  q_range: dict[str, float | None] = field(
    default_factory=lambda: {"q_min": None, "q_max": None}
  )
  fixed_parameters: dict[str, float] = field(default_factory=dict)
  init_parameters: dict[str, float] = field(default_factory=dict)
  parameter_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
  suggestions: list[dict[str, Any]] = field(default_factory=list)
  guess_meta: dict[str, Any] = field(default_factory=dict)
  candidates: list[dict[str, Any]] = field(default_factory=list)
  candidate_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
  candidate_analyses: dict[str, str] = field(default_factory=dict)
  candidate_curves: dict[str, np.ndarray] = field(default_factory=dict)
  rescaled_bic: bool = False
  current_expression: str | None = None
  current_fitter: IQuana | None = None
  last_fit: dict[str, Any] | None = None
  guided_best_model: str | None = None
  guided_analysis_json: str | None = None
  guided_summary: dict[str, Any] | None = None
  guided_curve: np.ndarray | None = None
  conditional_on: list[str] = field(default_factory=list)
  fixed_after_fit: dict[str, Any] = field(default_factory=dict)
  unfitted_changes: list[str] = field(default_factory=list)
  notes: list[str] = field(default_factory=list)
  history: list[dict[str, Any]] = field(default_factory=list)

  @classmethod
  def from_file(cls, path: str | Path) -> AnalysisState:
    notes: list[str] = []
    with quiet_science(notes):
      data, provenance = load_file(Path(path))
    return cls._from_loaded(data, provenance, notes)

  @classmethod
  def from_example(cls, name: str) -> AnalysisState:
    notes: list[str] = []
    with quiet_science(notes):
      data, provenance = load_example(name)
    return cls._from_loaded(data, provenance, notes)

  @classmethod
  def _from_loaded(
    cls, data: Any, provenance: dict[str, Any], notes: list[str]
  ) -> AnalysisState:
    prov_data = provenance.get("data") or {}
    dropped = list(prov_data.get("excluded_points_without_dI") or [])
    n_invalid = int(prov_data.get("excluded_invalid_points") or 0)
    cleaned = data
    if not dropped:
      cleaned, extra_dropped = drop_points_without_uncertainty(cleaned)
      dropped.extend(extra_dropped)
    if n_invalid:
      notes.append(invalid_points_note(n_invalid))
    if dropped:
      notes.append(dropped_points_note(dropped))
    info = inspect_data(cleaned)
    if n_invalid:
      info["excluded_invalid_points"] = n_invalid
    if dropped:
      info["excluded_points_without_dI"] = dropped
    features = describe_features(cleaned)
    state = cls(
      data=cleaned,
      source=provenance,
      data_info=info,
      features=features,
      notes=filter_warnings(notes),
    )
    state.history.append({"step": "load", "source": provenance.get("file_name")})
    return state

  def _probe_data(self) -> Any:
    probe = IQuana()
    configure_fitter_data(
      probe,
      self.data,
      q_min=self.q_range.get("q_min"),
      q_max=self.q_range.get("q_max"),
    )
    return probe.data

  def _require_fitter(self) -> IQuana:
    if self.current_fitter is None:
      raise AssessmentError(
        "No model is currently set. Run guided analysis or call set_model first."
      )
    return self.current_fitter

  def data_summary(self) -> dict[str, Any]:
    return {
      key: self.data_info[key]
      for key in (
        "points_active",
        "actual_q_range",
        "has_intensity_errors",
        "resolution_type",
      )
      if key in self.data_info
    }

  def run_guided(
    self,
    *,
    max_candidates: int = 4,
    models: str | None = None,
    extra_models: str | None = None,
    fixed_parameters: str | None = None,
    sld: float | None = None,
    sld_solvent: float | None = None,
    init_parameters: str | None = None,
    parameter_bounds: str | None = None,
    q_min: float | None = None,
    q_max: float | None = None,
    workers: int | None = None,
    executor: concurrent.futures.ProcessPoolExecutor | None = None,
    on_progress: Callable[[str], None] | None = None,
  ) -> dict[str, Any]:
    """Run the full deterministic guided procedure (Guess -> parallel fits -> rank)."""
    if q_min is not None or q_max is not None:
      self.set_q_range(q_min=q_min, q_max=q_max)
      self.unfitted_changes.clear()
    fixed = merge_fixed_parameters(fixed_parameters, sld=sld, sld_solvent=sld_solvent)
    init = parse_init_parameters(init_parameters)
    bounds = parse_parameter_bounds(parameter_bounds)
    validate_parameter_constraints(fixed, init, bounds)
    self.fixed_parameters = dict(fixed)
    self.init_parameters = dict(init)
    self.parameter_bounds = dict(bounds)

    only_models = split_models(models)
    extras = split_models(extra_models)
    if only_models and extras:
      raise AssessmentError(
        "Use either --models (fit only those models) or --extra-models (add to curve-library screening), not both."
      )
    count = max(1, min(int(max_candidates), MAX_CANDIDATES))

    plan: list[
      tuple[str, str | None, dict[str, Any] | None, float | None, str, str | None]
    ] = []
    seen: set[tuple[str, str | None]] = set()

    def add(
      model: str,
      sf: str | None,
      start: dict[str, Any] | None,
      lib_chisq: float | None,
      origin: str,
      note: str | None = None,
    ) -> None:
      pair = (model, sf)
      if pair in seen:
        return
      seen.add(pair)
      plan.append((model, sf, start, lib_chisq, origin, note))

    guess_note: str | None = None
    if only_models:
      self.suggestions = []
      self.guess_meta = {
        "available": False,
        "reason": "Skipped curve-library screening because --models was specified.",
      }
      for model, sf in only_models:
        add(model, sf, None, None, "user specified")
    else:
      if on_progress:
        on_progress("Searching curve library for candidate models…")
      try:
        with quiet_science():
          guess = suggest_models(
            self._probe_data(),
            top=max(count + 2, 6),
            starting_values=count,
          )
        self.suggestions = list(guess["suggestions"])
        self.guess_meta = {
          "available": True,
          "library": guess["library"],
          "caution": CAUTION,
        }
      except GuessUnavailable as exc:
        self.suggestions = []
        guess_note = str(exc)
        self.guess_meta = {
          "available": False,
          "reason": guess_note,
          **guess_status(),
        }

      loadable_suggestions = [
        item for item in self.suggestions if item.get("loadable", True)
      ]
      for item in loadable_suggestions[:count]:
        add(
          item["model"],
          item.get("structure_factor"),
          item.get("start"),
          item.get("library_chisq_n"),
          "curve library",
          item.get("note"),
        )
        counterpart = _single_shell_start(item["model"], item.get("start"))
        if counterpart is not None:
          simpler, simpler_start = counterpart
          add(
            simpler,
            item.get("structure_factor"),
            simpler_start,
            None,
            "single-shell counterpart",
            f"Single-shell counterpart to {item['expression']}.",
          )

      for model, sf in extras:
        add(model, sf, None, None, "user specified")

      if not plan:
        for name in baseline_models(self.features):
          add(name, None, None, None, "shape fallback")
      else:
        baselines_added = 0
        for name in baseline_models(self.features):
          if baselines_added >= MAX_BASELINES:
            break
          if (name, None) not in seen:
            add(name, None, None, None, "baseline")
            baselines_added += 1

    guinier = self.features.get("guinier") or {}
    rg_hint = guinier.get("rg_angstrom")
    serialized = serialize_data(self.data)
    payloads = [
      {
        "data": serialized,
        "model": model,
        "structure_factor": sf,
        "start": start,
        "library_chisq_n": lib_chisq,
        "origin": origin,
        "fixed": fixed,
        "init": init,
        "bounds": bounds,
        "q_range": dict(self.q_range),
        "start_note": start_note,
        "rg_hint": rg_hint,
      }
      for model, sf, start, lib_chisq, origin, start_note in plan
    ]

    if on_progress:
      names = ", ".join(expression_of(m, sf) for m, sf, *_ in plan)
      on_progress(f"Fitting {len(plan)} candidate models ({names})…")

    n_workers = default_workers() if workers is None else max(1, int(workers))
    results = self._run_candidate_payloads(payloads, n_workers, executor)

    candidates: list[dict[str, Any]] = []
    self.candidate_summaries.clear()
    self.candidate_analyses.clear()
    self.candidate_curves.clear()
    self.current_fitter = None
    self.current_expression = None
    self.last_fit = None
    self.guided_best_model = None
    self.guided_analysis_json = None
    self.guided_summary = None
    self.guided_curve = None
    extra_notes: list[str] = []

    for item in results:
      cand = item["candidate"]
      candidates.append(cand)
      expr = cand["model"]
      if "summary" in item:
        self.candidate_summaries[expr] = item["summary"]
      if "analysis_json" in item:
        self.candidate_analyses[expr] = item["analysis_json"]
      if "theory" in item:
        self.candidate_curves[expr] = np.asarray(item["theory"], dtype=float)
      extra_notes.extend(item.get("notes") or [])

    calibrated = bool(self.data_info.get("has_intensity_errors"))
    self.rescaled_bic = rank_candidates(candidates, calibrated=calibrated)
    self.candidates = candidates
    self.notes = filter_warnings([*self.notes, *extra_notes])

    winner = next((c for c in candidates if "error" not in c), None)
    if winner is not None:
      self.select_candidate(winner["model"])
      self.guided_best_model = winner["model"]
      self.guided_analysis_json = self.candidate_analyses.get(winner["model"])
      self.guided_summary = copy.deepcopy(self.last_fit)
      curve = self.candidate_curves.get(winner["model"])
      self.guided_curve = None if curve is None else np.asarray(curve, dtype=float)
    self.history.append(
      {
        "step": "guided_analysis",
        "candidates": len(candidates),
        "winner": winner["model"] if winner else None,
      }
    )
    return self.guided_result(guess_note=guess_note)

  def _run_candidate_payloads(
    self,
    payloads: list[dict[str, Any]],
    workers: int,
    executor: concurrent.futures.ProcessPoolExecutor | None,
  ) -> list[dict[str, Any]]:
    if workers <= 1 or len(payloads) <= 1:
      return [_fit_candidate_worker(p) for p in payloads]
    if executor is not None:
      futures = [executor.submit(_fit_candidate_worker, p) for p in payloads]
      return [f.result() for f in futures]
    with concurrent.futures.ProcessPoolExecutor(
      max_workers=min(workers, len(payloads))
    ) as pool:
      futures = [pool.submit(_fit_candidate_worker, p) for p in payloads]
      return [f.result() for f in futures]

  def guided_result(self, *, guess_note: str | None = None) -> dict[str, Any]:
    calibrated = bool(self.data_info.get("has_intensity_errors"))
    out: dict[str, Any] = {
      "source": {
        key: self.source[key]
        for key in ("kind", "file_name", "name", "format")
        if key in self.source
      },
      "data": self.data_summary(),
      "features": self.features,
      "ranking_note": ranking_note(calibrated=calibrated, rescaled=self.rescaled_bic),
      "candidates": self.candidates,
      "best_model": self.current_expression,
      "fit": self.last_fit,
      "fixed_parameters": dict(self.fixed_parameters),
    }
    if self.init_parameters:
      out["init_parameters"] = dict(self.init_parameters)
    if self.parameter_bounds:
      out["parameter_bounds"] = {
        k: [low, high] for k, (low, high) in self.parameter_bounds.items()
      }
    if guess_note:
      out["guess_note"] = guess_note
    if self.notes:
      out["notes"] = list(self.notes)
    return out

  def select_candidate(self, expression: str) -> dict[str, Any]:
    """Switch the active model to one of the already-fitted candidates."""
    raw = self.candidate_analyses.get(expression)
    if raw is None:
      available = [c["model"] for c in self.candidates if "error" not in c]
      raise AssessmentError(
        f"No fitted candidate named '{expression}'. Available: "
        + (", ".join(available) or "none")
      )
    with quiet_science():
      self.current_fitter = _load_fitter_json(raw)
    self.current_expression = expression
    self.last_fit = copy.deepcopy(self.candidate_summaries.get(expression))
    self.conditional_on = []
    self.fixed_after_fit = {}
    self.unfitted_changes = []
    self.history.append({"step": "select_candidate", "model": expression})
    return {
      "model": expression,
      "parameters": parameter_table(self.current_fitter),
      "polydispersity": polydispersity_table(self.current_fitter),
      "fit": self.last_fit,
    }

  def set_model(
    self,
    model: str,
    *,
    structure_factor: str | None = None,
    fixed_parameters: str | None = None,
  ) -> dict[str, Any]:
    """Replace the active model with a new sasmodels form/structure factor."""
    if structure_factor is None and "@" in model:
      form, _, sf = model.partition("@")
      model = form.strip()
      structure_factor = sf.strip() or None
    validate_model_names(model, structure_factor)
    expression = expression_of(model, structure_factor)
    extra_fixed = parse_fixed_parameters(fixed_parameters)
    merged_fixed = {**self.fixed_parameters, **extra_fixed}
    if extra_fixed:
      self.fixed_parameters = merged_fixed
    active_init = {
      k: v for k, v in self.init_parameters.items() if k not in merged_fixed
    }
    active_bounds = {
      k: v for k, v in self.parameter_bounds.items() if k not in merged_fixed
    }
    rg_hint = (self.features.get("guinier") or {}).get("rg_angstrom")
    with quiet_science():
      fitter = _build_fitter(self.data, model, structure_factor, self.q_range)
      configure_candidate(
        fitter,
        expression,
        None,
        merged_fixed,
        init=active_init,
        bounds=active_bounds,
        rg_hint=rg_hint,
      )
    self.current_fitter = fitter
    self.current_expression = expression
    self.last_fit = None
    self.conditional_on = []
    self.fixed_after_fit = {}
    self.unfitted_changes.append(f"model changed to {expression}")
    self.history.append({"step": "set_model", "model": expression})
    return {
      "model": expression,
      "parameters": parameter_table(fitter, descriptions=True),
      "polydispersity": polydispersity_table(fitter),
      "unfitted_changes": list(self.unfitted_changes),
      "note": "Model set; call run_fit before finishing.",
    }

  def _track_conditional(
    self, name: str, *, value: float | None, vary: bool | None
  ) -> str | None:
    fitted = (self.last_fit or {}).get("fitted") or {}
    declared = name in self.fixed_parameters
    if vary is True:
      if name in self.conditional_on:
        self.conditional_on.remove(name)
      self.fixed_after_fit.pop(name, None)
      return None
    previous = fitted.get(name)
    if vary is not False or previous is None:
      if value is not None and name in self.fixed_after_fit:
        self.fixed_after_fit[name]["value"] = value
      return None
    fit_value, fit_error = previous.get("value"), previous.get("stderr")
    undetermined = is_undetermined(fit_value, fit_error)
    self.fixed_after_fit[name] = {
      "value": fit_value if value is None else value,
      "fitted_value": fit_value,
      "fitted_stderr": fit_error,
      "undetermined": undetermined,
    }
    if undetermined:
      if name in self.conditional_on:
        self.conditional_on.remove(name)
      return None
    tolerance = 0.0
    if isinstance(fit_value, (int, float)):
      tolerance = 0.02 * abs(fit_value)
      if isinstance(fit_error, (int, float)) and math.isfinite(fit_error):
        tolerance = max(tolerance, abs(fit_error))
    same = value is None or (
      isinstance(fit_value, (int, float)) and abs(value - fit_value) <= tolerance
    )
    if same and not declared:
      if name not in self.conditional_on:
        self.conditional_on.append(name)
      return (
        f"{name} was fixed at its own fitted value ({fit_value} ± {fit_error}). "
        "This does not improve the fit and only shrinks other uncertainties; "
        "the next fit will be flagged as conditional."
      )
    if name in self.conditional_on:
      self.conditional_on.remove(name)
    return None

  def set_parameter(
    self,
    name: str,
    *,
    value: float | None = None,
    min: float | None = None,
    max: float | None = None,
    vary: bool | None = None,
  ) -> dict[str, Any]:
    """Edit a parameter's value, bounds, or vary flag on the active model."""
    fitter = self._require_fitter()
    if name not in fitter.params:
      raise AssessmentError(
        f"Unknown parameter '{name}'. Available: {', '.join(fitter.params)}."
      )
    for label, num in (("value", value), ("min", min), ("max", max)):
      if num is not None and not math.isfinite(float(num)):
        raise AssessmentError(f"Parameter '{name}' {label} must be finite.")
    cap = scale_limit(self.current_expression) if name == "scale" else None
    if cap is not None:
      if max is not None and max > cap:
        max = cap
      if value is not None and value > cap:
        value = cap

    cur = fitter.params[name]
    cur_min = cur.get("min")
    cur_max = cur.get("max")
    hard_low, hard_high = (
      hard_limits(self.current_expression).get(name, (-math.inf, math.inf))
      if self.current_expression
      else (-math.inf, math.inf)
    )
    if cap is not None:
      hard_high = builtins.min(hard_high, cap)

    eff_min = float(min) if min is not None else cur_min
    eff_max = float(max) if max is not None else cur_max
    if min is not None and max is not None and float(min) >= float(max):
      raise AssessmentError(
        f"Invalid bounds for '{name}': min ({min:g}) must be less than max ({max:g})."
      )
    if value is not None:
      v = float(value)
      if min is None and eff_min is not None and v < float(eff_min):
        min = builtins.max(v, hard_low) if hard_low <= v else float(eff_min)
        eff_min = min
      if max is None and eff_max is not None and v > float(eff_max):
        max = builtins.min(v, hard_high) if v <= hard_high else float(eff_max)
        eff_max = max
    if (
      eff_min is not None
      and eff_max is not None
      and math.isfinite(float(eff_min))
      and math.isfinite(float(eff_max))
      and float(eff_min) >= float(eff_max)
    ):
      raise AssessmentError(
        f"Invalid bounds for '{name}': min ({float(eff_min):g}) must be less than "
        f"max ({float(eff_max):g})."
      )

    kwargs: dict[str, Any] = {}
    if value is not None:
      kwargs["value"] = float(value)
    if min is not None:
      kwargs["min"] = float(min)
    if max is not None:
      kwargs["max"] = float(max)
    if vary is not None:
      kwargs["vary"] = bool(vary)
    with quiet_science():
      fitter.set_param(name, **kwargs)
      apply_scale_cap(fitter, self.current_expression)
    warning = self._track_conditional(name, value=value, vary=vary)
    self.unfitted_changes.append(f"parameter {name}: {kwargs}")
    self.history.append({"step": "set_parameter", "name": name, **kwargs})
    out: dict[str, Any] = {
      "parameter": name,
      "setting": parameter_table(fitter)[name],
      "unfitted_changes": list(self.unfitted_changes),
    }
    if warning:
      out["warning"] = warning
    return out

  def set_polydispersity(
    self,
    parameter: str,
    *,
    width: float,
    distribution: str = "gaussian",
    vary: bool = False,
  ) -> dict[str, Any]:
    """Configure polydispersity on a supported size parameter."""
    fitter = self._require_fitter()
    supported = [str(p) for p in fitter.get_polydisperse_parameters()]
    if parameter not in supported:
      raise AssessmentError(
        f"'{parameter}' does not support polydispersity. Supported: "
        + (", ".join(supported) or "none")
      )
    pd_width = float(width)
    if not math.isfinite(pd_width) or pd_width < 0.0 or pd_width > 1.0:
      raise AssessmentError(
        f"Polydispersity width for '{parameter}' must be between 0 and 1 (got {width})."
      )
    dist = distribution.strip().lower() or "gaussian"
    if dist not in VALID_PD_DISTRIBUTIONS:
      raise AssessmentError(
        f"Unknown polydispersity distribution '{distribution}'. "
        f"Supported: {', '.join(sorted(VALID_PD_DISTRIBUTIONS))}."
      )
    with quiet_science():
      fitter.enable_polydispersity(True)
      fitter.set_pd_param(
        parameter,
        pd_width=pd_width,
        pd_type=dist,
        vary=bool(vary),
      )
    self.unfitted_changes.append(
      f"polydispersity {parameter}: width={pd_width}, distribution={dist}, vary={vary}"
    )
    self.history.append(
      {
        "step": "set_polydispersity",
        "parameter": parameter,
        "width": pd_width,
        "distribution": dist,
        "vary": vary,
      }
    )
    return {
      "polydispersity": polydispersity_table(fitter),
      "unfitted_changes": list(self.unfitted_changes),
    }

  def set_q_range(
    self, *, q_min: float | None = None, q_max: float | None = None
  ) -> dict[str, Any]:
    """Restrict (or reset when both are None) the fitted Q range."""
    if q_min is not None and (not math.isfinite(q_min) or q_min <= 0):
      raise AssessmentError(f"q_min must be a positive finite number (got {q_min}).")
    if q_max is not None and (not math.isfinite(q_max) or q_max <= 0):
      raise AssessmentError(f"q_max must be a positive finite number (got {q_max}).")
    if q_min is not None and q_max is not None and q_min >= q_max:
      raise AssessmentError(
        f"q_min ({q_min:g}) must be strictly less than q_max ({q_max:g})."
      )
    previous_q_range = dict(self.q_range)
    self.q_range = {"q_min": q_min, "q_max": q_max}
    with quiet_science():
      probe = self._probe_data()
      probe_info = inspect_data(probe)
    if probe_info["points_active"] < 5:
      self.q_range = previous_q_range
      raise AssessmentError(
        f"Q range [{q_min}, {q_max}] leaves only {probe_info['points_active']} "
        "active point(s); at least 5 are required."
      )
    with quiet_science():
      self.data_info = probe_info
      self.features = describe_features(probe)
      if self.current_fitter is not None:
        if q_min is None and q_max is None:
          self.current_fitter.reset_q_range()
        else:
          self.current_fitter.set_q_range(qmin=q_min, qmax=q_max)
    self.unfitted_changes.append(f"Q range: q_min={q_min}, q_max={q_max}")
    self.history.append({"step": "set_q_range", "q_min": q_min, "q_max": q_max})
    return {
      "data": self.data_summary(),
      "features": self.features,
      "unfitted_changes": list(self.unfitted_changes),
    }

  def run_fit(self, *, method: str = "lm") -> dict[str, Any]:
    """Fit the active model and return statistics and diagnostics."""
    fitter = self._require_fitter()
    varying = [name for name, row in parameter_table(fitter).items() if row["vary"]]
    if not varying and not fitter.get_varying_pd_params():
      raise AssessmentError(
        "No parameter is set to vary. Set vary=true on at least one parameter first."
      )
    chosen = method.strip().lower() or "lm"
    if chosen not in VALID_FIT_METHODS:
      raise AssessmentError(
        f"Unknown fit method '{method}'. Choose one of: {', '.join(sorted(VALID_FIT_METHODS))}."
      )
    notes: list[str] = []
    try:
      with quiet_science(notes):
        budget_opts, _, _ = _fit_budget(fitter, budget_seconds=FIT_SECONDS * 0.7)
        fit_kwargs = budget_opts if budget_opts["steps"] < DEFAULT_FIT_STEPS else {}
        with time_limit(FIT_SECONDS):
          fit_result = fitter.fit(engine="bumps", method=chosen, **fit_kwargs)
    except FitTimeout as exc:
      raise AssessmentError(
        f"The fit {exc} and was stopped. Try method='amoeba' or tighter bounds."
      ) from exc
    except Exception as exc:
      raise AssessmentError(f"Fit failed ({chosen}): {exc}") from exc

    with quiet_science():
      summary = summarize_fit(
        fitter,
        fit_result,
        conditional_on=self.conditional_on,
        expression=self.current_expression,
      )
      analysis_json = _dump_fitter_json(fitter)
      theory = np.asarray(fitter.calculate(), dtype=float)
    self.last_fit = summary
    self.unfitted_changes = []
    if self.current_expression:
      prev = self.candidate_summaries.get(self.current_expression)
      prev_rchi2 = ((prev or {}).get("statistics") or {}).get("reduced_chisq")
      new_rchi2 = (summary.get("statistics") or {}).get("reduced_chisq")
      new_verdict = (summary.get("diagnostics") or {}).get("verdict")
      # Preserve a substantially better existing fit for this same model expression
      # so select_candidate() and the regression guard can still recover it.
      regressed_same_model = (
        prev is not None
        and new_verdict == "poor"
        and isinstance(prev_rchi2, (int, float))
        and isinstance(new_rchi2, (int, float))
        and math.isfinite(prev_rchi2)
        and math.isfinite(new_rchi2)
        and new_rchi2 > max(prev_rchi2 * 1.5, prev_rchi2 + 2.0)
      )
      if not regressed_same_model:
        self.candidate_analyses[self.current_expression] = analysis_json
        self.candidate_summaries[self.current_expression] = copy.deepcopy(summary)
        self.candidate_curves[self.current_expression] = theory
        self._upsert_candidate_row(self.current_expression, summary)
    self.history.append(
      {
        "step": "run_fit",
        "model": self.current_expression,
        "method": chosen,
        "reduced_chisq": summary["statistics"].get("reduced_chisq"),
      }
    )
    out: dict[str, Any] = {"model": self.current_expression, **summary}
    clean = filter_warnings(notes)
    if clean:
      out["warnings"] = clean
    return out

  def restore_best_if_regressed(self) -> dict[str, Any] | None:
    """Revert the active model if an exploratory fit ended dramatically worse.

    Never overrides a ``good`` or ``acceptable`` active fit (so physically
    motivated model choices are preserved). Only triggers when the active fit
    is ``poor`` (or missing) and a fitted candidate (or the guided winner) has
    much lower reduced chi-squared.
    """
    active_expr = self.current_expression
    active_stats = (self.last_fit or {}).get("statistics") or {}
    active_rchi2 = active_stats.get("reduced_chisq")
    active_verdict = ((self.last_fit or {}).get("diagnostics") or {}).get("verdict")
    active_ok = isinstance(active_rchi2, (int, float)) and math.isfinite(active_rchi2)
    if active_ok and active_verdict in ("good", "acceptable"):
      # If the LLM made parameter/PD tweaks without calling run_fit, restore the
      # clean fitted state so analysis.json, plot, and reported numbers stay in sync.
      if self.unfitted_changes and active_expr in self.candidate_analyses:
        self.select_candidate(active_expr)
      return None

    best_expr: str | None = None
    best_rchi2: float = math.inf
    best_source: str | None = None

    top_cand = next(
      (
        c
        for c in self.candidates
        if "error" not in c
        and c.get("model") in self.candidate_analyses
        and isinstance(c.get("reduced_chisq"), (int, float))
        and math.isfinite(float(c["reduced_chisq"]))
      ),
      None,
    )
    if top_cand is not None:
      best_expr = str(top_cand["model"])
      best_rchi2 = float(top_cand["reduced_chisq"])
      best_source = "candidate"

    guided_rchi2 = ((self.guided_summary or {}).get("statistics") or {}).get(
      "reduced_chisq"
    )
    if (
      self.guided_best_model
      and self.guided_analysis_json
      and self.guided_summary is not None
      and isinstance(guided_rchi2, (int, float))
      and math.isfinite(guided_rchi2)
      and float(guided_rchi2) < best_rchi2
    ):
      best_expr = self.guided_best_model
      best_rchi2 = float(guided_rchi2)
      best_source = "guided"

    if best_expr is None or not math.isfinite(best_rchi2):
      return None

    threshold = (
      best_rchi2 * 2.0
      if active_verdict == "uncalibrated"
      else max(best_rchi2 * 2.0, best_rchi2 + 5.0)
    )
    if (
      active_rchi2 is not None
      and math.isfinite(active_rchi2)
      and active_rchi2 <= threshold
    ):
      if self.unfitted_changes and active_expr in self.candidate_analyses:
        self.select_candidate(active_expr)
      return None

    if best_source == "guided" and self.guided_analysis_json is not None:
      with quiet_science():
        self.current_fitter = _load_fitter_json(self.guided_analysis_json)
      self.current_expression = best_expr
      self.last_fit = copy.deepcopy(self.guided_summary)
      self.conditional_on = []
      self.fixed_after_fit = {}
      self.unfitted_changes = []
      self.candidate_analyses[best_expr] = self.guided_analysis_json
      if self.guided_summary is not None:
        self.candidate_summaries[best_expr] = copy.deepcopy(self.guided_summary)
        self._upsert_candidate_row(best_expr, self.guided_summary)
      if self.guided_curve is not None:
        self.candidate_curves[best_expr] = np.asarray(self.guided_curve, dtype=float)
    else:
      self.select_candidate(best_expr)

    self.history.append(
      {
        "step": "restore_best_candidate",
        "reverted_from": active_expr,
        "reverted_from_chisq": active_rchi2,
        "restored_model": best_expr,
        "restored_chisq": best_rchi2,
      }
    )
    return {
      "reverted_from": active_expr,
      "reverted_from_chisq": active_rchi2,
      "restored_model": best_expr,
      "restored_chisq": best_rchi2,
    }

  def _upsert_candidate_row(self, expression: str, summary: dict[str, Any]) -> None:
    stats = summary["statistics"]
    existing = next((c for c in self.candidates if c.get("model") == expression), None)
    patch = {
      "reduced_chisq": stats.get("reduced_chisq"),
      "chisq": stats.get("chisq"),
      "n_points": stats.get("n_points"),
      "bic": stats.get("bic"),
      "n_free": stats.get("n_free"),
      "verdict": summary["diagnostics"]["verdict"],
      "fitted": {k: v["value"] for k, v in summary["fitted"].items()},
      "issues": summary["diagnostics"]["issues"][:3],
    }
    if existing is not None:
      existing.pop("error", None)
      existing.update(patch)
    else:
      self.candidates.append({"model": expression, "origin": "refined", **patch})
    calibrated = bool(self.data_info.get("has_intensity_errors"))
    self.rescaled_bic = rank_candidates(self.candidates, calibrated=calibrated)

  def status(self) -> dict[str, Any]:
    out: dict[str, Any] = {
      "source": self.source.get("file_name") or self.source.get("name"),
      "data": self.data_summary(),
      "model": self.current_expression,
      "candidates": [
        {
          "rank": c.get("rank"),
          "model": c.get("model"),
          "reduced_chisq": c.get("reduced_chisq"),
          "bic": c.get("bic"),
          "verdict": c.get("verdict"),
        }
        for c in self.candidates
      ],
      "fit": self.last_fit,
      "unfitted_changes": list(self.unfitted_changes),
    }
    if self.current_fitter is not None:
      out["parameters"] = parameter_table(self.current_fitter)
      out["polydispersity"] = polydispersity_table(self.current_fitter)
    return out

  def active_analysis_json(self) -> str | None:
    if self.current_fitter is None:
      return None
    with quiet_science():
      return _dump_fitter_json(self.current_fitter)

  def active_curve(self) -> np.ndarray | None:
    if self.current_fitter is None:
      return None
    with quiet_science():
      return np.asarray(self.current_fitter.calculate(), dtype=float)

  def active_data(self) -> Any:
    if self.current_fitter is not None:
      return self.current_fitter.data
    return self._probe_data()

  def was_refined(self) -> bool:
    """Return True if LLM refinement changed the model or fitted result."""
    if self.guided_best_model is None:
      return False
    if self.current_expression != self.guided_best_model:
      return True
    guided_stats = (self.guided_summary or {}).get("statistics") or {}
    current_stats = (self.last_fit or {}).get("statistics") or {}
    return guided_stats != current_stats


def model_info(model: str, structure_factor: str | None = None) -> dict[str, Any]:
  """Return parameter names, defaults, units, and descriptions for a sasmodels model."""
  validate_model_names(model, structure_factor)
  expr = expression_of(model, structure_factor)
  from sasmodels.core import load_model_info

  info = load_model_info(expr)
  return {
    "model": expr,
    "title": getattr(info, "title", expr),
    "description": str(getattr(info, "description", ""))[:500],
    "parameters": [
      {
        "name": p.name,
        "default": round_sig(p.default),
        "units": p.units,
        "limits": [round_sig(p.limits[0]), round_sig(p.limits[1])],
        "polydisperse": bool(p.polydisperse),
        "description": p.description,
      }
      for p in info.parameters.kernel_parameters
    ],
  }
