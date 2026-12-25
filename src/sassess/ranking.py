"""Shared model ranking, scale limits, SLD contrast, and multi-start helpers."""

from __future__ import annotations

import functools
import hashlib
import math
import os
from typing import Any

import numpy as np
from iquana import IQuana

from sassess.data import AssessmentError, active_arrays

DEFAULT_SCALE_MAX = 1.0
NON_STRUCTURAL_PARAMETERS = frozenset(
  {
    "theta",
    "phi",
    "psi",
    "up_frac_i",
    "up_frac_f",
    "up_angle",
    "up_phi",
    "structure_factor_mode",
    "radius_effective_mode",
  }
)

RANKING_NOTE = (
  "Ranked by BIC = chi-squared + n_free * ln(n_points), which penalises extra "
  "free parameters; lower is better. Candidates within 2 of the best BIC are "
  "marked close: this data does not separate them."
)
RANKING_NOTE_RESCALED = (
  "Ranked by variance-rescaled BIC = chi-squared / best_reduced_chisq + "
  "n_free * ln(n_points) because the best reduced chi-squared exceeds 2 "
  "(uncertainties may be underestimated or residuals systematic); lower is "
  "better. Candidates within 2 of the best score are marked close."
)
RANKING_NOTE_NO_ERRORS = (
  "The data has no intensity uncertainties, so candidates are ranked by "
  "reduced chi-squared and the values are only comparable with each other."
)
CONTRAST_NOTE = (
  "No particle SLDs were supplied, and the curve library's placeholder SLDs "
  "could not reach the measured intensity within scale <= {cap:g}. Scale was "
  "held at {cap:g} and {names} fitted instead; supply known SLDs with "
  "--sld/--sld-solvent for a physical scale."
)


def scale_max() -> float:
  """Upper limit for ``scale`` where it represents a volume fraction."""
  raw = os.environ.get("SASSESS_SCALE_MAX")
  if raw is None:
    return DEFAULT_SCALE_MAX
  try:
    value = float(raw)
  except ValueError:
    return DEFAULT_SCALE_MAX
  return value if math.isfinite(value) and value > 0 else DEFAULT_SCALE_MAX


@functools.lru_cache(maxsize=256)
def scale_is_volume_fraction(expression: str) -> bool:
  """Return whether ``scale`` is a volume fraction for this model."""
  form_factor = expression.partition("@")[0].strip()
  try:
    from sasmodels.core import load_model_info

    parameters = load_model_info(form_factor).parameters.kernel_parameters
  except Exception:
    return False
  kinds = {parameter.type for parameter in parameters}
  return "volume" in kinds and "sld" in kinds


def scale_limit(expression: str | None) -> float | None:
  """The upper limit for ``scale`` in this model, or None when unlimited."""
  if not expression or not scale_is_volume_fraction(expression):
    return None
  return scale_max()


def apply_scale_cap(fitter: IQuana, expression: str | None) -> None:
  """Cap ``scale`` at the volume-fraction limit when applicable."""
  cap = scale_limit(expression)
  if cap is None or "scale" not in fitter.params:
    return
  row = fitter.params["scale"]
  value = float(row.get("value") or 0.0)
  high = row.get("max")
  new_high = min(float(high), cap) if high is not None else cap
  new_value = min(value, new_high)
  low = row.get("min")
  new_low = min(float(low), new_value) if low is not None else None
  fitter.set_param("scale", value=new_value, min=new_low, max=new_high)


@functools.lru_cache(maxsize=256)
def particle_slds(expression: str) -> tuple[str, ...]:
  """SLD parameters of the particle (not the solvent) in a model."""
  try:
    from sasmodels.core import load_model_info

    parameters = load_model_info(
      expression.partition("@")[0]
    ).parameters.kernel_parameters
  except Exception:
    return ()
  return tuple(
    parameter.name
    for parameter in parameters
    if parameter.type == "sld" and "solvent" not in parameter.name
  )


@functools.lru_cache(maxsize=256)
def hard_limits(expression: str) -> dict[str, tuple[float, float]]:
  """Return sasmodels' physical parameter limits for a model expression."""
  try:
    from sasmodels.core import load_model_info

    parameters = load_model_info(expression).parameters.kernel_parameters
    return {p.name: (float(p.limits[0]), float(p.limits[1])) for p in parameters}
  except Exception:
    return {}


def default_free_parameters(fitter: IQuana, expression: str | None = None) -> list[str]:
  """Return parameters varied in an automatic fit (structural + scale + background)."""
  sld_names: set[str] = set()
  if expression:
    try:
      from sasmodels.core import load_model_info

      info = load_model_info(expression)
      sld_names = {p.name for p in info.parameters.kernel_parameters if p.type == "sld"}
    except Exception:
      pass
  free: list[str] = []
  for name in fitter.params:
    key = str(name)
    if key in NON_STRUCTURAL_PARAMETERS or key in sld_names:
      continue
    if key.startswith("sld") or key.endswith("_sld"):
      continue
    if key in ("temperature", "dielectconst", "saltconc"):
      continue
    free.append(key)
  return free


def _parse_number_pairs(
  text: str | None, *, flag_name: str, example: str
) -> dict[str, float]:
  result: dict[str, float] = {}
  for item in (text or "").replace(";", ",").split(","):
    if not item.strip():
      continue
    name, separator, value = item.partition("=")
    try:
      if not separator or not name.strip():
        raise ValueError
      parsed = float(value)
      if not math.isfinite(parsed):
        raise ValueError
      result[name.strip()] = parsed
    except ValueError:
      raise AssessmentError(
        f"{flag_name} entry '{item.strip()}' must look like name=number, "
        f"for example '{example}'."
      ) from None
  return result


def parse_fixed_parameters(text: str | None) -> dict[str, float]:
  """Parse 'sld=0.4, sld_solvent=6.36' into independently known values."""
  return _parse_number_pairs(
    text, flag_name="fixed_parameters", example="sld=0.4,sld_solvent=6.36"
  )


def parse_init_parameters(text: str | None) -> dict[str, float]:
  """Parse 'radius=50, length=500' into starting values for free parameters."""
  return _parse_number_pairs(
    text, flag_name="init_parameters", example="radius=50,length=500"
  )


def parse_parameter_bounds(text: str | None) -> dict[str, tuple[float, float]]:
  """Parse 'radius=20:100, length=100:2000' into (min, max) bounds for free parameters."""
  bounds: dict[str, tuple[float, float]] = {}
  for item in (text or "").replace(";", ",").split(","):
    if not item.strip():
      continue
    name, separator, span = item.partition("=")
    low_str, colon, high_str = span.partition(":")
    try:
      if not separator or not colon or not name.strip():
        raise ValueError
      low, high = float(low_str), float(high_str)
      if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError
    except ValueError:
      raise AssessmentError(
        f"parameter_bounds entry '{item.strip()}' must look like name=min:max "
        "with min < max, for example 'radius=20:100,length=100:2000'."
      ) from None
    bounds[name.strip()] = (low, high)
  return bounds


def merge_fixed_parameters(
  fixed_parameters: str | None,
  *,
  sld: float | None = None,
  sld_solvent: float | None = None,
) -> dict[str, float]:
  """Combine --sld / --sld-solvent shortcuts with --fixed (explicit --fixed wins)."""
  merged: dict[str, float] = {}
  if sld is not None:
    if not math.isfinite(sld):
      raise AssessmentError("--sld must be a finite number.")
    merged["sld"] = float(sld)
  if sld_solvent is not None:
    if not math.isfinite(sld_solvent):
      raise AssessmentError("--sld-solvent must be a finite number.")
    merged["sld_solvent"] = float(sld_solvent)
  merged.update(parse_fixed_parameters(fixed_parameters))
  return merged


def validate_parameter_constraints(
  fixed: dict[str, float],
  init: dict[str, float],
  bounds: dict[str, tuple[float, float]],
) -> None:
  """Fail early on conflicting --fixed / --init / --bounds specifications."""
  for name in init:
    if name in fixed:
      raise AssessmentError(
        f"Parameter '{name}' cannot be both fixed (--fixed/--sld) and initialized (--init)."
      )
  for name, (low, high) in bounds.items():
    if name in fixed:
      raise AssessmentError(
        f"Parameter '{name}' cannot be both fixed (--fixed/--sld) and bounded (--bounds)."
      )
    if name in init and not (low <= init[name] <= high):
      raise AssessmentError(
        f"Initial value for '{name}' ({init[name]:g}) lies outside --bounds ({low:g}:{high:g})."
      )


def validate_model_names(model: str, structure_factor: str | None = None) -> None:
  """Validate sasmodels model and optional structure-factor names."""
  from sasmodels.core import load_model_info

  try:
    load_model_info(model)
  except Exception as exc:
    raise AssessmentError(f"Unknown sasmodels model '{model}': {exc}") from None
  if structure_factor:
    try:
      load_model_info(f"{model}@{structure_factor}")
    except Exception as exc:
      raise AssessmentError(
        f"Invalid model/structure factor '{model}@{structure_factor}': {exc}"
      ) from None


def split_models(text: str | None) -> list[tuple[str, str | None]]:
  """Parse 'sphere, cylinder@hardsphere' into (model, structure_factor) pairs."""
  result: list[tuple[str, str | None]] = []
  for item in (text or "").replace(";", ",").split(","):
    name = item.strip()
    if not name:
      continue
    model, _, structure_factor = name.partition("@")
    pair = (model.strip(), structure_factor.strip() or None)
    validate_model_names(*pair)
    if pair not in result:
      result.append(pair)
  return result


def expression_of(model: str, structure_factor: str | None) -> str:
  return f"{model}@{structure_factor}" if structure_factor else model


def bic(fit_result: dict[str, Any]) -> float:
  """Compute BIC = chi^2 + k * ln(N)."""
  chisq = fit_result.get("chisq")
  free = fit_result.get("n_free")
  points = fit_result.get("n_points")
  if (
    not isinstance(chisq, (int, float))
    or not isinstance(free, (int, float))
    or not isinstance(points, (int, float))
  ):
    return math.inf
  return float(chisq) + float(free) * math.log(max(float(points), 1.0))


def rank_candidates(candidates: list[dict[str, Any]], *, calibrated: bool) -> bool:
  """Order candidates in place (best first) and mark statistical ties.

  When ``calibrated`` is True and the best fit still has reduced chi-squared > 2,
  rescales chi-squared by min(reduced_chisq) so BIC's complexity penalty stays
  meaningful. Returns whether variance rescaling was applied.
  """
  dispersion = 1.0
  rescaled = False
  if calibrated:
    reduced_values = [
      float(item["reduced_chisq"])
      for item in candidates
      if "error" not in item
      and isinstance(item.get("reduced_chisq"), (int, float))
      and math.isfinite(float(item["reduced_chisq"]))
      and float(item["reduced_chisq"]) > 0
    ]
    if reduced_values and min(reduced_values) > 2.0:
      dispersion = min(reduced_values)
      rescaled = True
      for item in candidates:
        chisq = item.get("chisq")
        free = item.get("n_free")
        points = item.get("n_points")
        if (
          "error" not in item
          and isinstance(chisq, (int, float))
          and isinstance(free, (int, float))
          and isinstance(points, (int, float))
          and math.isfinite(float(chisq))
        ):
          item["rescaled_bic"] = float(
            f"{float(chisq) / dispersion + float(free) * math.log(max(float(points), 1.0)):.6g}"
          )
        else:
          item.pop("rescaled_bic", None)
    else:
      for item in candidates:
        item.pop("rescaled_bic", None)

  key = (
    "rescaled_bic"
    if (calibrated and rescaled)
    else ("bic" if calibrated else "reduced_chisq")
  )

  def score(candidate: dict[str, Any]) -> float:
    value = candidate.get(key)
    if value is None and key == "rescaled_bic":
      value = candidate.get("bic")
    if "error" in candidate or not isinstance(value, (int, float)):
      return math.inf
    return float(value) if math.isfinite(value) else math.inf

  candidates.sort(key=score)
  best = score(candidates[0]) if candidates else math.inf
  for rank, candidate in enumerate(candidates, start=1):
    candidate["rank"] = rank
    if calibrated and rank > 1 and math.isfinite(score(candidate)):
      candidate["close_to_best"] = bool(score(candidate) - best < 2.0)
    else:
      candidate.pop("close_to_best", None)
  return rescaled


def ranking_note(*, calibrated: bool, rescaled: bool) -> str:
  if not calibrated:
    return RANKING_NOTE_NO_ERRORS
  return RANKING_NOTE_RESCALED if rescaled else RANKING_NOTE


def alternative_starts(
  parameters: dict[str, Any], expression: str, count: int
) -> list[dict[str, float]]:
  """Propose alternative starting points for free structural parameters."""
  if count <= 0:
    return []
  free = {
    name: row
    for name, row in parameters.items()
    if row.get("vary") and name not in ("scale", "background")
  }
  usable: dict[str, tuple[float, float, float]] = {}
  for name, row in free.items():
    if row.get("min") is None or row.get("max") is None:
      continue
    value, low, high = float(row["value"]), float(row["min"]), float(row["max"])
    if not (math.isfinite(high) and high > 0 and value > 0 and low >= 0):
      continue
    effective_low = low if low > 0 else min(value * 0.05, high * 0.05)
    if effective_low <= 0 or effective_low >= high:
      continue
    usable[name] = (value, effective_low, high)
  if not usable:
    return []
  starts: list[dict[str, float]] = []
  if len(usable) >= 2:
    centre = math.exp(
      sum(math.log(value) for value, _, _ in usable.values()) / len(usable)
    )
    mirrored = {
      name: min(max(centre * centre / value, low * 1.01), high * 0.99)
      for name, (value, low, high) in usable.items()
    }
    if any(
      abs(mirrored[name] - usable[name][0]) > 0.1 * usable[name][0] for name in usable
    ):
      starts.append(mirrored)
  seed = int.from_bytes(hashlib.blake2b(expression.encode(), digest_size=8).digest())
  rng = np.random.default_rng(seed)
  while len(starts) < count:
    starts.append(
      {
        name: float(math.exp(rng.uniform(math.log(low), math.log(high))))
        for name, (_, low, high) in usable.items()
      }
    )
  return starts


def _clamp_to_bounds(value: float, low: Any, high: Any) -> float:
  """Clamp ``value`` inside finite parameter bounds without generating NaN on inf bounds."""
  low_f = float(low) if low is not None else -math.inf
  high_f = float(high) if high is not None else math.inf
  if math.isfinite(low_f) and math.isfinite(high_f) and high_f > low_f:
    margin = 1e-6 * (high_f - low_f)
    return min(max(value, low_f + margin), high_f - margin)
  if math.isfinite(low_f):
    eps = max(1e-6 * abs(low_f), 1e-12)
    value = max(value, low_f + eps)
  if math.isfinite(high_f):
    eps = max(1e-6 * abs(high_f), 1e-12)
    value = min(value, high_f - eps)
  return value


def _linear_scale_background(
  fitter: IQuana, *, fix_scale: bool = False, fix_background: bool = False
) -> tuple[float, float] | None:
  """Weighted least-squares solve for (scale, background) at current structural params."""
  if "scale" not in fitter.params or "background" not in fitter.params:
    return None
  if fix_scale and fix_background:
    return None
  current = float(fitter.params["scale"]["value"] or 0.0)
  current_bg = float(fitter.params["background"]["value"] or 0.0)
  if current <= 0:
    return None
  arrays = active_arrays(fitter.data)
  theory = np.asarray(fitter.calculate(), dtype=float)
  if theory.shape == arrays["index"].shape:
    theory = theory[arrays["index"]]
  if theory.shape != arrays["q"].shape:
    return None
  unit = (theory - current_bg) / current
  weight = (
    1.0 / arrays["di"]
    if "di" in arrays
    else 1.0 / np.maximum(np.abs(arrays["i"]), 1e-30)
  )
  finite = np.isfinite(unit) & np.isfinite(weight) & (weight > 0)
  if int(np.sum(finite)) < 3 or not np.any(unit[finite] != 0):
    return None
  if fix_background:
    u = unit[finite] * weight[finite]
    y = (arrays["i"][finite] - current_bg) * weight[finite]
    denom = float(np.dot(u, u))
    if denom <= 0:
      return None
    scale = float(np.dot(u, y) / denom)
    return (scale, current_bg) if math.isfinite(scale) else None
  if fix_scale:
    w2 = weight[finite] ** 2
    background = float(
      np.sum(w2 * (arrays["i"][finite] - current * unit[finite])) / np.sum(w2)
    )
    return (current, background) if math.isfinite(background) else None
  design = np.c_[unit[finite], np.ones(int(np.sum(finite)))] * weight[finite, None]
  (scale, background), *_ = np.linalg.lstsq(
    design, arrays["i"][finite] * weight[finite], rcond=None
  )
  if not (math.isfinite(scale) and math.isfinite(background)):
    return None
  return float(scale), float(background)


def needed_scale(fitter: IQuana) -> float | None:
  """Return the weighted least-squares scale ignoring bounds."""
  solved = _linear_scale_background(fitter)
  return None if solved is None else solved[0]


def solve_scale_background(
  fitter: IQuana,
  *,
  keep_bounds: bool = False,
  fix_scale: bool = False,
  fix_background: bool = False,
) -> None:
  """Solve linearly for free scale/background at the current structural parameters."""
  if keep_bounds:
    fix_scale = fix_scale or not bool(fitter.params.get("scale", {}).get("vary", True))
    fix_background = fix_background or not bool(
      fitter.params.get("background", {}).get("vary", True)
    )
  solved = _linear_scale_background(
    fitter, fix_scale=fix_scale, fix_background=fix_background
  )
  if solved is None:
    return
  scale, background = solved
  if not fix_scale and scale <= 0:
    return
  updates: list[tuple[str, float]] = []
  if not fix_scale:
    updates.append(("scale", scale))
  if not fix_background:
    updates.append(("background", background))
  if not keep_bounds:
    for name, value in updates:
      fitter.set_param(name, value=value)
    return
  for name, value in updates:
    row = fitter.params[name]
    clamped = _clamp_to_bounds(value, row.get("min"), row.get("max"))
    fitter.set_param(name, value=clamped)


def rescale_contrast(fitter: IQuana) -> None:
  """Adjust free particle SLDs so the initial intensity matches the data."""
  if (
    fitter.params.get("scale", {}).get("vary", True)
    or "sld_solvent" not in fitter.params
  ):
    return
  free_slds = [
    name
    for name, row in fitter.params.items()
    if row.get("vary") and name.startswith("sld") and "solvent" not in name
  ]
  if not free_slds:
    return
  needed = needed_scale(fitter)
  current = float(fitter.params["scale"]["value"] or 0.0)
  if needed is None or needed <= 0 or current <= 0:
    return
  factor = math.sqrt(needed / current)
  solvent = float(fitter.params["sld_solvent"]["value"])
  for name in free_slds:
    row = fitter.params[name]
    value = solvent + (float(row["value"]) - solvent) * factor
    clamped = _clamp_to_bounds(value, row.get("min"), row.get("max"))
    fitter.set_param(name, value=clamped)


def fit_contrast_instead_of_scale(
  fitter: IQuana, expression: str, known: dict[str, float]
) -> bool:
  """Hold scale at its cap and vary particle SLDs when placeholder SLDs fall short."""
  cap = scale_limit(expression)
  names = [name for name in particle_slds(expression) if name in fitter.params]
  if (
    cap is None
    or not names
    or "sld_solvent" not in fitter.params
    or any(name in known for name in names)
  ):
    return False
  needed = needed_scale(fitter)
  if needed is None or needed <= cap * 1.0001:
    return False
  factor = math.sqrt(needed / cap)
  solvent = float(fitter.params["sld_solvent"]["value"])
  for name in names:
    contrast = (float(fitter.params[name]["value"]) - solvent) * factor
    span = 4.0 * abs(contrast) + 1.0
    fitter.set_param(
      name,
      value=solvent + contrast,
      min=solvent - span,
      max=solvent + span,
      vary=True,
    )
  low = fitter.params["scale"].get("min")
  fitter.set_param(
    "scale",
    value=cap,
    min=min(float(low), cap) if low is not None else None,
    max=cap,
    vary=False,
  )
  return True
