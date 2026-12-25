"""Joint simultaneous fitting of a contrast, concentration, or multi-Q series.

Only invoked when the user explicitly passes ``--series``. Shares structural
parameters across datasets with IQuana's ``MultiFitter`` and runs candidate
models in parallel when ``workers > 1``.
"""

from __future__ import annotations

import concurrent.futures
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from iquana import IQuana, MultiFitter

from sassess.data import (
  AssessmentError,
  active_arrays,
  configure_fitter_data,
  deserialize_data,
  drop_points_without_uncertainty,
  dropped_points_note,
  inspect_data,
  invalid_points_note,
  load_file,
  quiet_science,
  resolution_type,
  round_sig,
  serialize_data,
  time_limit,
)
from sassess.diagnostics import (
  REDUCED_CHISQ_ACCEPTABLE,
  REDUCED_CHISQ_GOOD,
  baseline_models,
  describe_features,
)
from sassess.fitting import (
  CANDIDATE_METHOD_SECONDS,
  DEFAULT_FIT_STEPS,
  EXTRA_STARTS,
  MAX_BASELINES,
  MAX_CANDIDATES,
  configure_candidate,
  default_workers,
  filter_warnings,
  strong_correlations,
)
from sassess.guess import GuessUnavailable, suggest_models
from sassess.ranking import (
  alternative_starts,
  expression_of,
  merge_fixed_parameters,
  parse_init_parameters,
  parse_parameter_bounds,
  rank_candidates,
  ranking_note,
  scale_limit,
  solve_scale_background,
  split_models,
  validate_parameter_constraints,
)

MAX_SERIES_FILES = 12
SERIES_FIT_SECONDS = 30.0
SERIES_RESTART_SECONDS = 60.0


def parse_per_file(text: str | None, count: int) -> dict[str, list[float]]:
  """Parse 'sld_solvent=-0.56/1.17/6.36' into one value per file, in file order."""
  result: dict[str, list[float]] = {}
  for item in (text or "").replace(";", ",").split(","):
    if not item.strip():
      continue
    name, separator, values = item.partition("=")
    try:
      if not separator or not name.strip():
        raise ValueError
      numbers = [float(v) for v in values.split("/")]
      if not all(math.isfinite(x) for x in numbers):
        raise ValueError
    except ValueError:
      raise AssessmentError(
        f"per_file_parameters entry '{item.strip()}' must look like "
        "name=v1/v2/..., one value per file (e.g. 'sld_solvent=-0.56/2.9/6.36')."
      ) from None
    if len(numbers) != count:
      raise AssessmentError(
        f"per_file_parameters gives {len(numbers)} values for {name.strip()} "
        f"but there are {count} files."
      )
    result[name.strip()] = numbers
  return result


def _signal_to_noise(data: Any) -> float:
  arrays = active_arrays(data)
  if "di" not in arrays:
    return 0.0
  excess = arrays["i"] - float(np.median(arrays["i"][np.argsort(arrays["q"])][-5:]))
  good = arrays["di"] > 0
  return (
    float(np.median(np.abs(excess[good]) / arrays["di"][good])) if good.any() else 0.0
  )


def _match_point(per_file: dict[str, list[float]], datasets: list[Any]) -> float | None:
  solvent = next(
    (
      values for name, values in per_file.items() if "solvent" in name and "sld" in name
    ),
    None,
  )
  if solvent is None:
    return None
  signal = [_signal_to_noise(data) for data in datasets]
  return float(solvent[int(np.argmin(signal))])


def _resolve_background(fitter: IQuana) -> None:
  arrays = active_arrays(fitter.data)
  current = float(fitter.params["background"]["value"])
  theory = np.asarray(fitter.calculate(), dtype=float)
  if theory.shape == arrays["index"].shape:
    theory = theory[arrays["index"]]
  if theory.shape != arrays["q"].shape or "di" not in arrays:
    return
  weight = 1.0 / arrays["di"] ** 2
  finite = np.isfinite(theory) & np.isfinite(weight)
  if not finite.any():
    return
  shift = float(
    np.sum(weight[finite] * (arrays["i"][finite] - theory[finite]))
    / np.sum(weight[finite])
  )
  if math.isfinite(shift):
    row = fitter.params["background"]
    value = current + shift
    low, high = row.get("min"), row.get("max")
    fitter.set_param(
      "background",
      value=value,
      min=min(float(low), value) if low is not None else None,
      max=max(float(high), value) if high is not None else None,
    )


def _build_joint(
  datasets: list[Any],
  expression: str,
  start: dict[str, Any] | None,
  fixed: dict[str, float],
  per_file: dict[str, list[float]],
  trial: dict[str, float],
  particle_sld: float | None,
  init: dict[str, float] | None = None,
  bounds: dict[str, tuple[float, float]] | None = None,
  q_min: float | None = None,
  q_max: float | None = None,
) -> tuple[MultiFitter, list[str], list[str]]:
  model, _, structure_factor = expression.partition("@")
  plain = {**start, "polydispersity": {}} if start is not None else None
  init_map = init or {}
  bounds_map = bounds or {}
  fitters: list[IQuana] = []
  free_slds: list[str] = []
  for index, data in enumerate(datasets):
    fitter = IQuana()
    configure_fitter_data(fitter, data, q_min=q_min, q_max=q_max)
    fitter.set_model(model)
    if structure_factor:
      fitter.set_structure_factor(structure_factor)
    if resolution_type(fitter.data) == "none":
      fitter.set_resolution("none")
    known = {**fixed, **{name: values[index] for name, values in per_file.items()}}
    configure_candidate(
      fitter,
      expression,
      plain,
      known,
      init=init_map,
      bounds=bounds_map,
      fit_contrast=False,
    )
    for name, value in trial.items():
      if name in fitter.params and name not in known:
        val = float(value)
        if name in bounds_map:
          lo, hi = bounds_map[name]
          val = min(max(val, lo), hi)
        fitter.set_param(name, value=val)
    if particle_sld is not None:
      free_slds = [
        name
        for name in fitter.params
        if name.startswith("sld") and name not in known and "solvent" not in name
      ]
      sld_low = min(-6.0, particle_sld - 5.0)
      sld_high = max(16.0, particle_sld + 5.0)
      for name in free_slds:
        start_val = float(trial.get(name, init_map.get(name, particle_sld)))
        if name in bounds_map:
          lo, hi = bounds_map[name]
          start_val = min(max(start_val, lo), hi)
          fitter.set_param(name, value=start_val, min=lo, max=hi, vary=True)
        else:
          fitter.set_param(
            name,
            value=start_val,
            min=min(sld_low, start_val),
            max=max(sld_high, start_val),
            vary=True,
          )
    if "scale" not in known and "background" not in known:
      solve_scale_background(fitter, keep_bounds=False)
    elif "background" not in known:
      _resolve_background(fitter)
    fitters.append(fitter)

  scale_fixed = "scale" in fixed or "scale" in per_file
  bg_fixed = "background" in fixed or "background" in per_file
  cap = scale_limit(expression)
  ceiling = math.inf if cap is None else cap
  share_scale = bool(per_file) and not scale_fixed and "scale" in fitters[0].params
  if not scale_fixed and "scale" in fitters[0].params:
    if "scale" in bounds_map:
      lo, hi = bounds_map["scale"]
      for fitter in fitters:
        raw_scale = (
          init_map["scale"]
          if "scale" in init_map
          else float(fitter.params["scale"]["value"])
        )
        val = min(max(raw_scale, lo), hi)
        fitter.set_param("scale", value=val, min=lo, max=hi, vary=True)
        if share_scale and not bg_fixed:
          _resolve_background(fitter)
    elif share_scale:
      scales = [float(f.params["scale"]["value"]) for f in fitters]
      scale = (
        min(init_map["scale"], ceiling)
        if "scale" in init_map
        else min(
          float(np.median([v for v in scales if v > 0] or [1.0])),
          ceiling,
        )
      )
      for fitter in fitters:
        fitter.set_param(
          "scale",
          value=scale,
          min=scale / 100.0,
          max=min(scale * 100.0, ceiling),
          vary=True,
        )
        if not bg_fixed:
          _resolve_background(fitter)
    else:
      for fitter in fitters:
        value = (
          float(init_map["scale"])
          if "scale" in init_map
          else float(fitter.params["scale"]["value"])
        )
        if value > 0:
          value = min(value, ceiling)
          fitter.set_param(
            "scale",
            value=value,
            min=value / 100.0,
            max=min(value * 100.0, ceiling),
            vary=True,
          )
  if not bg_fixed and "background" in fitters[0].params:
    for fitter in fitters:
      value = (
        float(init_map["background"])
        if "background" in init_map
        else float(fitter.params["background"]["value"])
      )
      if "background" in bounds_map:
        lo, hi = bounds_map["background"]
        fitter.set_param(
          "background", value=min(max(value, lo), hi), min=lo, max=hi, vary=True
        )
      else:
        arrays = active_arrays(fitter.data)
        span = max(abs(value), float(np.median(np.abs(arrays["i"]))) * 1e-2, 1e-6)
        fitter.set_param(
          "background",
          value=value,
          min=value - 5 * span,
          max=value + 5 * span,
          vary=True,
        )

  joint = MultiFitter()
  for index, fitter in enumerate(fitters):
    joint.add_fitter(f"d{index + 1}", fitter)
  shared = [
    name
    for name, row in fitters[0].params.items()
    if row.get("vary") and name != "background" and (name != "scale" or share_scale)
  ]
  if shared:
    joint.share(*shared)
  return joint, shared, free_slds


def _joint_budget(
  joint: MultiFitter, n_datasets: int, n_shared: int
) -> tuple[dict[str, Any], float]:
  joint.calculate()
  t0 = time.perf_counter()
  joint.calculate()
  per_eval = max(time.perf_counter() - t0, 1e-4)
  free = n_shared + n_datasets
  steps = int(SERIES_FIT_SECONDS / (per_eval * (free + 2)))
  return {"steps": max(5, min(steps, DEFAULT_FIT_STEPS))}, per_eval


def _per_dataset_summary(
  joint: MultiFitter,
  names: list[str],
  per_file: dict[str, list[float]],
  shared: list[str],
) -> list[dict[str, Any]]:
  rows: list[dict[str, Any]] = []
  n_datasets = max(len(names), 1)
  n_shared = len(shared)
  calculated = joint.calculate()
  for index, label in enumerate(names):
    key = f"d{index + 1}"
    fitter = joint[key]
    arrays = active_arrays(fitter.data)
    theory = np.asarray(calculated[key], dtype=float)
    if theory.shape == arrays["index"].shape:
      theory = theory[arrays["index"]]
    di = arrays.get("di")
    n_pts = int(arrays["q"].size)
    local_free = sum(
      1
      for pname, prow in fitter.params.items()
      if prow.get("vary") and pname not in shared
    )
    eff_dof = max(n_pts - local_free - n_shared / n_datasets, 1.0)
    if di is not None:
      good = np.isfinite(theory) & np.isfinite(di) & (di > 0)
      chisq = (
        float(np.sum(((arrays["i"][good] - theory[good]) / di[good]) ** 2))
        if good.any()
        else math.inf
      )
      red = chisq / eff_dof
    else:
      chisq, red = math.nan, math.nan
    rows.append(
      {
        "label": label,
        "key": key,
        "points": n_pts,
        "reduced_chisq": round_sig(red) if math.isfinite(red) else None,
        "background": round_sig(fitter.params["background"]["value"]),
        "scale": round_sig(fitter.params["scale"]["value"]),
        "fixed": {k: v[index] for k, v in per_file.items()},
      }
    )
  return rows


def _fit_series_worker(payload: dict[str, Any]) -> dict[str, Any]:
  datasets = [deserialize_data(d) for d in payload["datasets"]]
  labels = list(payload["labels"])
  expression = str(payload["expression"])
  start = payload.get("start")
  origin = str(payload["origin"])
  fixed = payload.get("fixed") or {}
  init = payload.get("init") or {}
  bounds = payload.get("bounds") or {}
  per_file = payload.get("per_file") or {}
  particle_sld = payload.get("particle_sld")
  q_min = payload.get("q_min")
  q_max = payload.get("q_max")

  candidate: dict[str, Any] = {"model": expression, "origin": origin}
  warnings_out: list[str] = []
  t0 = time.perf_counter()

  try:
    with quiet_science(warnings_out):
      joint, shared, free_slds = _build_joint(
        datasets,
        expression,
        start,
        fixed,
        per_file,
        {},
        particle_sld,
        init=init,
        bounds=bounds,
        q_min=q_min,
        q_max=q_max,
      )
      options, per_eval = _joint_budget(joint, len(datasets), len(shared))
      with time_limit(CANDIDATE_METHOD_SECONDS * 2):
        best_res: dict[str, Any] = joint.fit(method="lm", **options).to_dict()
      best_joint = joint
      best_chisq = float(best_res.get("chisq", math.inf))
      first_fitter = joint["d1"]
      trials = alternative_starts(first_fitter.params, expression, EXTRA_STARTS)
      deadline = time.perf_counter() + SERIES_RESTART_SECONDS
      starts_tried = 1
      if per_eval <= 0.5:
        for trial in trials:
          if time.perf_counter() > deadline:
            break
          starts_tried += 1
          try:
            other, _, _ = _build_joint(
              datasets,
              expression,
              start,
              fixed,
              per_file,
              trial,
              particle_sld,
              init=init,
              bounds=bounds,
              q_min=q_min,
              q_max=q_max,
            )
            with time_limit(CANDIDATE_METHOD_SECONDS * 2):
              res: dict[str, Any] = other.fit(method="lm", **options).to_dict()
            val = float(res.get("chisq", math.inf))
            if math.isfinite(val) and val < best_chisq - 1e-4 * max(
              abs(best_chisq), 1.0
            ):
              best_chisq, best_res, best_joint = val, res, other
          except Exception:
            continue

      chisq = float(best_res.get("chisq", math.inf))
      total_pts = sum(
        active_arrays(best_joint[f"d{i + 1}"].data)["q"].size
        for i in range(len(labels))
      )
      calibrated = all(
        "di" in active_arrays(best_joint[f"d{i + 1}"].data) for i in range(len(labels))
      )
      n_points = int(best_res.get("n_points") or total_pts)
      n_free = int(best_res.get("n_free") or 0)
      dof = max(n_points - n_free, 1)
      reduced = float(best_res.get("reduced_chisq") or (chisq / dof))
      score_bic = chisq + n_free * math.log(max(n_points, 1))
      if not math.isfinite(reduced):
        verdict = "unknown"
      elif not calibrated:
        verdict = "uncalibrated"
      elif reduced <= REDUCED_CHISQ_GOOD:
        verdict = "good"
      elif reduced <= REDUCED_CHISQ_ACCEPTABLE:
        verdict = "acceptable"
      else:
        verdict = "poor"

      raw_params = best_res.get("parameters") or {}
      shared_fitted: dict[str, Any] = {}
      f0 = best_joint["d1"]
      for pname in shared:
        entry = raw_params.get(f"d1.{pname}") or raw_params.get(pname)
        if isinstance(entry, dict):
          shared_fitted[pname] = {
            "value": round_sig(entry.get("value")),
            "stderr": round_sig(entry.get("stderr")),
          }
        elif pname in f0.params:
          shared_fitted[pname] = {
            "value": round_sig(f0.params[pname].get("value")),
            "stderr": None,
          }

      per_ds = _per_dataset_summary(best_joint, labels, per_file, shared)
      calculated = best_joint.calculate()
      curves = [
        np.asarray(calculated[f"d{i + 1}"], dtype=float).tolist()
        for i in range(len(labels))
      ]
      pairs = strong_correlations(best_res)
  except Exception as exc:
    candidate["error"] = f"joint fit failed: {str(exc)[:200]}"
    return {"candidate": candidate}

  candidate.update(
    {
      "reduced_chisq": round_sig(reduced),
      "chisq": round_sig(chisq),
      "n_points": n_points,
      "n_free": n_free,
      "dof": dof,
      "bic": round_sig(score_bic),
      "verdict": verdict,
      "shared": shared_fitted,
      "free_slds": free_slds,
      "datasets": per_ds,
      "strong_correlations": pairs,
      "starts_tried": starts_tried,
      "seconds": round(time.perf_counter() - t0, 1),
    }
  )
  return {
    "candidate": candidate,
    "curves": curves,
    "notes": filter_warnings(warnings_out),
  }


@dataclass
class SeriesAnalysis:
  """Result container for a joint simultaneous multi-curve fit."""

  files: list[str]
  labels: list[str]
  datasets: list[Any]
  reference_label: str
  fixed_parameters: dict[str, float]
  per_file_parameters: dict[str, list[float]]
  candidates: list[dict[str, Any]]
  best_model: str | None
  best_curves: list[np.ndarray]
  rescaled_bic: bool
  notes: list[str] = field(default_factory=list)
  q_range: dict[str, float | None] = field(
    default_factory=lambda: {"q_min": None, "q_max": None}
  )

  def to_dict(self) -> dict[str, Any]:
    calibrated = all(inspect_data(d).get("has_intensity_errors") for d in self.datasets)
    winner = next(
      (c for c in self.candidates if c.get("model") == self.best_model), None
    )
    return {
      "kind": "series",
      "files": self.files,
      "labels": self.labels,
      "reference": self.reference_label,
      "fixed_parameters": self.fixed_parameters,
      "per_file_parameters": self.per_file_parameters,
      "q_range": self.q_range,
      "ranking_note": ranking_note(calibrated=calibrated, rescaled=self.rescaled_bic),
      "best_model": self.best_model,
      "best_fit": winner,
      "candidates": self.candidates,
      "notes": self.notes,
    }


def run_series_analysis(
  files: Sequence[str | Path],
  *,
  models: str | None = None,
  fixed_parameters: str | None = None,
  sld: float | None = None,
  sld_solvent: float | None = None,
  init_parameters: str | None = None,
  parameter_bounds: str | None = None,
  per_file_parameters: str | None = None,
  extra_models: str | None = None,
  max_candidates: int = 4,
  q_min: float | None = None,
  q_max: float | None = None,
  workers: int | None = None,
  on_progress: Callable[[str], None] | None = None,
) -> SeriesAnalysis:
  """Load a series of curves and jointly fit candidate models across all of them."""
  if len(files) < 2:
    raise AssessmentError("Series analysis requires at least 2 files.")
  if len(files) > MAX_SERIES_FILES:
    raise AssessmentError(f"Series analysis supports at most {MAX_SERIES_FILES} files.")

  fixed = merge_fixed_parameters(fixed_parameters, sld=sld, sld_solvent=sld_solvent)
  init = parse_init_parameters(init_parameters)
  bounds = parse_parameter_bounds(parameter_bounds)
  per_file = parse_per_file(per_file_parameters, len(files))
  validate_parameter_constraints(
    {**fixed, **{k: v[0] for k, v in per_file.items()}}, init, bounds
  )
  only_models = split_models(models)
  extras = split_models(extra_models)
  if only_models and extras:
    raise AssessmentError(
      "Use either --models (fit only those models) or --extra-models (add to curve-library screening), not both."
    )
  if q_min is not None and (not math.isfinite(q_min) or q_min <= 0):
    raise AssessmentError(f"q_min must be a positive finite number (got {q_min}).")
  if q_max is not None and (not math.isfinite(q_max) or q_max <= 0):
    raise AssessmentError(f"q_max must be a positive finite number (got {q_max}).")
  if q_min is not None and q_max is not None and q_min >= q_max:
    raise AssessmentError(
      f"q_min ({q_min:g}) must be strictly less than q_max ({q_max:g})."
    )
  notes: list[str] = []
  datasets: list[Any] = []
  labels: list[str] = []

  with quiet_science(notes):
    for item in files:
      data, meta = load_file(Path(item))
      data_meta = meta.get("data") or {}
      n_invalid = int(data_meta.get("excluded_invalid_points") or 0)
      dropped = list(data_meta.get("excluded_points_without_dI") or [])
      cleaned = data
      if not dropped:
        cleaned, extra_dropped = drop_points_without_uncertainty(cleaned)
        dropped.extend(extra_dropped)
      if n_invalid:
        notes.append(f"{Path(item).name}: {invalid_points_note(n_invalid)}")
      if dropped:
        notes.append(f"{Path(item).name}: {dropped_points_note(dropped)}")
      probe = IQuana()
      configure_fitter_data(probe, cleaned, q_min=q_min, q_max=q_max)
      active_n = inspect_data(probe.data)["points_active"]
      if active_n < 5:
        raise AssessmentError(
          f"{Path(item).name} has only {active_n} active point(s) in the requested Q range "
          "(at least 5 are required)."
        )
      datasets.append(cleaned)
      labels.append(Path(item).name)

  scores = [_signal_to_noise(d) for d in datasets]
  ref_idx = int(np.argmax(scores))
  ref_data = datasets[ref_idx]
  ref_probe = IQuana()
  configure_fitter_data(ref_probe, ref_data, q_min=q_min, q_max=q_max)
  features = describe_features(ref_probe.data)
  particle_sld = _match_point(per_file, datasets)

  count = max(1, min(int(max_candidates), MAX_CANDIDATES))
  plan: list[tuple[str, dict[str, Any] | None, str]] = []
  seen: set[str] = set()

  def add(expr: str, start: dict[str, Any] | None, origin: str) -> None:
    if expr not in seen:
      seen.add(expr)
      plan.append((expr, start, origin))

  if only_models:
    for model, sf in only_models:
      add(expression_of(model, sf), None, "user specified")
  else:
    suggestions: list[dict[str, Any]] = []
    if on_progress:
      on_progress(f"Searching curve library on reference curve ({labels[ref_idx]})…")
    try:
      with quiet_science():
        guess = suggest_models(
          ref_probe.data, top=max(count + 2, 6), starting_values=count
        )
      suggestions = [
        item for item in guess["suggestions"] if item.get("loadable", True)
      ]
    except GuessUnavailable as exc:
      notes.append(str(exc))

    for item in suggestions[:count]:
      add(item["expression"], item.get("start"), "curve library")
    for model, sf in extras:
      add(expression_of(model, sf), None, "user specified")
    if not plan:
      for name in baseline_models(features):
        add(name, None, "shape fallback")
    else:
      added = 0
      for name in baseline_models(features):
        if added >= MAX_BASELINES:
          break
        if name not in seen:
          add(name, None, "baseline")
          added += 1

  serialized_list = [serialize_data(d) for d in datasets]
  payloads = [
    {
      "datasets": serialized_list,
      "labels": labels,
      "expression": expr,
      "start": start,
      "origin": origin,
      "fixed": fixed,
      "init": init,
      "bounds": bounds,
      "per_file": per_file,
      "particle_sld": particle_sld,
      "q_min": q_min,
      "q_max": q_max,
    }
    for expr, start, origin in plan
  ]

  if on_progress:
    names = ", ".join(expr for expr, _, _ in plan)
    on_progress(
      f"Jointly fitting {len(plan)} candidate models across {len(files)} curves ({names})…"
    )

  n_workers = default_workers() if workers is None else max(1, int(workers))
  if n_workers <= 1 or len(payloads) <= 1:
    results = [_fit_series_worker(p) for p in payloads]
  else:
    with concurrent.futures.ProcessPoolExecutor(
      max_workers=min(n_workers, len(payloads))
    ) as pool:
      results = [
        f.result() for f in [pool.submit(_fit_series_worker, p) for p in payloads]
      ]

  candidates: list[dict[str, Any]] = []
  curves_by_model: dict[str, list[np.ndarray]] = {}
  for res in results:
    cand = res["candidate"]
    candidates.append(cand)
    if "curves" in res:
      curves_by_model[cand["model"]] = [
        np.asarray(c, dtype=float) for c in res["curves"]
      ]
    notes.extend(res.get("notes") or [])

  calibrated = all(inspect_data(d).get("has_intensity_errors") for d in datasets)
  rescaled = rank_candidates(candidates, calibrated=calibrated)
  winner = next((c for c in candidates if "error" not in c), None)
  best_model = winner["model"] if winner else None

  # Apply q_range to stored datasets for plotting
  plotted_datasets: list[Any] = []
  for data in datasets:
    probe = IQuana()
    configure_fitter_data(probe, data, q_min=q_min, q_max=q_max)
    plotted_datasets.append(probe.data)

  return SeriesAnalysis(
    files=[str(Path(f)) for f in files],
    labels=labels,
    datasets=plotted_datasets,
    reference_label=labels[ref_idx],
    fixed_parameters=fixed,
    per_file_parameters=per_file,
    candidates=candidates,
    best_model=best_model,
    best_curves=curves_by_model.get(best_model, []) if best_model else [],
    rescaled_bic=rescaled,
    notes=filter_warnings(notes),
    q_range={"q_min": q_min, "q_max": q_max},
  )
