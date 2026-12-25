"""Model suggestions from the Sassafras curve library ("Guess").

The Sassafras Guesser and underlying curve library are cached once per process
so batch runs over many data files avoid reloading the ~290 MB library.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from sassess.data import active_arrays

CAUTION = (
  "A low chi-squared means a model CAN describe the curve shape, not that it "
  "is the right description of the sample. Check each suggestion against "
  "what is known about the sample."
)
ASSUMED_RELATIVE_UNCERTAINTY = 0.05
INSTALL_HINT = (
  'Install with: pip install "sassess[guess]" and then '
  "python -m sassafras.library fetch"
)

_CACHED_SESSION: Any = None
_CACHED_GUESSER: Any = None
_DATASET_COUNTER = 0
_GUESSER_LOCK = threading.Lock()


class GuessUnavailable(RuntimeError):
  """Sassafras or its curve library is not installed."""


def _is_disabled() -> bool:
  return os.environ.get("SASSESS_GUESS", "").strip().lower() in {"off", "0", "false"}


def guess_status() -> dict[str, Any]:
  """Report whether Sassafras and its curve library are available."""
  if _is_disabled():
    return {"available": False, "reason": "Guess is disabled via environment variable."}
  try:
    from sassafras.library import Library  # pyright: ignore[reportMissingImports]
  except ImportError:
    return {
      "available": False,
      "reason": "The sassafras package is not installed. " + INSTALL_HINT,
    }
  folders = [
    str(folder)
    for folder in (
      Library.find(None),
      Library.find(None, "library_sq", "SASSAFRAS_LIBRARY_SQ"),
    )
    if folder
  ]
  if not folders:
    return {
      "available": False,
      "reason": "The Sassafras curve library is not downloaded. " + INSTALL_HINT,
    }
  return {"available": True, "folders": folders}


def _number(value: Any) -> Any:
  if isinstance(value, (float, np.floating)):
    return float(f"{float(value):.6g}") if math.isfinite(value) else None
  if isinstance(value, np.integer):
    return int(value)
  return value


def _sassafras_dataset(data: Any, *, dataset_id: str) -> Any:
  """Copy active points of a Data1D into a Sassafras Dataset."""
  from sassafras.backend import Dataset  # pyright: ignore[reportMissingImports]

  arrays = active_arrays(data)
  q, intensity = arrays["q"], arrays["i"]
  di, dq = arrays.get("di"), arrays.get("dq")
  keep = np.ones(q.size, dtype=bool)
  if di is not None:
    keep &= np.isfinite(di) & (di > 0)
  if int(np.sum(keep)) < 8:
    raise ValueError(
      "Guess needs at least 8 valid points in the active Q range; this dataset "
      f"has {int(np.sum(keep))}."
    )
  order = np.argsort(q[keep])
  q_clean = np.ascontiguousarray(q[keep][order], dtype=float)
  i_clean = np.ascontiguousarray(intensity[keep][order], dtype=float)
  dq_clean = None if dq is None else np.ascontiguousarray(dq[keep][order], dtype=float)
  if di is not None:
    sigma = np.ascontiguousarray(di[keep][order], dtype=float)
  else:
    abs_i = np.abs(i_clean)
    floor = max(float(np.median(abs_i)) * 1e-3, 1e-30)
    sigma = ASSUMED_RELATIVE_UNCERTAINTY * np.maximum(abs_i, floor)
  return Dataset(
    id=dataset_id,
    label="sassess",
    source="local:sassess",
    q=q_clean,
    i=i_clean,
    di=sigma,
    dq=dq_clean,
  )


def _start(values: dict[str, Any]) -> dict[str, Any]:
  return {
    "parameters": {
      str(name): _number(value) for name, value in values["params"].items()
    },
    "polydispersity": {
      str(name): {
        "width": _number(setting["width"]),
        "distribution": setting["type"],
      }
      for name, setting in values["pd"].items()
    },
    "chisq_n": _number(values.get("chisq_n")),
    "polished": bool(values.get("polished")),
  }


def _get_guesser() -> tuple[Any, Any]:
  """Return a process-cached (Session, Guesser) pair so batch runs load once."""
  global _CACHED_SESSION, _CACHED_GUESSER
  with _GUESSER_LOCK:
    if _CACHED_GUESSER is None or _CACHED_SESSION is None:
      from sassafras.backend import Session  # pyright: ignore[reportMissingImports]
      from sassafras.guess import Guesser  # pyright: ignore[reportMissingImports]

      _CACHED_SESSION = Session()
      _CACHED_GUESSER = Guesser(_CACHED_SESSION)
    return _CACHED_SESSION, _CACHED_GUESSER


def _release_dataset(session: Any, dataset_id: str) -> None:
  """Drop a finished dataset and its Q-grid calculators while keeping compiled kernels."""
  lock = getattr(session, "lock", None)

  def _evict() -> None:
    session.datasets.pop(dataset_id, None)
    calculators = getattr(session, "_calculators", None)
    if isinstance(calculators, dict):
      for key in [
        k for k in calculators if isinstance(k, tuple) and k[:1] == (dataset_id,)
      ]:
        calculators.pop(key, None)

  if lock is not None:
    with lock:
      _evict()
  else:
    _evict()


def suggest_models(
  data: Any,
  *,
  top: int = 5,
  starting_values: int = 3,
  also: list[tuple[str, str | None]] | None = None,
  usable: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
  """Rank models against the Sassafras curve library and derive starting values."""
  global _DATASET_COUNTER
  status = guess_status()
  if not status["available"]:
    raise GuessUnavailable(status["reason"])

  from sassafras.backend import UserError  # pyright: ignore[reportMissingImports]

  session, guesser = _get_guesser()
  with _GUESSER_LOCK:
    _DATASET_COUNTER += 1
    dataset_id = f"d{_DATASET_COUNTER}"
  dataset = _sassafras_dataset(data, dataset_id=dataset_id)
  session.datasets[dataset.id] = dataset
  try:
    try:
      ranked = guesser.suggest(
        {"dataset": dataset.id, "top": int(top), "with_values": False}
      )
    except UserError as exc:
      raise ValueError(str(exc)) from exc

    suggestions: list[dict[str, Any]] = []
    with_values = 0
    for entry in ranked["suggestions"]:
      suggestion: dict[str, Any] = {
        "model": entry["form"],
        "structure_factor": entry["structure_factor"],
        "expression": entry["model"],
        "library_chisq_n": _number(entry["chisq_n"]),
        "relative_score": _number(entry["weight"]),
        "loadable": bool(entry["loadable"]),
      }
      if entry.get("reason"):
        suggestion["note"] = entry["reason"]
      if suggestion["loadable"] and usable is not None and not usable(entry["model"]):
        suggestion["loadable"] = False
        suggestion["note"] = "this model cannot be set up by the fitting engine"
      if suggestion["loadable"] and with_values < starting_values:
        with_values += 1
        try:
          values = guesser.starting_values(
            {
              "dataset": dataset.id,
              "model": entry["form"],
              "structure_factor": entry["structure_factor"],
            }
          )
        except UserError as exc:
          suggestion["note"] = str(exc)
        else:
          suggestion["start"] = _start(values)
          if values.get("note"):
            suggestion["note"] = values["note"]
      suggestions.append(suggestion)

    requested: list[dict[str, Any]] = []
    for model, structure_factor in also or []:
      req: dict[str, Any] = {
        "model": model,
        "structure_factor": structure_factor,
        "expression": f"{model}@{structure_factor}" if structure_factor else model,
      }
      try:
        values = guesser.starting_values(
          {"dataset": dataset.id, "model": model, "structure_factor": structure_factor}
        )
      except Exception as exc:
        req["note"] = str(exc)[:200]
      else:
        if values.get("params"):
          req["start"] = _start(values)
        if values.get("note"):
          req["note"] = values["note"]
      requested.append(req)
  finally:
    _release_dataset(session, dataset.id)

  result_note = (
    {}
    if "di" in active_arrays(data)
    else {
      "note": (
        "The data has no intensity uncertainties; library scores assume "
        f"{ASSUMED_RELATIVE_UNCERTAINTY:.0%} relative uncertainty."
      )
    }
  )
  return {
    **result_note,
    "source": "Sassafras curve library",
    "library": ranked.get("library"),
    "points_used": int(ranked.get("used_points", dataset.q.size)),
    "suggestions": suggestions,
    "requested": requested,
    "caution": CAUTION,
  }
