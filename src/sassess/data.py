"""Dataset loading, cleaning, serialization, and runtime helpers."""

from __future__ import annotations

import contextlib
import io
import math
import signal
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from iquana import IQuana, examples
from sasdata.dataloader.data_info import Data1D
from sasdata.dataloader.loader import Loader

_LOADER_LOCK = threading.RLock()
_SCIENCE_LOCK = threading.RLock()
_DATA_ARRAYS = ("x", "y", "dy", "dx", "dxl", "dxw")


class AssessmentError(ValueError):
  """A user-facing error in data loading, configuration, or fitting."""


class FitTimeout(RuntimeError):
  """A fit exceeded its wall-clock limit and was interrupted."""


@contextlib.contextmanager
def quiet_science(collected: list[str] | None = None) -> Iterator[None]:
  """Silence noisy stdout from IQuana/BUMPS and optionally collect warnings."""
  with _SCIENCE_LOCK, warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter("always")
    with contextlib.redirect_stdout(io.StringIO()):
      yield
  if collected is not None:
    collected.extend(str(item.message) for item in captured)


@contextlib.contextmanager
def time_limit(seconds: float) -> Iterator[None]:
  """Interrupt a runaway BUMPS fit after ``seconds`` on POSIX main threads."""
  usable = (
    hasattr(signal, "SIGALRM")
    and threading.current_thread() is threading.main_thread()
    and seconds > 0
  )
  if not usable:
    yield
    return

  def interrupt(_signum: int, _frame: Any) -> None:
    raise FitTimeout(f"exceeded {seconds:g} s")

  previous = signal.signal(signal.SIGALRM, interrupt)
  signal.setitimer(signal.ITIMER_REAL, seconds)
  try:
    yield
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)


def normalize_value(value: Any) -> Any:
  """Convert NumPy scalars/arrays and non-finite floats into JSON-safe values."""
  if isinstance(value, (bool, np.bool_)):
    return bool(value)
  if isinstance(value, np.integer):
    return int(value)
  if isinstance(value, (float, np.floating)):
    number = float(value)
    return number if math.isfinite(number) else None
  if isinstance(value, np.ndarray):
    return [normalize_value(item) for item in value.tolist()]
  if isinstance(value, dict):
    return {str(key): normalize_value(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [normalize_value(item) for item in value]
  return value


def round_sig(value: Any, digits: int = 6) -> Any:
  """Round a finite number to ``digits`` significant figures."""
  normalized = normalize_value(value)
  if isinstance(normalized, float):
    return float(f"{normalized:.{digits}g}")
  return normalized


def active_arrays(data: Any) -> dict[str, np.ndarray]:
  """Return finite, unmasked points inside the dataset's active Q range."""
  q = np.asarray(data.x, dtype=float)
  intensity = np.asarray(data.y, dtype=float)
  keep = np.isfinite(q) & np.isfinite(intensity) & (q > 0)
  mask = getattr(data, "mask", None)
  if mask is not None and np.asarray(mask).shape == keep.shape:
    keep &= ~np.asarray(mask, dtype=bool)
  q_min = getattr(data, "qmin", None)
  q_max = getattr(data, "qmax", None)
  if q_min is not None:
    keep &= q >= float(q_min)
  if q_max is not None:
    keep &= q <= float(q_max)

  result: dict[str, np.ndarray] = {"index": keep, "q": q[keep], "i": intensity[keep]}
  for name, attribute in (("di", "dy"), ("dq", "dx")):
    values = getattr(data, attribute, None)
    if values is None:
      continue
    array = np.asarray(values, dtype=float)
    if array.shape == keep.shape and np.any(np.isfinite(array) & (array > 0)):
      result[name] = array[keep]
  return result


def clean_invalid_points(data: Any) -> tuple[Any, int]:
  """Remove points with non-finite or non-positive Q or non-finite intensity."""
  x = np.asarray(data.x, dtype=float)
  y = np.asarray(data.y, dtype=float)
  usable = np.isfinite(x) & (x > 0) & np.isfinite(y)
  if usable.all():
    return data, 0
  arrays: dict[str, Any] = {}
  for name in _DATA_ARRAYS:
    values = getattr(data, name, None)
    if values is None:
      continue
    arr = np.asarray(values, dtype=float)
    arrays[name] = arr[usable] if arr.shape == usable.shape else None
  cleaned = Data1D(
    x=arrays["x"], y=arrays["y"], dy=arrays.get("dy"), dx=arrays.get("dx")
  )
  for name in ("dxl", "dxw"):
    if arrays.get(name) is not None:
      setattr(cleaned, name, arrays[name])
  for name in ("filename", "title", "_xunit", "_yunit"):
    if hasattr(data, name):
      setattr(cleaned, name, getattr(data, name))
  return cleaned, int(np.sum(~usable))


def invalid_points_note(count: int) -> str:
  return (
    f"{count} point(s) with non-positive Q or non-finite Q/I were excluded "
    "during loading."
  )


def drop_points_without_uncertainty(data: Any) -> tuple[Any, list[float]]:
  """Remove points whose dI is zero, negative, or missing when other points have dI.

  BUMPS weights each point by 1/dI and refuses a dataset where any single point
  has non-positive dI. Datasets with no usable dI at all are kept intact and
  fitted with |I| weighting instead.
  """
  dy = getattr(data, "dy", None)
  if dy is None:
    return data, []
  dy_arr = np.asarray(dy, dtype=float)
  usable = np.isfinite(dy_arr) & (dy_arr > 0)
  if usable.all() or not usable.any():
    return data, []
  x = np.asarray(data.x, dtype=float)
  arrays: dict[str, Any] = {}
  for name in _DATA_ARRAYS:
    values = getattr(data, name, None)
    if values is None:
      continue
    arr = np.asarray(values, dtype=float)
    arrays[name] = arr[usable] if arr.shape == usable.shape else None
  cleaned = Data1D(
    x=arrays["x"], y=arrays["y"], dy=arrays.get("dy"), dx=arrays.get("dx")
  )
  for name in ("dxl", "dxw"):
    if arrays.get(name) is not None:
      setattr(cleaned, name, arrays[name])
  for name in ("filename", "title", "_xunit", "_yunit"):
    if hasattr(data, name):
      setattr(cleaned, name, getattr(data, name))
  return cleaned, [float(value) for value in x[~usable]]


def dropped_points_note(dropped: list[float]) -> str:
  shown = ", ".join(f"{value:.4g}" for value in dropped[:5])
  more = f" and {len(dropped) - 5} more" if len(dropped) > 5 else ""
  return (
    f"{len(dropped)} point(s) with zero or missing intensity uncertainty (dI) "
    f"were excluded, at Q = {shown}{more} Å⁻¹. Such points cannot be weighted "
    "in a fit; check them in the reduction."
  )


def serialize_data(data: Any) -> dict[str, Any]:
  """Convert a Data1D into a plain pickle/JSON-friendly dict for worker pools."""
  payload: dict[str, Any] = {
    "name": str(getattr(data, "filename", "") or getattr(data, "title", "") or ""),
    "y_unit": str(getattr(data, "_yunit", "") or ""),
  }
  for name in _DATA_ARRAYS:
    values = getattr(data, name, None)
    if values is None:
      continue
    array = np.asarray(values, dtype=float)
    if array.ndim == 1 and array.size:
      payload[name] = array.copy()
  return payload


def deserialize_data(payload: dict[str, Any]) -> Data1D:
  """Rebuild a Data1D from a serialized payload."""

  def _arr(name: str) -> np.ndarray | None:
    values = payload.get(name)
    if values is None:
      return None
    if isinstance(values, np.ndarray):
      return values.astype(float, copy=True)
    return np.asarray([np.nan if v is None else v for v in values], dtype=float)

  data = Data1D(x=_arr("x"), y=_arr("y"), dx=_arr("dx"), dy=_arr("dy"))
  for name in ("dxl", "dxw"):
    values = _arr(name)
    if values is not None:
      setattr(data, name, values)
  data.filename = str(payload.get("name") or "dataset")
  if payload.get("y_unit"):
    data._yunit = payload["y_unit"]
  return data


def resolution_type(data: Any) -> str:
  dxl = getattr(data, "dxl", None)
  dxw = getattr(data, "dxw", None)
  if dxl is not None and np.any(np.isfinite(dxl) & (np.asarray(dxl) > 0)):
    return "slit"
  if dxw is not None and np.any(np.isfinite(dxw) & (np.asarray(dxw) > 0)):
    return "slit"
  dx = getattr(data, "dx", None)
  if dx is not None and np.any(np.isfinite(dx) & (np.asarray(dx) > 0)):
    return "pinhole"
  return "none"


def inspect_data(data: Any) -> dict[str, Any]:
  """Summarize a Data1D object's points, Q range, errors, and resolution."""
  q_all = np.asarray(data.x, dtype=float)
  arrays = active_arrays(data)
  q_active = arrays["q"]
  return {
    "points_total": int(q_all.size),
    "points_active": int(q_active.size),
    "actual_q_range": (
      {
        "min": round_sig(float(np.min(q_active)), 5),
        "max": round_sig(float(np.max(q_active)), 5),
      }
      if q_active.size
      else {"min": None, "max": None}
    ),
    "has_intensity_errors": "di" in arrays,
    "resolution_type": resolution_type(data),
  }


def configure_fitter_data(
  fitter: IQuana,
  data: Data1D,
  *,
  q_min: float | None = None,
  q_max: float | None = None,
) -> None:
  """Attach a Data1D to an IQuana fitter with matching resolution, weighting, and Q range."""
  fitter.set_data(data)
  fitter.set_resolution("data" if resolution_type(data) != "none" else "none")
  fitter.set_weighting("dI" if "di" in active_arrays(data) else "abs")
  if q_min is not None or q_max is not None:
    fitter.set_q_range(qmin=q_min, qmax=q_max)


def load_file(path: Path) -> tuple[Data1D, dict[str, Any]]:
  """Load a reduced 1D SAS file via sasdata, dropping invalid Q/I/dI points."""
  if not path.is_file():
    raise FileNotFoundError(f"Data file not found: {path}")
  with _LOADER_LOCK, quiet_science():
    loaded = Loader().load(str(path))
  if not loaded:
    raise AssessmentError(f"Could not read 1D SAS data from {path}")
  raw = loaded[0]
  if not isinstance(raw, Data1D):
    raise AssessmentError(
      f"{path.name} is not 1D reduced scattering data ({type(raw).__name__})."
    )
  if not getattr(raw, "filename", None):
    raw.filename = path.name
  cleaned, n_invalid = clean_invalid_points(raw)
  cleaned, dropped = drop_points_without_uncertainty(cleaned)
  info = inspect_data(cleaned)
  if info["points_active"] < 5:
    raise AssessmentError(
      f"{path.name} has only {info['points_active']} valid data point(s) "
      "(at least 5 are required)."
    )
  if n_invalid:
    info["excluded_invalid_points"] = n_invalid
  if dropped:
    info["excluded_points_without_dI"] = dropped
  meta = {
    "kind": "file",
    "file_name": path.name,
    "path": str(path.resolve()),
    "data": info,
  }
  return cleaned, meta


def load_example(name: str) -> tuple[Data1D, dict[str, Any]]:
  """Load a bundled IQuana example dataset by name."""
  with quiet_science():
    raw = examples.load(name)
  if not isinstance(raw, Data1D):
    raise AssessmentError(
      f"Example '{name}' is not 1D scattering data ({type(raw).__name__})."
    )
  cleaned, n_invalid = clean_invalid_points(raw)
  cleaned, dropped = drop_points_without_uncertainty(cleaned)
  info = inspect_data(cleaned)
  if n_invalid:
    info["excluded_invalid_points"] = n_invalid
  if dropped:
    info["excluded_points_without_dI"] = dropped
  meta = {
    "kind": "example",
    "file_name": str(getattr(cleaned, "filename", None) or name),
    "name": name,
    "data": info,
  }
  return cleaned, meta
