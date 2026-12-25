"""Integration tests for single-curve parallel fitting and joint series fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from iquana import IQuana
from sasdata.dataloader.data_info import Data1D

from sassess.data import AssessmentError
from sassess.fitting import AnalysisState, _build_fitter, model_info
from sassess.series import parse_per_file, run_series_analysis


def test_guided_single_curve_parallel_and_cached_guess(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  # 1. Parallel candidate fitting (workers=2) on a synthetic 50 Å sphere (Guess off)
  monkeypatch.setenv("SASSESS_GUESS", "off")
  csv_path = _write_contrast_sphere_csv(
    tmp_path / "sphere50.csv",
    radius=50.0,
    sld_particle=1.0,
    sld_solvent=6.0,
    seed=7,
  )
  state = AnalysisState.from_file(csv_path)
  res = state.run_guided(
    extra_models="sphere,cylinder",
    max_candidates=2,
    workers=2,
  )
  assert res["best_model"] == "sphere"
  fitted = res["fit"]["fitted"]
  assert 47.0 < fitted["radius"]["value"] < 53.0

  # 2. Real Sassafras curve-library screening on 100nmSpheresNodQ (radius ~ 500 Å)
  monkeypatch.delenv("SASSESS_GUESS", raising=False)
  ex_state = AnalysisState.from_example("sphere")
  ex_res = ex_state.run_guided(max_candidates=2, workers=2)
  assert ex_res["best_model"] is not None
  pd = ex_res["fit"]["polydispersity"]
  for entry in pd.values():
    assert entry["width"] > 1e-3


def test_in_memory_refinement_and_conditional_tracking(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")
  state = AnalysisState.from_example("sphere")
  state.run_guided(extra_models="sphere", max_candidates=1, workers=1)
  assert state.was_refined() is False

  # Fixing a well-determined fitted parameter at its own fitted value flags conditional_on
  radius_val = state.last_fit["fitted"]["radius"]["value"]  # type: ignore[index]
  out = state.set_parameter("radius", value=radius_val, vary=False)
  assert "warning" in out
  assert "radius" in state.conditional_on

  fit_out = state.run_fit(method="lm")
  assert "radius" in fit_out["conditional_on"]
  assert state.was_refined() is True

  # Unfixing clears conditional tracking
  state.set_parameter("radius", vary=True)
  assert "radius" not in state.conditional_on

  info = model_info("sphere")
  assert info["model"] == "sphere"
  assert any(p["name"] == "radius" for p in info["parameters"])


def _write_contrast_sphere_csv(
  path: Path, *, radius: float, sld_particle: float, sld_solvent: float, seed: int
) -> Path:
  q = np.geomspace(0.005, 0.25, 60)
  fitter = IQuana()
  fitter.set_data(Data1D(x=q, y=np.ones_like(q), dy=0.05 * np.ones_like(q)))
  fitter.set_model("sphere")
  fitter.set_resolution("none")
  fitter.set_param("scale", value=0.02)
  fitter.set_param("background", value=0.02)
  fitter.set_param("radius", value=radius)
  fitter.set_param("sld", value=sld_particle)
  fitter.set_param("sld_solvent", value=sld_solvent)
  theory = np.asarray(fitter.calculate(), dtype=float)
  rng = np.random.default_rng(seed)
  di = np.maximum(0.03 * theory, 1e-4)
  obs = theory + rng.normal(0.0, di)
  lines = ["Q,I,dI"] + [
    f"{qv:.6g},{iv:.6g},{dv:.6g}" for qv, iv, dv in zip(q, obs, di, strict=True)
  ]
  path.write_text("\n".join(lines), encoding="utf-8")
  return path


def test_slow_polydisperse_parallelepiped_two_stage_prefit() -> None:
  from sassess.data import serialize_data
  from sassess.fitting import _fit_candidate_worker

  # Generate a synthetic ribbon-like parallelepiped curve with pinhole dQ
  q = np.geomspace(0.004, 0.5, 68)
  dq = 0.05 * q
  true_fitter = IQuana()
  true_fitter.set_data(Data1D(x=q, y=np.ones_like(q), dy=0.03 * np.ones_like(q), dx=dq))
  true_fitter.set_model("parallelepiped")
  true_fitter.set_param("scale", value=0.05)
  true_fitter.set_param("background", value=0.08)
  true_fitter.set_param("length_a", value=12.0)
  true_fitter.set_param("length_b", value=40.0)
  true_fitter.set_param("length_c", value=180.0)
  true_fitter.set_param("sld", value=1.0)
  true_fitter.set_param("sld_solvent", value=6.0)
  theory = np.asarray(true_fitter.calculate(), dtype=float)
  rng = np.random.default_rng(19)
  di = np.maximum(0.03 * theory, 1e-4)
  obs = theory + rng.normal(0.0, di)
  data = Data1D(x=q, y=obs, dy=di, dx=dq)

  # Library start with slow 2-axis fixed polydispersity (~4.5s per curve if not pre-fitted)
  slow_start = {
    "parameters": {
      "length_a": 18.0,
      "length_b": 55.0,
      "length_c": 140.0,
      "sld": 1.0,
      "sld_solvent": 6.0,
    },
    "polydispersity": {
      "length_a": {"width": 0.25, "distribution": "gaussian"},
      "length_b": {"width": 0.25, "distribution": "gaussian"},
    },
  }
  out = _fit_candidate_worker(
    {
      "data": serialize_data(data),
      "model": "parallelepiped",
      "structure_factor": None,
      "start": slow_start,
      "origin": "curve library",
      "fixed": {"sld": 1.0, "sld_solvent": 6.0},
    }
  )
  cand = out["candidate"]
  assert "error" not in cand
  assert cand["verdict"] in ("good", "acceptable")
  assert not cand.get("limited_iterations")
  dims = sorted(
    [
      cand["fitted"]["length_a"],
      cand["fitted"]["length_b"],
      cand["fitted"]["length_c"],
    ]
  )
  assert 8.0 < dims[0] < 16.0
  assert 30.0 < dims[1] < 50.0
  assert 140.0 < dims[2] < 220.0


def test_user_models_sld_init_and_bounds(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")
  csv_path = _write_contrast_sphere_csv(
    tmp_path / "sphere50.csv",
    radius=50.0,
    sld_particle=1.0,
    sld_solvent=6.0,
    seed=11,
  )
  state = AnalysisState.from_file(csv_path)
  res = state.run_guided(
    models="sphere,cylinder",
    sld=1.0,
    sld_solvent=6.0,
    init_parameters="radius=45",
    parameter_bounds="radius=35:65",
    workers=1,
  )
  # Only the requested models are fitted (no baseline additions)
  assert [c["model"] for c in res["candidates"]] == ["sphere", "cylinder"] or set(
    c["model"] for c in res["candidates"]
  ) == {"sphere", "cylinder"}
  assert res["best_model"] == "sphere"
  assert res["fixed_parameters"]["sld"] == 1.0
  assert res["fixed_parameters"]["sld_solvent"] == 6.0
  assert res["init_parameters"] == {"radius": 45.0}
  assert res["parameter_bounds"] == {"radius": [35.0, 65.0]}
  fitted_r = res["fit"]["fitted"]["radius"]["value"]
  assert 47.0 < fitted_r < 53.0
  # Physical scale should be recovered close to true 0.02 when SLDs are known
  fitted_scale = res["fit"]["fitted"]["scale"]["value"]
  assert 0.015 < fitted_scale < 0.025


def test_series_joint_contrast_variation(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")
  files = [
    _write_contrast_sphere_csv(
      tmp_path / "d2o.csv", radius=45.0, sld_particle=1.2, sld_solvent=6.36, seed=1
    ),
    _write_contrast_sphere_csv(
      tmp_path / "mix.csv", radius=45.0, sld_particle=1.2, sld_solvent=2.5, seed=2
    ),
    _write_contrast_sphere_csv(
      tmp_path / "h2o.csv", radius=45.0, sld_particle=1.2, sld_solvent=-0.56, seed=3
    ),
  ]
  assert parse_per_file("sld_solvent=6.36/2.5/-0.56", 3) == {
    "sld_solvent": [6.36, 2.5, -0.56]
  }
  series = run_series_analysis(
    files,
    models="sphere",
    sld=1.2,
    init_parameters="radius=40",
    parameter_bounds="radius=30:60",
    per_file_parameters="sld_solvent=6.36/2.5/-0.56",
    q_min=0.008,
    q_max=0.2,
    workers=1,
  )
  assert [c["model"] for c in series.candidates] == ["sphere"]
  assert series.best_model == "sphere"
  winner = series.to_dict()["best_fit"]
  assert winner["verdict"] in ("good", "acceptable")
  assert 40.0 < winner["shared"]["radius"]["value"] < 50.0
  assert len(series.best_curves) == 3

  # Fixed background should be respected instead of overwritten with vary=True
  fixed_series = run_series_analysis(
    files[:2],
    models="sphere",
    fixed_parameters="sld=1.2,background=0.02",
    per_file_parameters="sld_solvent=6.36/2.5",
    workers=1,
  )
  ds = fixed_series.to_dict()["best_fit"]["datasets"]
  assert all(abs(row["background"] - 0.02) < 1e-9 for row in ds)

  with pytest.raises(AssessmentError):
    parse_per_file("sld_solvent=6.36/nan", 2)


def test_state_validation_notes_slit_and_unfitted_regression_guard(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")
  # CSV with one invalid Q=0 row and one zero-dI row should surface both notes
  src = _write_contrast_sphere_csv(
    tmp_path / "dirty.csv",
    radius=50.0,
    sld_particle=1.0,
    sld_solvent=6.0,
    seed=23,
  )
  lines = src.read_text(encoding="utf-8").splitlines()
  lines.insert(1, "-0.01,10.0,0.5")
  lines[3] = lines[3].rsplit(",", 1)[0] + ",0.0"
  src.write_text("\n".join(lines), encoding="utf-8")

  state = AnalysisState.from_file(src)
  joined_notes = " ".join(state.notes)
  assert "non-positive Q" in joined_notes
  assert "zero or missing intensity uncertainty" in joined_notes

  state.run_guided(models="sphere", sld=1.0, sld_solvent=6.0, workers=1)
  assert state.current_expression == "sphere"

  # set_parameter auto-expands bounds when value exceeds existing max, and rejects NaN / bad bounds
  state.set_parameter("radius", min=10.0, max=60.0)
  out = state.set_parameter("radius", value=120.0)
  assert out["setting"]["value"] == pytest.approx(120.0)
  assert out["setting"]["max"] >= 120.0
  with pytest.raises(AssessmentError):
    state.set_parameter("radius", value=float("nan"))
  with pytest.raises(AssessmentError):
    state.set_parameter("radius", min=80.0, max=20.0)

  # set_polydispersity / set_q_range / run_fit validation
  with pytest.raises(AssessmentError):
    state.set_polydispersity("radius", width=1.5)
  with pytest.raises(AssessmentError):
    state.set_polydispersity("radius", width=0.1, distribution="bogus")
  before_q_range = dict(state.q_range)
  before_active = state.data_info["points_active"]
  with pytest.raises(AssessmentError, match="at least 5"):
    state.set_q_range(q_min=0.24, q_max=0.25)
  assert state.q_range == before_q_range
  assert state.data_info["points_active"] == before_active
  with pytest.raises(AssessmentError):
    state.run_fit(method="bogus_method")

  # set_model splits form@sf and clears stale last_fit; regression guard restores best fit
  state.set_model("cylinder@hardsphere")
  assert state.current_expression == "cylinder@hardsphere"
  assert state.last_fit is None
  reverted = state.restore_best_if_regressed()
  assert reverted is not None
  assert reverted["reverted_from"] == "cylinder@hardsphere"
  assert reverted["reverted_from_chisq"] is None
  assert state.current_expression == "sphere"
  assert state.last_fit is not None

  # Slit resolution is preserved in _build_fitter
  q = np.geomspace(0.01, 0.2, 25)
  slit = Data1D(x=q, y=np.ones_like(q), dy=0.05 * np.ones_like(q))
  slit.dxl = 0.02 * np.ones_like(q)
  fitter = _build_fitter(slit, "sphere", None, {})
  assert fitter.data.dxl is not None
  assert np.allclose(fitter.data.dxl, 0.02)
  assert getattr(fitter, "resolution_mode", None) != "none"
