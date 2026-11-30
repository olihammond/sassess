"""Unit tests for data loading, diagnostics, ranking, and fast plotting."""

from __future__ import annotations

import numpy as np
import pytest
from sasdata.dataloader.data_info import Data1D

from sassess.data import (
  AssessmentError,
  deserialize_data,
  drop_points_without_uncertainty,
  inspect_data,
  load_example,
  serialize_data,
)
from sassess.diagnostics import (
  assess_fit,
  baseline_models,
  describe_features,
  residual_diagnostics,
)
from sassess.plotting import (
  fit_figure_html,
  html_figures_mode,
  render_candidates_bytes,
  render_fit_bytes,
)
from sassess.ranking import (
  merge_fixed_parameters,
  parse_fixed_parameters,
  parse_init_parameters,
  parse_parameter_bounds,
  rank_candidates,
  scale_limit,
  split_models,
  validate_parameter_constraints,
)


def _synthetic_sphere_data(n: int = 80, radius: float = 50.0) -> Data1D:
  q = np.geomspace(0.005, 0.3, n)
  qr = q * radius
  ff = 3.0 * (np.sin(qr) - qr * np.cos(qr)) / (qr**3)
  intensity = 10.0 * ff**2 + 0.01
  di = 0.05 * intensity
  return Data1D(x=q, y=intensity, dy=di)


def test_drop_points_without_uncertainty_and_roundtrip() -> None:
  q = np.linspace(0.01, 0.1, 10)
  i = np.ones(10)
  di = np.array([0.1, 0.0, -0.1, np.nan, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
  raw = Data1D(x=q, y=i, dy=di)
  cleaned, dropped = drop_points_without_uncertainty(raw)
  assert len(dropped) == 3
  assert len(cleaned.x) == 7

  rebuilt = deserialize_data(serialize_data(cleaned))
  assert np.allclose(rebuilt.x, cleaned.x)
  assert np.allclose(rebuilt.y, cleaned.y)
  assert np.allclose(rebuilt.dy, cleaned.dy)


def test_load_example_and_describe_features() -> None:
  data, meta = load_example("sphere")
  assert meta["kind"] == "example"
  info = inspect_data(data)
  assert info["points_active"] > 50
  assert info["has_intensity_errors"] is True
  features = describe_features(data)
  assert "hints" in features
  assert features["guinier"] is not None
  assert features["guinier"]["rg_angstrom"] > 0

  # Plateau + intermediate-Q slope near -1.7 (ribbon/fibril) should NOT suggest spheres
  q = np.geomspace(0.004, 0.5, 80)
  ribbon_i = 15.0 / (1.0 + (q * 45.0) ** 2) ** 0.85 + 0.08
  ribbon_features = describe_features(Data1D(x=q, y=ribbon_i, dy=0.03 * ribbon_i))
  assert ribbon_features["low_q_log_slope"] > -0.3
  assert -2.5 < ribbon_features["decay_log_slope"] < -0.7
  joined = " ".join(ribbon_features["hints"])
  assert "parallelepiped" in joined
  assert "elliptical_cylinder" in joined
  assert baseline_models(ribbon_features) == ["cylinder", "elliptical_cylinder"]


def test_residual_diagnostics_and_verdict() -> None:
  q = np.geomspace(0.01, 0.2, 60)
  rng = np.random.default_rng(42)
  theory = 1.0 / (1.0 + (q * 30.0) ** 2)
  di = 0.02 * theory
  obs = theory + rng.normal(0.0, di)
  res = residual_diagnostics(q, obs, theory, di)
  assert abs(res["runs_z"]) < 3.0

  diag = assess_fit(
    {"reduced_chisq": 1.05, "converged": True, "parameters": {}},
    res,
    has_uncertainties=True,
  )
  assert diag["verdict"] == "good"

  # Systematic residuals downgrade verdict
  sys_obs = theory + np.where(q < 0.04, 3.0 * di, -3.0 * di)
  sys_res = residual_diagnostics(q, sys_obs, theory, di)
  assert sys_res["runs_z"] < -3.0
  sys_diag = assess_fit(
    {"reduced_chisq": 1.2, "converged": True, "parameters": {}},
    sys_res,
    has_uncertainties=True,
  )
  assert sys_diag["verdict"] == "acceptable"


def test_ranking_rescaled_bic_and_parsing() -> None:
  # When best reduced_chisq > 2, variance rescaling activates so extra params pay a real penalty
  candidates = [
    {
      "model": "complex",
      "chisq": 495.0,
      "reduced_chisq": 5.1,
      "n_free": 7,
      "n_points": 100,
      "bic": 527.2,
    },
    {
      "model": "simple",
      "chisq": 500.0,
      "reduced_chisq": 5.0,
      "n_free": 3,
      "n_points": 100,
      "bic": 513.8,
    },
  ]
  rescaled = rank_candidates(candidates, calibrated=True)
  assert rescaled is True
  assert candidates[0]["model"] == "simple"
  assert "rescaled_bic" in candidates[0]

  assert parse_fixed_parameters("sld=0.4, sld_solvent=6.36") == {
    "sld": 0.4,
    "sld_solvent": 6.36,
  }
  with pytest.raises(AssessmentError):
    parse_fixed_parameters("not_a_pair")

  assert merge_fixed_parameters("radius=50, sld=0.8", sld=0.4, sld_solvent=6.36) == {
    "sld": 0.8,
    "sld_solvent": 6.36,
    "radius": 50.0,
  }

  assert parse_init_parameters("radius=40, length=250") == {
    "radius": 40.0,
    "length": 250.0,
  }
  assert parse_parameter_bounds("radius=20:80, sld=-1.0:6.5") == {
    "radius": (20.0, 80.0),
    "sld": (-1.0, 6.5),
  }
  with pytest.raises(AssessmentError):
    parse_parameter_bounds("radius=80:20")
  with pytest.raises(AssessmentError):
    parse_parameter_bounds("radius=50")

  validate_parameter_constraints(
    {"sld": 0.4}, {"radius": 40.0}, {"radius": (20.0, 80.0)}
  )
  with pytest.raises(AssessmentError):
    validate_parameter_constraints({"radius": 50.0}, {"radius": 40.0}, {})
  with pytest.raises(AssessmentError):
    validate_parameter_constraints({"radius": 50.0}, {}, {"radius": (20.0, 80.0)})
  with pytest.raises(AssessmentError):
    validate_parameter_constraints({}, {"radius": 100.0}, {"radius": (20.0, 80.0)})

  assert scale_limit("sphere") == 1.0
  assert split_models("sphere, cylinder@hardsphere") == [
    ("sphere", None),
    ("cylinder", "hardsphere"),
  ]


def test_plotting_fast_png_svg_and_plotly() -> None:
  data = _synthetic_sphere_data()
  theory = np.asarray(data.y, dtype=float)

  png = render_fit_bytes(data, theory, model="sphere", fmt="png")
  assert png[:8] == b"\x89PNG\r\n\x1a\n"
  assert len(png) < 150_000  # lightweight offline image

  img_html = fit_figure_html(
    data, theory, model="sphere", first=True, mode="image", cached_png=png
  )
  assert "data:image/png;base64," in img_html
  assert "plotly" not in img_html.lower()

  svg_html = fit_figure_html(data, theory, model="sphere", first=True, mode="svg")
  assert "data:image/svg+xml;base64," in svg_html

  cand_png = render_candidates_bytes(
    data, [("sphere", theory, True), ("cylinder", theory * 1.1, False)], fmt="png"
  )
  assert cand_png[:8] == b"\x89PNG\r\n\x1a\n"

  cdn_html = fit_figure_html(
    data, theory, model="sphere", first=True, mode="plotly-cdn"
  )
  assert "plotly" in cdn_html.lower()
  assert html_figures_mode("png") == "image"
  assert html_figures_mode("interactive") == "plotly"


def test_guess_sequential_datasets_with_different_lengths_do_not_collide() -> None:
  from sassess.guess import guess_status, suggest_models

  if not guess_status()["available"]:
    pytest.skip("Sassafras curve library not available")
  d1 = _synthetic_sphere_data(n=130, radius=45.0)
  d2 = _synthetic_sphere_data(n=120, radius=55.0)
  r1 = suggest_models(d1, top=4, starting_values=4)
  r2 = suggest_models(d2, top=4, starting_values=4)
  assert r1["points_used"] == 130
  assert r2["points_used"] == 120
  assert r2["suggestions"]
