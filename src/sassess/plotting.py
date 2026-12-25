"""Fast matplotlib plotting for offline reports, plus optional Plotly interactive mode."""

from __future__ import annotations

import base64
import html
import io
import os
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sassess.data import active_arrays  # noqa: E402

_PALETTE = [
  "#1f77b4",
  "#d62728",
  "#2ca02c",
  "#ff7f0e",
  "#9467bd",
  "#17becf",
]


def html_figures_mode(override: str | None = None) -> str:
  """Return how figures are embedded in report.html."""
  raw = override or os.environ.get("SASSESS_HTML_FIGURES") or "image"
  aliases = {
    "image": "image",
    "png": "image",
    "svg": "svg",
    "plotly": "plotly",
    "interactive": "plotly",
    "plotly-cdn": "plotly-cdn",
    "cdn": "plotly-cdn",
  }
  return aliases.get(raw.strip().lower(), "image")


def _encode_figure(fig: Any, fmt: str) -> bytes:
  buf = io.BytesIO()
  fig.savefig(buf, format=fmt, dpi=160, bbox_inches="tight", facecolor="white")
  plt.close(fig)
  return buf.getvalue()


def _img_tag(payload: bytes, fmt: str, alt: str) -> str:
  mime = "image/svg+xml" if fmt == "svg" else "image/png"
  encoded = base64.b64encode(payload).decode("ascii")
  return (
    f'<img class=figure src="data:{mime};base64,{encoded}" alt="{html.escape(alt)}">'
  )


def render_fit_bytes(
  data: Any,
  theory: np.ndarray,
  *,
  model: str,
  fmt: str = "png",
) -> bytes:
  """Render a 2-panel (I(Q) + residuals) matplotlib figure to PNG or SVG bytes."""
  arrays = active_arrays(data)
  q, intensity = arrays["q"], arrays["i"]
  di = arrays.get("di")
  theory = np.asarray(theory, dtype=float)
  if theory.shape == arrays["index"].shape:
    theory = theory[arrays["index"]]
  if theory.shape != q.shape:
    theory = np.full(q.shape, np.nan, dtype=float)
  order = np.argsort(q)
  q, intensity, theory = q[order], intensity[order], theory[order]
  di_ord = di[order] if di is not None else None

  fig, (ax_top, ax_bot) = plt.subplots(
    2,
    1,
    figsize=(8.4, 5.4),
    sharex=True,
    gridspec_kw={"height_ratios": [3.0, 1.15], "hspace": 0.08},
  )
  pos = intensity > 0
  if di_ord is not None:
    ax_top.errorbar(
      q[pos],
      intensity[pos],
      yerr=di_ord[pos],
      fmt="o",
      ms=3.5,
      color="#4d4d4d",
      ecolor="#999999",
      elinewidth=0.8,
      capsize=0,
      label="Data",
      zorder=2,
    )
  else:
    ax_top.plot(
      q[pos], intensity[pos], "o", ms=3.5, color="#4d4d4d", label="Data", zorder=2
    )
  valid_t = np.isfinite(theory) & (theory > 0)
  ax_top.plot(
    q[valid_t],
    theory[valid_t],
    "-",
    lw=2.0,
    color=_PALETTE[0],
    label=model,
    zorder=3,
  )
  ax_top.set_xscale("log")
  ax_top.set_yscale("log")
  ax_top.set_ylabel("I(Q) (cm⁻¹)")
  ax_top.grid(True, which="major", ls=":", alpha=0.45)
  ax_top.legend(frameon=False, loc="best")

  if di_ord is not None:
    resid = (intensity - theory) / np.where(di_ord > 0, di_ord, np.nan)
    ylabel = "(I − fit) / dI"
  else:
    resid = (intensity - theory) / np.maximum(np.abs(theory), 1e-30)
    ylabel = "(I − fit) / fit"
  finite_r = np.isfinite(resid)
  ax_bot.axhline(0.0, color="#666666", lw=0.9, ls="--")
  ax_bot.plot(q[finite_r], resid[finite_r], "o", ms=3.0, color=_PALETTE[0], alpha=0.85)
  ax_bot.set_xlabel("Q (Å⁻¹)")
  ax_bot.set_ylabel(ylabel)
  ax_bot.grid(True, which="major", ls=":", alpha=0.45)
  return _encode_figure(fig, fmt)


def render_candidates_bytes(
  data: Any,
  curves: list[tuple[str, np.ndarray, bool]],
  *,
  fmt: str = "png",
) -> bytes:
  """Render an overlay of all fitted candidate models against the data."""
  arrays = active_arrays(data)
  q, intensity = arrays["q"], arrays["i"]
  di = arrays.get("di")
  order = np.argsort(q)
  q, intensity = q[order], intensity[order]
  di_ord = di[order] if di is not None else None

  fig, ax = plt.subplots(figsize=(8.4, 4.4))
  pos = intensity > 0
  if di_ord is not None:
    ax.errorbar(
      q[pos],
      intensity[pos],
      yerr=di_ord[pos],
      fmt="o",
      ms=3.2,
      color="#7a7a7a",
      ecolor="#bbbbbb",
      elinewidth=0.7,
      capsize=0,
      label="Data",
      zorder=1,
    )
  else:
    ax.plot(
      q[pos], intensity[pos], "o", ms=3.2, color="#7a7a7a", label="Data", zorder=1
    )

  for idx, (label, theory, is_best) in enumerate(curves[:6]):
    arr = theory[arrays["index"]] if theory.shape == arrays["index"].shape else theory
    if arr.shape != q.shape:
      continue
    arr = arr[order]
    valid = np.isfinite(arr) & (arr > 0)
    ax.plot(
      q[valid],
      arr[valid],
      "-",
      lw=2.1 if is_best else 1.25,
      color=_PALETTE[idx % len(_PALETTE)],
      label=label,
      zorder=3 if is_best else 2,
    )
  ax.set_xscale("log")
  ax.set_yscale("log")
  ax.set_xlabel("Q (Å⁻¹)")
  ax.set_ylabel("I(Q) (cm⁻¹)")
  ax.grid(True, which="major", ls=":", alpha=0.45)
  ax.legend(frameon=False, fontsize=8.5, loc="best")
  return _encode_figure(fig, fmt)


def render_series_bytes(
  datasets: list[tuple[str, Any, np.ndarray]],
  *,
  fmt: str = "png",
) -> bytes:
  """Render a stacked-offset joint series plot of curves and their simultaneous fits."""
  fig, ax = plt.subplots(figsize=(8.6, 5.2))
  for idx, (label, data, theory) in enumerate(datasets):
    arrays = active_arrays(data)
    q, intensity = arrays["q"], arrays["i"]
    di = arrays.get("di")
    theory_arr = np.asarray(theory, dtype=float)
    arr = (
      theory_arr[arrays["index"]]
      if theory_arr.shape == arrays["index"].shape
      else theory_arr
    )
    if arr.shape != q.shape:
      arr = np.full(q.shape, np.nan, dtype=float)
    order = np.argsort(q)
    q, intensity, arr = q[order], intensity[order], arr[order]
    di_ord = di[order] if di is not None else None
    scale_shift = 10.0**idx
    color = _PALETTE[idx % len(_PALETTE)]
    pos = intensity > 0
    tag = f"{label}" + (f" (×10^{idx})" if idx else "")
    if di_ord is not None:
      ax.errorbar(
        q[pos],
        intensity[pos] * scale_shift,
        yerr=di_ord[pos] * scale_shift,
        fmt="o",
        ms=3.0,
        color=color,
        alpha=0.55,
        elinewidth=0.7,
        capsize=0,
      )
    else:
      ax.plot(
        q[pos], intensity[pos] * scale_shift, "o", ms=3.0, color=color, alpha=0.55
      )
    valid = np.isfinite(arr) & (arr > 0)
    ax.plot(q[valid], arr[valid] * scale_shift, "-", lw=1.9, color=color, label=tag)

  ax.set_xscale("log")
  ax.set_yscale("log")
  ax.set_xlabel("Q (Å⁻¹)")
  ax.set_ylabel("I(Q) (offset by powers of 10)")
  ax.grid(True, which="major", ls=":", alpha=0.45)
  ax.legend(frameon=False, fontsize=8.5, loc="best")
  return _encode_figure(fig, fmt)


def _plotly_fit_html(
  data: Any,
  theory: np.ndarray,
  *,
  model: str,
  first: bool,
  cdn: bool,
) -> str:
  import plotly.graph_objects as go
  from plotly.subplots import make_subplots

  arrays = active_arrays(data)
  q, intensity = arrays["q"], arrays["i"]
  di = arrays.get("di")
  theory = np.asarray(theory, dtype=float)
  if theory.shape == arrays["index"].shape:
    theory = theory[arrays["index"]]
  if theory.shape != q.shape:
    theory = np.full(q.shape, np.nan, dtype=float)
  order = np.argsort(q)
  q, intensity, theory = q[order], intensity[order], theory[order]
  di_ord = di[order] if di is not None else None

  fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06
  )
  pos = intensity > 0
  fig.add_trace(
    go.Scatter(
      x=q[pos],
      y=intensity[pos],
      error_y=(
        {"type": "data", "array": di_ord[pos], "width": 0, "thickness": 1}
        if di_ord is not None
        else None
      ),
      mode="markers",
      name="Data",
      marker={"size": 5, "color": "#555"},
    ),
    row=1,
    col=1,
  )
  valid_t = np.isfinite(theory) & (theory > 0)
  fig.add_trace(
    go.Scatter(
      x=q[valid_t],
      y=theory[valid_t],
      mode="lines",
      name=model,
      line={"width": 2, "color": _PALETTE[0]},
    ),
    row=1,
    col=1,
  )
  resid = (
    (intensity - theory) / np.where(di_ord > 0, di_ord, np.nan)
    if di_ord is not None
    else (intensity - theory) / np.maximum(np.abs(theory), 1e-30)
  )
  finite_r = np.isfinite(resid)
  fig.add_hline(
    y=0.0,
    line_dash="dash",
    line_color="#666666",
    line_width=1,
    row=2,  # type: ignore[arg-type]
    col=1,  # type: ignore[arg-type]
  )
  fig.add_trace(
    go.Scatter(
      x=q[finite_r],
      y=resid[finite_r],
      mode="markers",
      name="Residuals",
      marker={"size": 4, "color": _PALETTE[0]},
    ),
    row=2,
    col=1,
  )
  fig.update_xaxes(type="log", row=1, col=1)
  fig.update_xaxes(type="log", title="Q (Å⁻¹)", row=2, col=1)
  fig.update_yaxes(type="log", title="I(Q)", row=1, col=1)
  fig.update_yaxes(title="Residual", row=2, col=1)
  fig.update_layout(
    height=540, template="plotly_white", margin={"l": 60, "r": 20, "t": 25, "b": 45}
  )
  include_js: bool | str = ("cdn" if cdn else True) if first else False
  return fig.to_html(
    full_html=False,
    include_plotlyjs=include_js,
    config={"displaylogo": False, "responsive": True},
  )


def _plotly_candidates_html(
  data: Any,
  curves: list[tuple[str, np.ndarray, bool]],
  *,
  first: bool,
  cdn: bool,
) -> str:
  import plotly.graph_objects as go

  arrays = active_arrays(data)
  q, intensity = arrays["q"], arrays["i"]
  di = arrays.get("di")
  order = np.argsort(q)
  q, intensity = q[order], intensity[order]
  di_ord = di[order] if di is not None else None
  fig = go.Figure()
  pos = intensity > 0
  fig.add_trace(
    go.Scatter(
      x=q[pos],
      y=intensity[pos],
      error_y=(
        {"type": "data", "array": di_ord[pos], "width": 0, "thickness": 1}
        if di_ord is not None
        else None
      ),
      mode="markers",
      name="Data",
      marker={"size": 5, "color": "#7a7a7a"},
    )
  )
  for idx, (label, theory, is_best) in enumerate(curves[:6]):
    arr = theory[arrays["index"]] if theory.shape == arrays["index"].shape else theory
    if arr.shape != q.shape:
      continue
    arr_ord = arr[order]
    valid = np.isfinite(arr_ord) & (arr_ord > 0)
    fig.add_trace(
      go.Scatter(
        x=q[valid],
        y=arr_ord[valid],
        mode="lines",
        name=label,
        line={"width": 2.2 if is_best else 1.2, "color": _PALETTE[idx % len(_PALETTE)]},
      )
    )
  fig.update_xaxes(type="log", title="Q (Å⁻¹)")
  fig.update_yaxes(type="log", title="I(Q)")
  fig.update_layout(
    height=440,
    template="plotly_white",
    margin={"l": 60, "r": 20, "t": 25, "b": 50},
    legend={"orientation": "h", "y": -0.22},
  )
  include_js: bool | str = ("cdn" if cdn else True) if first else False
  return fig.to_html(
    full_html=False,
    include_plotlyjs=include_js,
    config={"displaylogo": False, "responsive": True},
  )


def _plotly_series_html(
  datasets: list[tuple[str, Any, np.ndarray]],
  *,
  first: bool,
  cdn: bool,
) -> str:
  import plotly.graph_objects as go

  fig = go.Figure()
  for idx, (label, data, theory) in enumerate(datasets):
    arrays = active_arrays(data)
    q, intensity = arrays["q"], arrays["i"]
    di = arrays.get("di")
    theory_arr = np.asarray(theory, dtype=float)
    arr = (
      theory_arr[arrays["index"]]
      if theory_arr.shape == arrays["index"].shape
      else theory_arr
    )
    if arr.shape != q.shape:
      arr = np.full(q.shape, np.nan, dtype=float)
    order = np.argsort(q)
    q_ord, i_ord, arr_ord = q[order], intensity[order], arr[order]
    di_ord = di[order] if di is not None else None
    shift = 10.0**idx
    color = _PALETTE[idx % len(_PALETTE)]
    tag = f"{label}" + (f" (×10^{idx})" if idx else "")
    pos = i_ord > 0
    fig.add_trace(
      go.Scatter(
        x=q_ord[pos],
        y=i_ord[pos] * shift,
        error_y=(
          {"type": "data", "array": di_ord[pos] * shift, "width": 0, "thickness": 1}
          if di_ord is not None
          else None
        ),
        mode="markers",
        name=f"{tag} data",
        marker={"size": 4, "color": color},
        showlegend=False,
      )
    )
    valid = np.isfinite(arr_ord) & (arr_ord > 0)
    fig.add_trace(
      go.Scatter(
        x=q_ord[valid],
        y=arr_ord[valid] * shift,
        mode="lines",
        name=tag,
        line={"width": 2, "color": color},
      )
    )
  fig.update_xaxes(type="log", title="Q (Å⁻¹)")
  fig.update_yaxes(type="log", title="I(Q) (offset by powers of 10)")
  fig.update_layout(
    height=500, template="plotly_white", margin={"l": 60, "r": 20, "t": 25, "b": 50}
  )
  include_js: bool | str = ("cdn" if cdn else True) if first else False
  return fig.to_html(
    full_html=False,
    include_plotlyjs=include_js,
    config={"displaylogo": False, "responsive": True},
  )


def fit_figure_html(
  data: Any,
  theory: np.ndarray,
  *,
  model: str,
  first: bool,
  mode: str | None = None,
  cached_png: bytes | None = None,
) -> str:
  """Return HTML for the primary fit + residuals figure."""
  resolved = html_figures_mode(mode)
  if resolved in ("plotly", "plotly-cdn"):
    try:
      return _plotly_fit_html(
        data, theory, model=model, first=first, cdn=(resolved == "plotly-cdn")
      )
    except ImportError:
      resolved = "image"
  fmt = "svg" if resolved == "svg" else "png"
  payload = (
    cached_png
    if (fmt == "png" and cached_png is not None)
    else render_fit_bytes(data, theory, model=model, fmt=fmt)
  )
  return _img_tag(payload, fmt, f"SAS fit and residuals ({model})")


def candidates_figure_html(
  data: Any,
  curves: list[tuple[str, np.ndarray, bool]],
  *,
  first: bool,
  mode: str | None = None,
) -> str:
  """Return HTML for the candidate comparison overlay."""
  resolved = html_figures_mode(mode)
  if resolved in ("plotly", "plotly-cdn"):
    try:
      return _plotly_candidates_html(
        data, curves, first=first, cdn=(resolved == "plotly-cdn")
      )
    except ImportError:
      resolved = "image"
  fmt = "svg" if resolved == "svg" else "png"
  payload = render_candidates_bytes(data, curves, fmt=fmt)
  return _img_tag(payload, fmt, "Models compared")


def series_figure_html(
  datasets: list[tuple[str, Any, np.ndarray]],
  *,
  first: bool = True,
  mode: str | None = None,
  cached_png: bytes | None = None,
) -> str:
  """Return HTML for a joint contrast/concentration series figure."""
  resolved = html_figures_mode(mode)
  if resolved in ("plotly", "plotly-cdn"):
    try:
      return _plotly_series_html(datasets, first=first, cdn=(resolved == "plotly-cdn"))
    except ImportError:
      resolved = "image"
  fmt = "svg" if resolved == "svg" else "png"
  payload = (
    cached_png
    if (fmt == "png" and cached_png is not None)
    else render_series_bytes(datasets, fmt=fmt)
  )
  return _img_tag(payload, fmt, "Joint SAS series fit")
