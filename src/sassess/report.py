"""Self-contained HTML, Markdown, CSV, and IQuana artifact reporting."""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

from sassess.fitting import AnalysisState
from sassess.llm import RefinementOutcome
from sassess.notebook import build_notebook, safe_stem
from sassess.plotting import (
  candidates_figure_html,
  fit_figure_html,
  html_figures_mode,
  render_fit_bytes,
  render_series_bytes,
  series_figure_html,
)
from sassess.series import SeriesAnalysis

_CSS = """
:root {
  --fg: #1d232a;
  --muted: #59636e;
  --bg: #ffffff;
  --card: #f6f8fa;
  --border: #d0d7de;
  --accent: #0969da;
  --good: #1a7f37;
  --warn: #9a6700;
  --bad: #cf222e;
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  color: var(--fg);
  background: var(--bg);
  max-width: 980px;
  margin: 2rem auto;
  padding: 0 1.25rem 3rem;
  line-height: 1.55;
}
h1 { font-size: 1.65rem; margin: 0 0 0.25rem; }
h2 { font-size: 1.15rem; margin: 2rem 0 0.6rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }
.meta { color: var(--muted); font-size: 0.9rem; margin-bottom: 1.25rem; }
.cards { display: grid; grid-template-columns: minmax(0, 2.4fr) minmax(110px, 0.9fr) minmax(110px, 0.9fr) minmax(135px, 1fr); gap: 0.75rem; margin: 1rem 0 1.5rem; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 0.75rem 0.95rem; min-width: 0; }
.card .label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); white-space: nowrap; }
.card .val { font-size: 1.2rem; font-weight: 600; margin-top: 0.15rem; }
.card.model-card .val { font-size: 1.05rem; overflow-wrap: anywhere; }
.card.model-card .val code { padding: 0; background: transparent; font-size: 0.95em; }
.badge { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
.badge.good { background: #dafbe1; color: var(--good); }
.badge.acceptable { background: #fff8c5; color: var(--warn); }
.badge.poor { background: #ffebe9; color: var(--bad); }
.badge.uncalibrated { background: #eaeef2; color: var(--muted); }
table { width: 100%; border-collapse: collapse; margin: 0.75rem 0 1.25rem; font-size: 0.9rem; }
th, td { text-align: left; padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--border); }
th { background: var(--card); font-weight: 600; }
tr.best { background: #f0f7ff; font-weight: 600; }
.figure { max-width: 100%; height: auto; display: block; margin: 0.75rem auto; border: 1px solid var(--border); border-radius: 6px; }
.box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 0.9rem 1.1rem; margin: 0.75rem 0; }
.warn-box { background: #fff8c5; border: 1px solid #d4a72c; border-radius: 8px; padding: 0.75rem 1rem; margin: 0.75rem 0; }
code { background: var(--card); padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.88em; }
ul, ol { padding-left: 1.3rem; }
.box h3, .box h4, .box h5 { margin: 0.75rem 0 0.35rem; font-size: 1rem; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
""".strip()


def _esc(value: Any) -> str:
  return html.escape(str(value))


def _fmt(value: Any) -> str:
  if value is None:
    return "—"
  if isinstance(value, float):
    return f"{value:.4g}"
  return str(value)


def _badge(verdict: str | None) -> str:
  v = (verdict or "unknown").lower()
  cls = v if v in ("good", "acceptable", "poor", "uncalibrated") else "uncalibrated"
  return f'<span class="badge {cls}">{_esc(verdict or "—")}</span>'


_ORDERED_LIST_ITEM = re.compile(r"^\d+\.\s+(.*)$")
_HEADING_LINE = re.compile(r"^(#{1,4})\s+(.*)$")
_TABLE_SEP_LINE = re.compile(r"^\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$")


def _inline_markdown_to_html(text: str) -> str:
  """Escape HTML and format inline code, bold, and italic spans safely."""
  escaped = _esc(text)
  code_spans: list[str] = []

  def _stash_code(match: re.Match[str]) -> str:
    idx = len(code_spans)
    code_spans.append(f"<code>{match.group(1)}</code>")
    return f"\x00CODE{idx}\x00"

  escaped = re.sub(r"`([^`]+)`", _stash_code, escaped)
  escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
  escaped = re.sub(r"(?<!\*)\*([^\s*](?:.*?[^\s*])?)\*(?!\*)", r"<em>\1</em>", escaped)
  for idx, span in enumerate(code_spans):
    escaped = escaped.replace(f"\x00CODE{idx}\x00", span)
  return escaped


def _split_table_row(line: str) -> list[str]:
  stripped = line.strip()
  if stripped.startswith("|"):
    stripped = stripped[1:]
  if stripped.endswith("|"):
    stripped = stripped[:-1]
  return [cell.strip() for cell in stripped.split("|")]


def _prose_to_html(text: str) -> str:
  """Safe Markdown rendering for LLM prose (headings, lists, tables, inline code/bold/italic)."""
  lines = text.strip().splitlines()
  parts: list[str] = []
  list_tag: str | None = None

  def _close_list() -> None:
    nonlocal list_tag
    if list_tag is not None:
      parts.append(f"</{list_tag}>")
      list_tag = None

  idx = 0
  while idx < len(lines):
    stripped = lines[idx].strip()
    if not stripped:
      _close_list()
      idx += 1
      continue

    if (
      "|" in stripped
      and idx + 1 < len(lines)
      and _TABLE_SEP_LINE.match(lines[idx + 1].strip())
    ):
      _close_list()
      headers = _split_table_row(stripped)
      idx += 2
      body_rows: list[list[str]] = []
      while idx < len(lines) and "|" in lines[idx].strip() and lines[idx].strip():
        body_rows.append(_split_table_row(lines[idx]))
        idx += 1
      head_html = "".join(
        f"<th>{_inline_markdown_to_html(cell)}</th>" for cell in headers
      )
      rows_html = []
      for row in body_rows:
        cells = row[: len(headers)] + [""] * max(0, len(headers) - len(row))
        rows_html.append(
          "<tr>"
          + "".join(f"<td>{_inline_markdown_to_html(cell)}</td>" for cell in cells)
          + "</tr>"
        )
      parts.append(
        f"<table><thead><tr>{head_html}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
      )
      continue

    heading = _HEADING_LINE.match(stripped)
    if heading:
      _close_list()
      level = min(len(heading.group(1)) + 2, 5)
      parts.append(f"<h{level}>{_inline_markdown_to_html(heading.group(2))}</h{level}>")
      idx += 1
      continue

    if stripped.startswith(("- ", "* ")):
      if list_tag != "ul":
        _close_list()
        parts.append("<ul>")
        list_tag = "ul"
      parts.append(f"<li>{_inline_markdown_to_html(stripped[2:].strip())}</li>")
      idx += 1
      continue

    ordered = _ORDERED_LIST_ITEM.match(stripped)
    if ordered:
      if list_tag != "ol":
        _close_list()
        parts.append("<ol>")
        list_tag = "ol"
      parts.append(f"<li>{_inline_markdown_to_html(ordered.group(1).strip())}</li>")
      idx += 1
      continue

    _close_list()
    parts.append(f"<p>{_inline_markdown_to_html(stripped)}</p>")
    idx += 1

  _close_list()
  return "\n".join(parts)


def _active_procedure_notes(state: AnalysisState) -> list[str]:
  if not state.current_expression:
    return []
  active = next(
    (c for c in state.candidates if c.get("model") == state.current_expression),
    None,
  )
  return list((active or {}).get("procedure_notes") or [])


def write_single_report(
  state: AnalysisState,
  out_dir: Path,
  *,
  refinement: RefinementOutcome | None = None,
  sample: str = "",
  html_figures: str | None = None,
  llm_model: str | None = None,
  write_plot: bool = True,
) -> dict[str, Path]:
  """Write report.html, report.md, fit.png, analysis.json, and notebook to out_dir."""
  out_dir.mkdir(parents=True, exist_ok=True)
  files: dict[str, Path] = {}
  source_name = str(
    state.source.get("file_name") or state.source.get("name") or "dataset"
  )
  stem = safe_stem(source_name)
  mode = html_figures_mode(html_figures)

  # 1. Save IQuana analysis JSON (and guided snapshot only if LLM modified it)
  active_json = state.active_analysis_json()
  if active_json:
    analysis_path = out_dir / "analysis.json"
    analysis_path.write_text(active_json, encoding="utf-8")
    files["analysis"] = analysis_path
  if state.was_refined() and state.guided_analysis_json:
    guided_path = out_dir / "analysis_guided.json"
    guided_path.write_text(state.guided_analysis_json, encoding="utf-8")
    files["analysis_guided"] = guided_path

  # 2. Save ready-to-run IQuana notebook + companion CSV
  if active_json:
    analysis_dict = json.loads(active_json)
    fit = state.last_fit or {}
    stats = fit.get("statistics") or {}
    diag = fit.get("diagnostics") or {}
    built = build_notebook(
      analysis_dict,
      title=source_name,
      stem=stem,
      reduced_chisq=stats.get("reduced_chisq"),
      verdict=diag.get("verdict"),
      notes=state.notes,
    )
    nb_path = out_dir / f"{stem}_fit.ipynb"
    nb_path.write_text(json.dumps(built["notebook"], indent=2), encoding="utf-8")
    files["notebook"] = nb_path
    for extra_name, extra_text in (built.get("files") or {}).items():
      extra_path = out_dir / extra_name
      extra_path.write_text(extra_text, encoding="utf-8")
      files[extra_name] = extra_path

  # 3. Render fit PNG once and reuse in report.html when mode == "image"
  curve = state.active_curve()
  cached_png: bytes | None = None
  if curve is not None and state.current_expression:
    if write_plot or mode == "image":
      cached_png = render_fit_bytes(
        state.active_data(), curve, model=state.current_expression, fmt="png"
      )
    if write_plot and cached_png is not None:
      png_path = out_dir / "fit.png"
      png_path.write_bytes(cached_png)
      files["plot"] = png_path

  # 4. Save LLM transcript only when LLM actually ran
  if refinement and refinement.transcript:
    transcript_path = out_dir / "transcript.json"
    transcript_path.write_text(
      json.dumps(refinement.transcript, indent=2, ensure_ascii=False, default=str),
      encoding="utf-8",
    )
    files["transcript"] = transcript_path

  # 5. Build HTML report
  fit_fig_html = ""
  if curve is not None and state.current_expression:
    fit_fig_html = fit_figure_html(
      state.active_data(),
      curve,
      model=state.current_expression,
      first=True,
      mode=mode,
      cached_png=cached_png,
    )

  cand_fig_html = ""
  cand_curves: list[tuple[str, Any, bool]] = []
  for cand in state.candidates:
    name = cand.get("model")
    if name and name in state.candidate_curves:
      red = cand.get("reduced_chisq")
      label = f"{name} (χ²/dof={_fmt(red)})" if red is not None else str(name)
      cand_curves.append(
        (label, state.candidate_curves[name], name == state.current_expression)
      )
  if len(cand_curves) >= 2:
    cand_fig_html = candidates_figure_html(
      state.active_data(),
      cand_curves,
      first=not bool(fit_fig_html),
      mode=mode,
    )

  html_content = _render_single_html(
    state=state,
    source_name=source_name,
    sample=sample,
    refinement=refinement,
    llm_model=llm_model,
    fit_fig_html=fit_fig_html,
    cand_fig_html=cand_fig_html,
  )
  html_path = out_dir / "report.html"
  html_path.write_text(html_content, encoding="utf-8")
  files["report_html"] = html_path

  # 6. Build Markdown report
  md_content = _render_single_markdown(
    state=state,
    source_name=source_name,
    sample=sample,
    refinement=refinement,
    llm_model=llm_model,
  )
  md_path = out_dir / "report.md"
  md_path.write_text(md_content, encoding="utf-8")
  files["report_md"] = md_path

  return files


def _render_single_html(
  *,
  state: AnalysisState,
  source_name: str,
  sample: str,
  refinement: RefinementOutcome | None,
  llm_model: str | None,
  fit_fig_html: str,
  cand_fig_html: str,
) -> str:
  fit = state.last_fit or {}
  stats = fit.get("statistics") or {}
  diag = fit.get("diagnostics") or {}
  q_range = state.data_info.get("actual_q_range") or {}
  q_min_v, q_max_v = q_range.get("min"), q_range.get("max")
  q_text = (
    f"{q_min_v:.4g} – {q_max_v:.4g} Å⁻¹"
    if isinstance(q_min_v, (int, float)) and isinstance(q_max_v, (int, float))
    else "—"
  )

  sections: list[str] = [
    f"<h1>sassess report: {_esc(source_name)}</h1>",
    f"<div class=meta>{state.data_info.get('points_active', '—')} points · Q = {_esc(q_text)}"
    + (
      f" · LLM: <code>{_esc(llm_model)}</code>"
      if llm_model
      else " · Deterministic mode"
    )
    + "</div>",
  ]
  if sample.strip():
    sections.append(
      f"<div class=box><strong>Sample context:</strong> {_esc(sample)}</div>"
    )

  # KPI cards
  sections.append(
    "<div class=cards>"
    f"<div class='card model-card'><div class=label>Best Model</div><div class=val><code>{_esc(state.current_expression or '—')}</code></div></div>"
    f"<div class=card><div class=label>Reduced χ²</div><div class=val>{_esc(_fmt(stats.get('reduced_chisq')))}</div></div>"
    f"<div class=card><div class=label>Verdict</div><div class=val>{_badge(diag.get('verdict'))}</div></div>"
    f"<div class=card><div class=label>Free Params / Points</div><div class=val>{_esc(stats.get('n_free', '—'))} / {_esc(stats.get('n_points', '—'))}</div></div>"
    "</div>"
  )

  # Primary fit figure
  if fit_fig_html:
    sections.append("<h2>Fit &amp; Residuals</h2>")
    sections.append(fit_fig_html)

  # Fitted parameters table
  fitted = fit.get("fitted") or {}
  if fitted:
    rows = []
    for name, entry in fitted.items():
      flag = " (undetermined)" if entry.get("undetermined") else ""
      rows.append(
        f"<tr><td><code>{_esc(name)}</code></td>"
        f"<td>{_esc(_fmt(entry.get('value')))}</td>"
        f"<td>± {_esc(_fmt(entry.get('stderr')))}{flag}</td></tr>"
      )
    sections.append(
      "<h2>Fitted Parameters</h2>"
      "<table><thead><tr><th>Parameter</th><th>Value</th><th>Uncertainty</th></tr></thead>"
      f"<tbody>{''.join(rows)}</tbody></table>"
    )

  pd_table = fit.get("polydispersity") or {}
  if pd_table:
    rows = [
      f"<tr><td><code>{_esc(k)}</code></td><td>{_esc(_fmt(v.get('width')))}</td>"
      f"<td>{_esc(v.get('distribution'))}</td><td>{'fitted' if v.get('vary') else 'fixed'}</td></tr>"
      for k, v in pd_table.items()
    ]
    sections.append(
      "<h3>Polydispersity</h3>"
      "<table><thead><tr><th>Parameter</th><th>Relative Width</th><th>Distribution</th><th>State</th></tr></thead>"
      f"<tbody>{''.join(rows)}</tbody></table>"
    )

  # Diagnostics / issues & fitting procedure notes
  issues = list(diag.get("issues") or [])
  proc_notes = _active_procedure_notes(state)
  caveats = list(dict.fromkeys([*issues, *proc_notes]))
  if caveats:
    items = "".join(f"<li>{_esc(i)}</li>" for i in caveats)
    sections.append(f"<h2>Diagnostics &amp; Caveats</h2><ul>{items}</ul>")

  # LLM interpretation (right before Models Compared)
  if refinement and refinement.interpretation:
    sections.append("<h2>Interpretation</h2>")
    sections.append(f"<div class=box>{_prose_to_html(refinement.interpretation)}</div>")
    if refinement.number_warnings:
      items = "".join(f"<li>{_esc(w)}</li>" for w in refinement.number_warnings)
      sections.append(
        f"<div class=warn-box><strong>Number check:</strong> The prose may disagree with the fitted table:<ul>{items}</ul></div>"
      )
  if refinement and refinement.note:
    sections.append(f"<div class=warn-box>{_esc(refinement.note)}</div>")

  # Candidate comparison table + figure
  if state.candidates:
    sections.append("<h2>Models Compared</h2>")
    if cand_fig_html:
      sections.append(cand_fig_html)
    score_col = "Rescaled BIC" if state.rescaled_bic else "BIC"
    rows = []
    for cand in state.candidates:
      is_best = cand.get("model") == state.current_expression
      tr_cls = ' class="best"' if is_best else ""
      if "error" in cand:
        rows.append(
          f"<tr{tr_cls}><td>{cand.get('rank', '—')}</td><td><code>{_esc(cand.get('model'))}</code></td>"
          f"<td colspan=4>{_esc(cand['error'])}</td></tr>"
        )
      else:
        score = cand.get("rescaled_bic") if state.rescaled_bic else cand.get("bic")
        close = " · close" if cand.get("close_to_best") else ""
        rows.append(
          f"<tr{tr_cls}><td>{cand.get('rank', '—')}</td>"
          f"<td><code>{_esc(cand.get('model'))}</code>{close}</td>"
          f"<td>{_esc(_fmt(cand.get('reduced_chisq')))}</td>"
          f"<td>{_esc(_fmt(score))}</td>"
          f"<td>{_badge(cand.get('verdict'))}</td>"
          f"<td>{_esc(cand.get('origin', ''))}</td></tr>"
        )
    sections.append(
      f"<table><thead><tr><th>#</th><th>Model</th><th>χ²/dof</th><th>{score_col}</th><th>Verdict</th><th>Origin</th></tr></thead>"
      f"<tbody>{''.join(rows)}</tbody></table>"
    )

  if state.notes:
    items = "".join(f"<li>{_esc(n)}</li>" for n in state.notes[:10])
    sections.append(f"<h2>Notes</h2><ul>{items}</ul>")

  return (
    "<!doctype html><html lang=en><head><meta charset=utf-8>"
    f"<meta name=viewport content='width=device-width,initial-scale=1'>"
    f"<title>sassess report: {_esc(source_name)}</title>"
    f"<style>{_CSS}</style></head><body>" + "\n".join(sections) + "</body></html>"
  )


def _render_single_markdown(
  *,
  state: AnalysisState,
  source_name: str,
  sample: str,
  refinement: RefinementOutcome | None,
  llm_model: str | None,
) -> str:
  fit = state.last_fit or {}
  stats = fit.get("statistics") or {}
  diag = fit.get("diagnostics") or {}
  lines = [
    f"# sassess report: {source_name}",
    "",
    f"- **Best model:** `{state.current_expression or 'none'}`",
    f"- **Reduced χ²:** {_fmt(stats.get('reduced_chisq'))} ({diag.get('verdict', '—')})",
    f"- **Points / free parameters:** {stats.get('n_points', '—')} / {stats.get('n_free', '—')}",
  ]
  if llm_model:
    lines.append(
      f"- **LLM refinement:** `{llm_model}` ({refinement.steps if refinement else 0} turn(s))"
    )
  if sample.strip():
    lines.append(f"- **Sample context:** {sample.strip()}")
  lines.append("")

  fitted = fit.get("fitted") or {}
  if fitted:
    lines.extend(
      [
        "## Fitted Parameters",
        "",
        "| Parameter | Value | Uncertainty |",
        "|---|---:|---:|",
      ]
    )
    for name, entry in fitted.items():
      flag = " (undetermined)" if entry.get("undetermined") else ""
      lines.append(
        f"| `{name}` | {_fmt(entry.get('value'))} | ± {_fmt(entry.get('stderr'))}{flag} |"
      )
    lines.append("")

  pd_table = fit.get("polydispersity") or {}
  if pd_table:
    lines.extend(
      [
        "### Polydispersity",
        "",
        "| Parameter | Relative Width | Distribution | State |",
        "|---|---:|---|---|",
      ]
    )
    for name, entry in pd_table.items():
      state_label = "fitted" if entry.get("vary") else "fixed"
      lines.append(
        f"| `{name}` | {_fmt(entry.get('width'))} | {entry.get('distribution') or '—'} | {state_label} |"
      )
    lines.append("")

  caveats = list(
    dict.fromkeys([*(diag.get("issues") or []), *_active_procedure_notes(state)])
  )
  if caveats:
    lines.append("## Diagnostics & Caveats")
    lines.append("")
    for issue in caveats:
      lines.append(f"- {issue}")
    lines.append("")

  if refinement and refinement.interpretation:
    lines.extend(["## Interpretation", "", refinement.interpretation.strip(), ""])
    if refinement.number_warnings:
      lines.append(
        "> **Number check warning:** " + "; ".join(refinement.number_warnings)
      )
      lines.append("")
  if refinement and refinement.note:
    lines.append(f"> **Note:** {refinement.note}")
    lines.append("")

  if state.candidates:
    score_col = "Rescaled BIC" if state.rescaled_bic else "BIC"
    lines.extend(
      [
        "## Models Compared",
        "",
        f"| Rank | Model | χ²/dof | {score_col} | Verdict |",
        "|---:|---|---:|---:|---|",
      ]
    )
    for cand in state.candidates:
      if "error" in cand:
        lines.append(
          f"| {cand.get('rank')} | `{cand.get('model')}` | — | — | {cand['error']} |"
        )
      else:
        score = cand.get("rescaled_bic") if state.rescaled_bic else cand.get("bic")
        close = " (close)" if cand.get("close_to_best") else ""
        lines.append(
          f"| {cand.get('rank')} | `{cand.get('model')}`{close} | {_fmt(cand.get('reduced_chisq'))} | {_fmt(score)} | {cand.get('verdict')} |"
        )
    lines.append("")

  if state.notes:
    lines.append("## Notes")
    lines.append("")
    for note_item in state.notes[:10]:
      lines.append(f"- {note_item}")
    lines.append("")
  return "\n".join(lines)


def write_series_report(
  series: SeriesAnalysis,
  out_dir: Path,
  *,
  refinement: RefinementOutcome | None = None,
  sample: str = "",
  html_figures: str | None = None,
  llm_model: str | None = None,
  write_plot: bool = True,
) -> dict[str, Path]:
  """Write report.html, report.md, fit.png, and series.json for a joint series fit."""
  out_dir.mkdir(parents=True, exist_ok=True)
  files: dict[str, Path] = {}
  mode = html_figures_mode(html_figures)
  summary = series.to_dict()

  json_path = out_dir / "series.json"
  json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
  files["series_json"] = json_path

  if refinement and refinement.transcript:
    transcript_path = out_dir / "transcript.json"
    transcript_path.write_text(
      json.dumps(refinement.transcript, indent=2, ensure_ascii=False, default=str),
      encoding="utf-8",
    )
    files["transcript"] = transcript_path

  cached_png: bytes | None = None
  fig_html = ""
  if series.best_curves and len(series.best_curves) == len(series.datasets):
    triples = list(zip(series.labels, series.datasets, series.best_curves, strict=True))
    if write_plot or mode == "image":
      cached_png = render_series_bytes(triples, fmt="png")
    if write_plot and cached_png is not None:
      png_path = out_dir / "fit.png"
      png_path.write_bytes(cached_png)
      files["plot"] = png_path
    fig_html = series_figure_html(triples, first=True, mode=mode, cached_png=cached_png)

  winner = summary.get("best_fit") or {}
  sections = [
    f"<h1>sassess series report ({len(series.files)} curves)</h1>",
    f"<div class=meta>Reference curve: <code>{_esc(series.reference_label)}</code>"
    + (f" · LLM: <code>{_esc(llm_model)}</code>" if llm_model else "")
    + "</div>",
  ]
  if sample.strip():
    sections.append(
      f"<div class=box><strong>Sample context:</strong> {_esc(sample)}</div>"
    )

  sections.append(
    "<div class=cards>"
    f"<div class='card model-card'><div class=label>Best Joint Model</div><div class=val><code>{_esc(series.best_model or '—')}</code></div></div>"
    f"<div class=card><div class=label>Joint χ²/dof</div><div class=val>{_esc(_fmt(winner.get('reduced_chisq')))}</div></div>"
    f"<div class=card><div class=label>Verdict</div><div class=val>{_badge(winner.get('verdict'))}</div></div>"
    f"<div class=card><div class=label>Curves</div><div class=val>{len(series.files)}</div></div>"
    "</div>"
  )

  if fig_html:
    sections.append("<h2>Simultaneous Fit</h2>")
    sections.append(fig_html)

  shared = winner.get("shared") or {}
  if shared:
    rows = [
      f"<tr><td><code>{_esc(k)}</code></td><td>{_esc(_fmt(v.get('value')))}</td><td>± {_esc(_fmt(v.get('stderr')))}</td></tr>"
      for k, v in shared.items()
    ]
    sections.append(
      "<h2>Shared Parameters</h2>"
      "<table><thead><tr><th>Parameter</th><th>Value</th><th>Uncertainty</th></tr></thead>"
      f"<tbody>{''.join(rows)}</tbody></table>"
    )

  ds_rows = winner.get("datasets") or []
  if ds_rows:
    rows = [
      f"<tr><td>{_esc(r['label'])}</td><td>{r['points']}</td><td>{_esc(_fmt(r.get('reduced_chisq')))}</td>"
      f"<td>{_esc(_fmt(r.get('scale')))}</td><td>{_esc(_fmt(r.get('background')))}</td></tr>"
      for r in ds_rows
    ]
    sections.append(
      "<h2>Per-Curve Summary</h2>"
      "<table><thead><tr><th>Curve</th><th>Points</th><th>χ²/dof</th><th>Scale</th><th>Background</th></tr></thead>"
      f"<tbody>{''.join(rows)}</tbody></table>"
    )

  if refinement and refinement.interpretation:
    sections.append("<h2>Interpretation</h2>")
    sections.append(f"<div class=box>{_prose_to_html(refinement.interpretation)}</div>")
  if refinement and refinement.note:
    sections.append(f"<div class=warn-box>{_esc(refinement.note)}</div>")

  score_col = "Rescaled BIC" if series.rescaled_bic else "BIC"
  cand_rows = []
  for cand in series.candidates:
    is_best = cand.get("model") == series.best_model
    cls = ' class="best"' if is_best else ""
    if "error" in cand:
      cand_rows.append(
        f"<tr{cls}><td>{cand.get('rank')}</td><td><code>{_esc(cand.get('model'))}</code></td>"
        f"<td colspan=3>{_esc(cand['error'])}</td></tr>"
      )
    else:
      score = cand.get("rescaled_bic") if series.rescaled_bic else cand.get("bic")
      close = " · close" if cand.get("close_to_best") else ""
      cand_rows.append(
        f"<tr{cls}><td>{cand.get('rank')}</td><td><code>{_esc(cand.get('model'))}</code>{close}</td>"
        f"<td>{_esc(_fmt(cand.get('reduced_chisq')))}</td>"
        f"<td>{_esc(_fmt(score))}</td><td>{_badge(cand.get('verdict'))}</td></tr>"
      )
  sections.append(
    "<h2>Models Compared</h2>"
    f"<table><thead><tr><th>#</th><th>Model</th><th>Joint χ²/dof</th><th>{score_col}</th><th>Verdict</th></tr></thead>"
    f"<tbody>{''.join(cand_rows)}</tbody></table>"
  )

  if series.notes:
    items = "".join(f"<li>{_esc(n)}</li>" for n in series.notes[:10])
    sections.append(f"<h2>Notes</h2><ul>{items}</ul>")

  html_path = out_dir / "report.html"
  html_path.write_text(
    "<!doctype html><html lang=en><head><meta charset=utf-8>"
    "<meta name=viewport content='width=device-width,initial-scale=1'>"
    "<title>sassess series report</title>"
    f"<style>{_CSS}</style></head><body>{''.join(sections)}</body></html>",
    encoding="utf-8",
  )
  files["report_html"] = html_path

  md_lines = [
    f"# sassess series report ({len(series.files)} curves)",
    "",
    f"- **Reference curve:** `{series.reference_label}`",
    f"- **Best joint model:** `{series.best_model or 'none'}`",
    f"- **Joint χ²/dof:** {_fmt(winner.get('reduced_chisq'))} ({winner.get('verdict', '—')})",
  ]
  if llm_model:
    md_lines.append(f"- **LLM interpretation:** `{llm_model}`")
  if sample.strip():
    md_lines.append(f"- **Sample context:** {sample.strip()}")
  md_lines.append("")

  if shared:
    md_lines.extend(
      [
        "## Shared Parameters",
        "",
        "| Parameter | Value | Uncertainty |",
        "|---|---:|---:|",
      ]
    )
    for k, v in shared.items():
      md_lines.append(f"| `{k}` | {_fmt(v.get('value'))} | ± {_fmt(v.get('stderr'))} |")
    md_lines.append("")

  if ds_rows:
    md_lines.extend(
      [
        "## Per-Curve Summary",
        "",
        "| Curve | Points | χ²/dof | Scale | Background |",
        "|---|---:|---:|---:|---:|",
      ]
    )
    for r in ds_rows:
      md_lines.append(
        f"| {r['label']} | {r['points']} | {_fmt(r.get('reduced_chisq'))} | "
        f"{_fmt(r.get('scale'))} | {_fmt(r.get('background'))} |"
      )
    md_lines.append("")

  if refinement and refinement.interpretation:
    md_lines.extend(["## Interpretation", "", refinement.interpretation.strip(), ""])
  if refinement and refinement.note:
    md_lines.extend([f"> **Note:** {refinement.note}", ""])

  if series.candidates:
    md_lines.extend(
      [
        "## Models Compared",
        "",
        f"| Rank | Model | Joint χ²/dof | {score_col} | Verdict |",
        "|---:|---|---:|---:|---|",
      ]
    )
    for cand in series.candidates:
      if "error" in cand:
        md_lines.append(
          f"| {cand.get('rank')} | `{cand.get('model')}` | — | — | {cand['error']} |"
        )
      else:
        score = cand.get("rescaled_bic") if series.rescaled_bic else cand.get("bic")
        close = " (close)" if cand.get("close_to_best") else ""
        md_lines.append(
          f"| {cand.get('rank')} | `{cand.get('model')}`{close} | {_fmt(cand.get('reduced_chisq'))} | {_fmt(score)} | {cand.get('verdict')} |"
        )
    md_lines.append("")

  if series.notes:
    md_lines.append("## Notes")
    md_lines.append("")
    for note_item in series.notes[:10]:
      md_lines.append(f"- {note_item}")
    md_lines.append("")

  md_path = out_dir / "report.md"
  md_path.write_text("\n".join(md_lines), encoding="utf-8")
  files["report_md"] = md_path
  return files


def write_batch_summary(
  rows: list[dict[str, Any]],
  out_dir: Path,
) -> dict[str, Path]:
  """Write batch overview index.html and summary.csv."""
  out_dir.mkdir(parents=True, exist_ok=True)
  csv_path = out_dir / "summary.csv"
  fieldnames = [
    "sample",
    "model",
    "reduced_chisq",
    "bic",
    "verdict",
    "key_parameters",
    "status",
    "error",
    "report",
  ]
  with csv_path.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
      writer.writerow({k: row.get(k, "") for k in fieldnames})

  html_rows: list[str] = []
  for row in rows:
    report_rel = row.get("report") or ""
    link = (
      f'<a href="{_esc(report_rel)}">{_esc(row["sample"])}</a>'
      if report_rel
      else _esc(row["sample"])
    )
    if row.get("status") != "ok":
      html_rows.append(
        f"<tr><td>{link}</td><td colspan=4>{_esc(row.get('error') or row.get('status'))}</td></tr>"
      )
    else:
      html_rows.append(
        f"<tr><td>{link}</td>"
        f"<td><code>{_esc(row.get('model') or '—')}</code></td>"
        f"<td>{_esc(_fmt(row.get('reduced_chisq')))}</td>"
        f"<td>{_badge(row.get('verdict'))}</td>"
        f"<td>{_esc(row.get('key_parameters') or '')}</td></tr>"
      )

  index_path = out_dir / "index.html"
  index_path.write_text(
    "<!doctype html><html lang=en><head><meta charset=utf-8>"
    "<meta name=viewport content='width=device-width,initial-scale=1'>"
    "<title>sassess Batch Summary</title>"
    f"<style>{_CSS}</style></head><body>"
    f"<h1>sassess Batch Summary ({len(rows)} samples)</h1>"
    "<table><thead><tr><th>Sample</th><th>Best Model</th><th>χ²/dof</th><th>Verdict</th><th>Key Parameters</th></tr></thead>"
    f"<tbody>{''.join(html_rows)}</tbody></table>"
    "<div class=meta>Machine-readable table saved to <code>summary.csv</code>.</div>"
    "</body></html>",
    encoding="utf-8",
  )
  return {"index_html": index_path, "summary_csv": csv_path}
