"""User-friendly CLI for automated 1D SAS assessment, batch runs, and joint series fits."""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sassess import __version__
from sassess.config import LLMConfig, resolve_default_option, resolve_llm_config
from sassess.data import AssessmentError
from sassess.fitting import AnalysisState, default_workers
from sassess.llm import RefinementOutcome, interpret_series, refine_fit
from sassess.notebook import safe_stem
from sassess.ranking import (
  merge_fixed_parameters,
  parse_init_parameters,
  parse_parameter_bounds,
  split_models,
  validate_parameter_constraints,
)
from sassess.report import (
  write_batch_summary,
  write_series_report,
  write_single_report,
)
from sassess.series import run_series_analysis


def _key_params_string(state: AnalysisState) -> str:
  fitted = (state.last_fit or {}).get("fitted") or {}
  parts: list[str] = []
  for name, entry in fitted.items():
    if name in ("scale", "background"):
      continue
    val = entry.get("value")
    if isinstance(val, (int, float)):
      parts.append(f"{name}={val:.4g}")
    if len(parts) >= 3:
      break
  return ", ".join(parts)


def _printer(quiet: bool):
  def emit(msg: str) -> None:
    if not quiet:
      print(msg, file=sys.stderr, flush=True)

  return emit


def _run_one(
  *,
  file_path: Path | None,
  example: str | None,
  out_dir: Path,
  llm_config: LLMConfig,
  sample: str,
  prompt: str,
  top: int,
  models: str | None,
  extra_models: str | None,
  fixed_parameters: str | None,
  sld: float | None,
  sld_solvent: float | None,
  init_parameters: str | None,
  parameter_bounds: str | None,
  q_min: float | None,
  q_max: float | None,
  html_figures: str | None,
  workers: int,
  executor: concurrent.futures.ProcessPoolExecutor | None,
  emit: Any,
) -> tuple[AnalysisState, RefinementOutcome, dict[str, Path]]:
  t0 = time.perf_counter()
  state = (
    AnalysisState.from_example(example)
    if example is not None
    else AnalysisState.from_file(file_path or "")
  )
  state.run_guided(
    max_candidates=top,
    models=models,
    extra_models=extra_models,
    fixed_parameters=fixed_parameters,
    sld=sld,
    sld_solvent=sld_solvent,
    init_parameters=init_parameters,
    parameter_bounds=parameter_bounds,
    q_min=q_min,
    q_max=q_max,
    workers=workers,
    executor=executor,
    on_progress=emit,
  )
  stats = (state.last_fit or {}).get("statistics") or {}
  verdict = ((state.last_fit or {}).get("diagnostics") or {}).get("verdict")
  emit(
    f"  Guided best: {state.current_expression or 'none'} "
    f"(χ²/dof={stats.get('reduced_chisq')}, verdict={verdict})"
  )

  refinement = RefinementOutcome()
  if llm_config.model:
    emit(f"  Refining & interpreting with {llm_config.model}…")
    refinement = refine_fit(
      state, llm_config, sample=sample, prompt=prompt, on_progress=emit
    )

  files = write_single_report(
    state,
    out_dir,
    refinement=refinement,
    sample=sample,
    html_figures=html_figures,
    llm_model=llm_config.model,
  )
  elapsed = time.perf_counter() - t0
  emit(f"  Done in {elapsed:.1f}s → {files['report_html']}")
  return state, refinement, files


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="sassess",
    description=(
      "Rapid automated 1D small-angle scattering assessment with optional local LLM refinement.\n\n"
      "Pass 1 file for single-curve analysis, 2+ files for batch analysis (producing\n"
      "index.html + summary.csv), or add --series for a joint simultaneous fit."
    ),
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  parser.add_argument(
    "files",
    nargs="*",
    type=Path,
    help="One or more 1D SAS data files (.csv, .dat, .txt, .xml, .h5).",
  )
  parser.add_argument(
    "--example",
    help="Run on a built-in example dataset (e.g. 'sphere', 'cylinder', 'core_shell').",
  )
  parser.add_argument(
    "--series",
    action="store_true",
    help="Fit all provided files simultaneously as a joint contrast/concentration series.",
  )
  parser.add_argument(
    "-o",
    "--out",
    type=Path,
    help="Output directory (defaults to ./sassess-out/<sample> or ./sassess-out/batch).",
  )
  parser.add_argument(
    "-s",
    "--sample",
    default="",
    help="Optional plain-language sample context for the LLM (omit for blind assessment).",
  )
  parser.add_argument(
    "--prompt",
    default="",
    help="Extra instructions appended to the LLM refinement/interpretation prompt.",
  )
  parser.add_argument(
    "--top",
    type=int,
    default=4,
    help="Number of curve-library candidates to fit (default: 4, max: 6).",
  )
  parser.add_argument(
    "--models",
    help=(
      "Comma-separated sasmodels to fit exclusively, skipping curve-library screening "
      "(e.g. 'sphere,cylinder@hardsphere')."
    ),
  )
  parser.add_argument(
    "--extra-models",
    help="Comma-separated extra sasmodels to add alongside curve-library candidates.",
  )
  parser.add_argument(
    "--sld",
    type=float,
    help="Fixed particle scattering length density in 10⁻⁶ Å⁻² (shorthand for --fixed sld=...).",
  )
  parser.add_argument(
    "--sld-solvent",
    type=float,
    help="Fixed solvent scattering length density in 10⁻⁶ Å⁻² (shorthand for --fixed sld_solvent=...).",
  )
  parser.add_argument(
    "--fixed",
    dest="fixed_parameters",
    help="Known fixed parameters (e.g. 'radius=50,sld_core=1.2,sld_shell=3.5,sld_solvent=6.36').",
  )
  parser.add_argument(
    "--init",
    dest="init_parameters",
    help="Starting guesses for free parameters (e.g. 'radius=40,length=300').",
  )
  parser.add_argument(
    "--bounds",
    dest="parameter_bounds",
    help="Search bounds for free parameters as name=min:max (e.g. 'radius=20:80,length=100:600').",
  )
  parser.add_argument(
    "--per-file",
    dest="per_file_parameters",
    help="Per-file fixed parameters for --series (e.g. 'sld_solvent=-0.56/2.9/6.36').",
  )
  parser.add_argument("--q-min", type=float, help="Lower Q cutoff (Å⁻¹).")
  parser.add_argument("--q-max", type=float, help="Upper Q cutoff (Å⁻¹).")

  llm_group = parser.add_argument_group("local LLM options")
  llm_group.add_argument(
    "-m",
    "--model",
    help="LLM model ID (auto-detected from LM Studio / Ollama if omitted).",
  )
  llm_group.add_argument(
    "--base-url",
    help="OpenAI-compatible API base URL (default: http://localhost:1234/v1).",
  )
  llm_group.add_argument("--api-key", help="API key (default: 'local').")
  llm_group.add_argument(
    "--no-llm",
    action="store_true",
    help="Skip LLM refinement and run purely deterministic fitting + reporting.",
  )
  llm_group.add_argument(
    "--max-steps",
    type=int,
    help="Maximum LLM refinement turns (default: 12).",
  )
  llm_group.add_argument(
    "--temperature",
    type=float,
    help="LLM sampling temperature (default: 0.0).",
  )
  llm_group.add_argument(
    "--timeout",
    type=float,
    help="LLM HTTP request timeout in seconds (default: 600).",
  )

  out_group = parser.add_argument_group("output & performance")
  out_group.add_argument(
    "--html-figures",
    choices=("image", "svg", "plotly", "plotly-cdn"),
    help="Figure embedding for report.html: 'image' (default, offline PNG), 'svg', 'plotly', or 'plotly-cdn'.",
  )
  out_group.add_argument(
    "--workers",
    type=int,
    help="Parallel worker processes for candidate fits (default: auto up to 4).",
  )
  out_group.add_argument(
    "--open",
    action="store_true",
    help="Open the generated HTML report in your default browser when finished.",
  )
  out_group.add_argument(
    "-q", "--quiet", action="store_true", help="Suppress progress messages."
  )
  out_group.add_argument(
    "--version", action="version", version=f"sassess {__version__}"
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  emit = _printer(args.quiet)

  if not args.files and not args.example:
    parser.error("Provide at least one data file or --example NAME.")
  if args.example and args.files:
    parser.error("Use either data files or --example, not both.")
  if args.series and len(args.files) < 2:
    parser.error("--series requires at least two data files.")
  if args.per_file_parameters and not args.series:
    parser.error("--per-file can only be used with --series.")
  if args.models and args.extra_models:
    parser.error("Use either --models or --extra-models, not both.")
  if args.top < 1:
    parser.error("--top must be at least 1.")
  if args.q_min is not None and args.q_min <= 0:
    parser.error("--q-min must be greater than 0.")
  if args.q_max is not None and args.q_max <= 0:
    parser.error("--q-max must be greater than 0.")
  if args.q_min is not None and args.q_max is not None and args.q_min >= args.q_max:
    parser.error("--q-min must be strictly less than --q-max.")

  try:
    raw_workers = (
      args.workers
      if args.workers is not None
      else resolve_default_option(
        "workers", None, env_var="SASSESS_WORKERS", default=default_workers()
      )
    )
    try:
      workers = max(1, int(raw_workers))
    except (TypeError, ValueError):
      raise AssessmentError(
        f"Invalid workers value: {raw_workers!r} (expected a positive integer)."
      ) from None
    html_figures = resolve_default_option(
      "html_figures", args.html_figures, env_var="SASSESS_HTML_FIGURES", default="image"
    )

    llm_config = resolve_llm_config(
      model=args.model,
      base_url=args.base_url,
      api_key=args.api_key,
      temperature=args.temperature,
      max_steps=args.max_steps,
      request_timeout=args.timeout,
      no_llm=args.no_llm,
    )
    if llm_config.detected_provider:
      emit(
        f"Detected {llm_config.detected_provider} at {llm_config.base_url} "
        f"(model: {llm_config.model})"
      )
    elif not args.no_llm and not llm_config.model:
      emit(
        "No local LLM server detected (LM Studio / Ollama); running deterministic "
        "assessment only. Pass --model or start LM Studio to enable LLM refinement."
      )

    # 1. Joint series fit
    if args.series:
      out_dir = args.out or (Path("sassess-out") / "series")
      emit(f"Running joint series analysis on {len(args.files)} files…")
      series = run_series_analysis(
        list(args.files),
        models=args.models,
        fixed_parameters=args.fixed_parameters,
        sld=args.sld,
        sld_solvent=args.sld_solvent,
        init_parameters=args.init_parameters,
        parameter_bounds=args.parameter_bounds,
        per_file_parameters=args.per_file_parameters,
        extra_models=args.extra_models,
        max_candidates=args.top,
        q_min=args.q_min,
        q_max=args.q_max,
        workers=workers,
        on_progress=emit,
      )
      refinement = RefinementOutcome()
      if llm_config.model:
        emit(f"Interpreting joint series fit with {llm_config.model}…")
        refinement = interpret_series(
          series.to_dict(), llm_config, sample=args.sample, prompt=args.prompt
        )
      files = write_series_report(
        series,
        out_dir,
        refinement=refinement,
        sample=args.sample,
        html_figures=html_figures,
        llm_model=llm_config.model,
      )
      emit(f"Series report ready → {files['report_html']}")
      if args.open:
        webbrowser.open(files["report_html"].resolve().as_uri())
      return 0

    # 2. Single file or built-in example
    if args.example or len(args.files) == 1:
      target = args.files[0] if args.files else None
      label = args.example if args.example else target.stem  # type: ignore[union-attr]
      out_dir = args.out or (Path("sassess-out") / safe_stem(label))
      emit(f"Assessing {label}…")
      _, _, files = _run_one(
        file_path=target,
        example=args.example,
        out_dir=out_dir,
        llm_config=llm_config,
        sample=args.sample,
        prompt=args.prompt,
        top=args.top,
        models=args.models,
        extra_models=args.extra_models,
        fixed_parameters=args.fixed_parameters,
        sld=args.sld,
        sld_solvent=args.sld_solvent,
        init_parameters=args.init_parameters,
        parameter_bounds=args.parameter_bounds,
        q_min=args.q_min,
        q_max=args.q_max,
        html_figures=html_figures,
        workers=workers,
        executor=None,
        emit=emit,
      )
      if args.open:
        webbrowser.open(files["report_html"].resolve().as_uri())
      return 0

    # 3. Native batch mode (2+ independent files): validate shared CLI constraints upfront
    fixed = merge_fixed_parameters(
      args.fixed_parameters, sld=args.sld, sld_solvent=args.sld_solvent
    )
    init = parse_init_parameters(args.init_parameters)
    bounds = parse_parameter_bounds(args.parameter_bounds)
    validate_parameter_constraints(fixed, init, bounds)
    split_models(args.models)
    split_models(args.extra_models)

    out_dir = args.out or (Path("sassess-out") / "batch")
    emit(f"Running batch assessment on {len(args.files)} files (workers={workers})…")
    rows: list[dict[str, Any]] = []
    used_stems: set[str] = set()
    pool: concurrent.futures.ProcessPoolExecutor | None = (
      concurrent.futures.ProcessPoolExecutor(max_workers=workers)
      if workers > 1
      else None
    )
    try:
      for idx, path in enumerate(args.files, start=1):
        base_stem = safe_stem(path.stem)
        stem = base_stem
        suffix = 2
        while stem in used_stems:
          stem = f"{base_stem}_{suffix}"
          suffix += 1
        used_stems.add(stem)
        sub_dir = out_dir / stem
        emit(f"\n[{idx}/{len(args.files)}] {path.name}")
        try:
          state, _, files = _run_one(
            file_path=path,
            example=None,
            out_dir=sub_dir,
            llm_config=llm_config,
            sample=args.sample,
            prompt=args.prompt,
            top=args.top,
            models=args.models,
            extra_models=args.extra_models,
            fixed_parameters=args.fixed_parameters,
            sld=args.sld,
            sld_solvent=args.sld_solvent,
            init_parameters=args.init_parameters,
            parameter_bounds=args.parameter_bounds,
            q_min=args.q_min,
            q_max=args.q_max,
            html_figures=html_figures,
            workers=workers,
            executor=pool,
            emit=emit,
          )
          stats = (state.last_fit or {}).get("statistics") or {}
          verdict = ((state.last_fit or {}).get("diagnostics") or {}).get("verdict")
          rows.append(
            {
              "sample": path.name,
              "model": state.current_expression or "",
              "reduced_chisq": stats.get("reduced_chisq"),
              "bic": stats.get("bic"),
              "verdict": verdict or "",
              "key_parameters": _key_params_string(state),
              "status": "ok",
              "error": "",
              "report": f"{stem}/report.html",
            }
          )
        except Exception as exc:
          emit(f"  ERROR: {exc}")
          rows.append(
            {
              "sample": path.name,
              "status": "error",
              "error": str(exc),
              "report": "",
            }
          )
    finally:
      if pool is not None:
        pool.shutdown(wait=True)

    summary_files = write_batch_summary(rows, out_dir)
    emit(f"\nBatch complete → {summary_files['index_html']}")
    emit(f"CSV summary    → {summary_files['summary_csv']}")
    if args.open:
      webbrowser.open(summary_files["index_html"].resolve().as_uri())
    return 0 if any(r.get("status") == "ok" for r in rows) else 1

  except (AssessmentError, FileNotFoundError) as exc:
    print(f"Error: {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
  raise SystemExit(main())
