# sassess

**Rapid automated 1D small-angle scattering (SAS) assessment with optional local LLM refinement.**

`sassess` takes 1D SANS/SAXS data files, screens candidate form/structure-factor models against the Sassafras curve library, fits candidates in parallel with BUMPS via IQuana (including multi-start, contrast/scale handling, and polydispersity checks), optionally lets a local LLM (LM Studio or Ollama) refine and interpret the fit, and writes compact, offline-friendly HTML/Markdown reports alongside a ready-to-run Jupyter notebook.

## Install

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[guess]"
```

Optional extras:
- `.[guess]` — Sassafras curve library for blind model screening (recommended)
- `.[interactive]` — Plotly for `--html-figures plotly` interactive HTML charts
- `.[dev]` — `pytest`, `ruff`, `pyright`

## Quick Start

### 1. Single file (auto-detects running LM Studio / Ollama)

```bash
sassess sample_A.csv
```

If LM Studio (`localhost:1234`) or Ollama (`localhost:11434`) has a model loaded, `sassess` uses it automatically. Otherwise it runs a purely deterministic assessment.

### 2. Batch mode (multiple independent samples)

```bash
sassess ~/Downloads/mystery-data/*.csv -o out/mystery-batch
```

Reuses the loaded curve library and parallel worker pool across every file and writes:
- `out/mystery-batch/index.html` — clickable overview table
- `out/mystery-batch/summary.csv` — machine-readable summary
- `out/mystery-batch/<sample>/report.html` — individual self-contained report (~150 KB offline PNG by default)

### 3. Deterministic only (fast, no LLM)

```bash
sassess sample_A.csv --no-llm
sassess --example sphere --no-llm
```

### 4. Explicit LLM model / LM Studio CLI

```bash
lms server start
lms load openai/gpt-oss-20b --identifier openai/gpt-oss-20b

sassess sample_A.csv --model openai/gpt-oss-20b
```

### 5. Joint simultaneous series fit (contrast / concentration variation)

```bash
sassess --series d2o.dat mix.dat h2o.dat \
  --per-file sld_solvent=6.36/2.9/-0.56 \
  -o out/contrast-series
```

## Outputs

For each sample, `sassess` writes a clean directory (no scratch folders):

- `report.html` — self-contained offline report (~100–200 KB with inline PNG; pass `--html-figures svg` for vector SVG or `--html-figures plotly` for interactive plots)
- `report.md` — concise Markdown summary
- `fit.png` — publication-ready 2-panel fit + residuals figure
- `analysis.json` — IQuana analysis state (`analysis_guided.json` is also saved if the LLM changed the fit)
- `<sample>_fit.ipynb` — reproducible IQuana Jupyter notebook
- `transcript.json` — saved only when LLM refinement ran

## Persistent Configuration

Save defaults in `~/.config/sassess/config.toml`:

```toml
html_figures = "image"   # image | svg | plotly | plotly-cdn
workers = 4

[llm]
base_url = "http://localhost:1234/v1"
model = "openai/gpt-oss-20b"
temperature = 0.0
max_steps = 12
```

Environment variables (`SASSESS_MODEL`, `SASSESS_BASE_URL`, `SASSESS_HTML_FIGURES`, `SASSESS_WORKERS`) override config file values, and CLI flags override everything.

## Development

```bash
ruff format --check .
ruff check .
pyright
pytest
```
