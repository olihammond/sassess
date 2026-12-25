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

## Specifying Models, SLDs, Dimensions & LLM Prompts

All fitting options below work in single-file, batch, and `--series` modes. SasModels units apply throughout: lengths in **Å**, Q in **Å⁻¹**, and scattering length densities (SLDs) in **10⁻⁶ Å⁻²**.

### Models (`--models`, `--extra-models`, `--top`)

Use standard [SasModels](https://www.sasview.org/docs/user/qtgui/Perspectives/Fitting/models/index.html) names, optionally combined with a structure factor as `form@structure` (for example `sphere@hardsphere` or `ellipsoid@hayter_msa`):

- **Fit only specific models (skip curve-library screening):**
  ```bash
  sassess sample_A.csv --models sphere,core_shell_sphere,cylinder
  ```
- **Add models alongside automatic curve-library candidates:**
  ```bash
  sassess sample_A.csv --extra-models core_shell_sphere,sphere@hardsphere
  ```
- **Control how many curve-library candidates are tried** (default `4`, max `6`):
  ```bash
  sassess sample_A.csv --top 6
  ```

### Scattering Length Densities (`--sld`, `--sld-solvent`, `--fixed`, `--per-file`)

For single-curve fits, `sassess` treats contrast (`Δρ²`) as absorbed into `scale` unless you supply known SLDs. Passing known SLDs fixes them and unlocks a physical volume-fraction `scale`:

- **Two-phase models (`sld` and `sld_solvent`):**
  ```bash
  sassess sample_A.csv --sld 0.4 --sld-solvent 6.36
  ```
- **Multi-phase models (e.g. `core_shell_sphere`, `core_shell_cylinder`):** pass the model's exact parameter names with `--fixed`:
  ```bash
  sassess sample_A.csv --models core_shell_sphere \
    --fixed sld_core=0.3,sld_shell=3.8,sld_solvent=6.36
  ```
- **Contrast-variation series (`--series`):** pass per-file values in file order separated by `/` using `--per-file`:
  ```bash
  sassess --series d2o.dat mix.dat h2o.dat \
    --models core_shell_sphere \
    --fixed sld_core=0.3 \
    --per-file sld_solvent=6.36/2.9/-0.56
  ```

### Dimensions, Starting Guesses, Bounds & Q Range

Constrain or guide geometric parameters (in Å) using any SasModels parameter name (`radius`, `length`, `thickness`, `radius_polar`, `radius_equatorial`, `radius_pd`, etc.):

- **Fix known dimensions** (`--fixed name=value,...`):
  ```bash
  sassess sample_A.csv --models core_shell_sphere \
    --fixed thickness=12,sld_core=0.3,sld_shell=3.8,sld_solvent=6.36
  ```
- **Provide free starting guesses** (`--init name=value,...`):
  ```bash
  sassess sample_A.csv --models cylinder --init radius=25,length=400
  ```
- **Constrain search bounds on free parameters** (`--bounds name=min:max,...`):
  ```bash
  sassess sample_A.csv --models cylinder \
    --init radius=25,length=400 \
    --bounds radius=10:60,length=100:1000
  ```
- **Trim the fitted Q range** (`--q-min`, `--q-max` in Å⁻¹):
  ```bash
  sassess sample_A.csv --q-min 0.008 --q-max 0.25
  ```

> **Tip:** To check exact parameter names for any SasModels model, run:
> `python -c "from sassess.fitting import model_info; print([p['name'] for p in model_info('core_shell_sphere')['parameters']])"`

### Passing Context & Instructions to the LLM (`-s`/`--sample`, `--prompt`)

`sassess` provides two ways to pass user-defined strings to the LLM step:

- **`-s` / `--sample`** — Factual sample context (chemistry, concentration, solvent, expected morphology). Included in the report header and sent to the LLM. Omit for a blind assessment.
- **`--prompt`** — Free-form instructions or questions appended to the LLM refinement/interpretation prompt (for example, asking it to test a specific hypothesis, check polydispersity, or emphasize particular physical quantities).

```bash
sassess sample_A.csv \
  --models cylinder,flexible_cylinder,ellipsoid \
  --sld 0.4 --sld-solvent 6.36 \
  --bounds radius=10:60 \
  -s "1 wt% cationic surfactant micelles in D2O at 25 °C" \
  --prompt "Check whether adding radius polydispersity or a hardsphere structure factor improves the low-Q fit, and compare the fitted cross-section radius with a ~20 Å tail length."
```

## Outputs

If `-o` / `--out` is omitted, results are written relative to the current working directory:
- Single file / `--example`: `./sassess-out/<sample>/`
- Batch (2+ files): `./sassess-out/batch/`
- Joint series (`--series`): `./sassess-out/series/`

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

Environment variables (`SASSESS_MODEL`, `SASSESS_BASE_URL`, `SASSESS_API_KEY`, `SASSESS_TIMEOUT`, `SASSESS_HTML_FIGURES`, `SASSESS_WORKERS`, `SASSESS_SCALE_MAX`, `SASSESS_GUESS`) override config file values, and CLI flags override everything.

## Development

```bash
ruff format --check .
ruff check .
pyright
pytest
```
