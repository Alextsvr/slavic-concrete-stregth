# Slavic Concrete Strength — Tabular ML Pipeline

A reproducible, production‑ready machine learning project for predicting concrete strength from tabular data. 
The repository includes modular training scripts (LightGBM, XGBoost, CatBoost), blending/stacking, 
tracked artifacts (OOF, metrics, feature importance), and notebooks for EDA → model selection.

## Highlights
- Clean package layout under `src/` with explicit entrypoints in `scripts/`
- Cross‑validated training with saved OOF predictions and metrics
- Model zoo: LightGBM, XGBoost, CatBoost + simple blending/stacking
- Deterministic pipelines (random seeds) and artifact logging to `artifacts/`
- One‑command developer UX via `Makefile`
- CI for linting/tests, pre‑commit hooks, Dockerfile for reproducibility

## Project structure

```text
.
├─ src/                     # Package code (features, models, utils)
│  ├─ features/engineering.py
│  ├─ models/{lgbm,xgb,catboost,blend}.py
│  └─ utils/io.py
├─ scripts/                 # CLI entrypoints for training/stacking/blend
│  ├─ run_lgbm.py
│  ├─ run_xgb_cb_blend.py
│  └─ run_stack.py
├─ data/
│  ├─ raw/                  # train.csv, test.csv, sample_submission.csv
│  └─ interim/              # train_folds.csv (after CV split)
├─ artifacts/               # metrics, OOF, FI, submissions
├─ notebooks/               # 01_eda → 05_optuna_stacking (exploration)
├─ configs/                 # configuration files (yaml/json), optional
├─ .github/workflows/ci.yaml
├─ pyproject.toml
├─ Makefile
├─ Dockerfile
├─ requirements.txt
├─ dev-requirements.txt
├─ .pre-commit-config.yaml
├─ .gitignore
├─ LICENSE
└─ CHANGELOG.md
```

> Note: keep `PYTHONPATH` pointing to the project root to allow `from src...` imports.

## Quickstart

### 0) Prerequisites
- Python 3.11+ (recommended)
- Make (optional but convenient)

### 1) Create and activate a virtualenv
```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
pip install -r dev-requirements.txt  # for development
```

### 3) Set environment and run
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
# PowerShell (Windows): $env:PYTHONPATH = "$env:PYTHONPATH;$(Get-Location)"

make lint           # ruff/black/isort checks
make test           # pytest smoke tests (add more as needed)
make train-lgbm     # example: train LightGBM
make blend          # example: blend XGB + CB predictions
```

### 4) Data layout
Put CSVs here (see Kaggle‑like layout):
- `data/raw/train.csv`
- `data/raw/test.csv`
- `data/raw/sample_submission.csv`

Intermediate products (folds etc.) go to `data/interim/`.
Outputs are written to `artifacts/`:
- `artifacts/metrics/*.csv`
- `artifacts/oof/*.csv`
- `artifacts/fi/*.csv`
- `artifacts/submissions/*.csv`

## Training scripts

- `scripts/run_lgbm.py` — trains LightGBM with K‑fold CV, saves OOF/metrics/FI.
- `scripts/run_xgb_cb_blend.py` — trains XGBoost and CatBoost and writes a simple blend.
- `scripts/run_stack.py` — meta‑model stacking on top of base learners.

Use `--help` on each script for CLI arguments (if provided) or adjust configs under `configs/`.

## Development

### Pre‑commit
Install and enable hooks after installing dev requirements:
```bash
pre-commit install
pre-commit run --all-files
```

### Tests
Tests live under `tests/` (add unit/smoke tests for data IO and model training). CI runs `pytest` on push/PR.

## Docker

```bash
docker build -t slavic-concrete-strength .
docker run --rm -it -v "$(pwd)/data:/app/data" -v "$(pwd)/artifacts:/app/artifacts" slavic-concrete-strength make train-lgbm
```

## CI

GitHub Actions workflow `.github/workflows/ci.yaml` runs lints and tests on Python 3.11.

## License

MIT — see `LICENSE`.
