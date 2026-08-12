# VOLTEX

VOLTEX is an advisory-only reliability agent for trading-platform SREs. It
separates market-data modelling from the LLM alert layer: raw OHLCV data is
never passed to the LLM.

## Running the dashboard

```zsh
./.venv/bin/python run_dashboard.py
```

Then open http://localhost:8501. The app must run with `voltex_code` as the
working directory — `run_dashboard.py` handles that, so it can be launched
from anywhere.

## Full rebuild from the raw CSV

Requires Python 3.12 (`pmdarima` has no 3.13 support) and the OpenMP runtime
that XGBoost links against (`conda install -c conda-forge llvm-openmp`, or
`brew install libomp`). Place Kaggle's `all_stocks_5yr.csv` in `data/`.

**Run the stages in this order.** `train_classifier` rewrites `metrics.json`
from scratch, so running it after the forecaster or anomaly detector silently
discards their metric blocks and the six-event backtest then fails on a
missing `forecaster` key.

```zsh
./.venv/bin/python -m src.data.features --input data/all_stocks_5yr.csv
./.venv/bin/python -m src.data.ticker_features --input data/all_stocks_5yr.csv
./.venv/bin/python -c "import pandas as pd; from src.models.classifier import train_classifier; train_classifier(pd.read_csv('data/processed/ticker_features.csv'), 'models')"
./.venv/bin/python -c "import pandas as pd; from src.models.forecaster import train_forecaster; train_forecaster(pd.read_csv('data/processed/historical_features.csv'), 'models')"
./.venv/bin/python -c "import pandas as pd; from src.models.anomaly import train_anomaly_detector; train_anomaly_detector(pd.read_csv('data/processed/historical_features.csv'), 'models')"
./.venv/bin/python -c "from src.eval.backtest import run_validation; run_validation()"
./.venv/bin/python scripts/refresh_live_cache.py
```

Train via `import` rather than `python -m`: module-run training pickles the
estimator classes under `__main__`, and loading those artifacts elsewhere
raises `AttributeError` unless the caller patches `__main__` first.

## Module 1: data and features

The historical pipeline expects Kaggle's `all_stocks_5yr.csv` in `data/`
(the supplied file may have a different filename). It forms an equal-weighted
market proxy from the constituent universe, creates a next-trading-day
prediction table, and applies a strict leakage/correlation gate.

```zsh
/Users/madhan/miniforge3/bin/python -m pip install -r requirements.txt
/Users/madhan/miniforge3/bin/python -m src.data.features \
  --input "data/all_stocks_5yr (1).csv" \
  --output data/processed/historical_features.csv
```

Feature values that depend on market activity are lagged one trading day; the
row date is the day being predicted. `surge_label` is that row's realised
volume-surge outcome. Known-at-scheduling-time day-of-week and macro-event
flags remain aligned to the prediction date.

Run `notebooks/module_1_eda.ipynb` after producing the processed file for the
surge prevalence and crisis volume-z-score plots.

## Module 5 model configuration

The alert agent uses `gemini-2.5-flash` (temperature 0.2, 512-token limit) and
the RAG index uses `gemini-embedding-001` when `GOOGLE_API_KEY` is present.
Without a key, retrieval falls back to a local embedding implementation and
alert generation always uses the deterministic template. Rebuild
`data/chroma/` whenever the embedding model changes: stored document vectors
and query vectors must share the same embedding space.
