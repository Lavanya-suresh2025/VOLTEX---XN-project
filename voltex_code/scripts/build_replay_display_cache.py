"""Precompute the replay figures that would otherwise need the heavy models.

The dashboard's replay tab draws two panels from live artifacts: the ten-session
forecast chart (refits Prophet+ARIMA for pre-2018 crisis dates) and the SHAP
driver bars (loads the XGBoost model plus the 113 MB ticker feature table).
Neither fits a lightweight deployment, and neither is inference — both only
redraw a decision that was already made and saved.

Running this after ``run_validation`` freezes both into a small JSON file that
the dashboard prefers when present, so a replay-only host needs no forecasting,
gradient-boosting, or embedding dependencies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

CACHE_PATH = PROJECT_ROOT / "models/eval/replay_display_cache.json"


def main() -> None:
    from src.dashboard.app import replay_shap_values
    from src.dashboard.data import forecast_chart_data, load_backtest

    dates = load_backtest()["date"].astype(str).tolist()
    cache: dict[str, dict] = {}
    for date in dates:
        chart = forecast_chart_data(date)
        records = (
            chart.reset_index().assign(date=lambda frame: frame["date"].astype(str)).to_dict("records")
            if not chart.empty
            else []
        )
        drivers = replay_shap_values(date)
        cache[date] = {"forecast_chart": records, "shap_top3": [[name, float(value)] for name, value in drivers]}
        print(f"{date}: {len(records)} chart rows, {len(drivers)} SHAP drivers", flush=True)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Wrote {CACHE_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
