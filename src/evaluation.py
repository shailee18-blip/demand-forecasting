"""Score fixed-origin forecasts and generate reproducible demand baselines."""

from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src.data import ROOT

PROCESSED = ROOT / "data" / "processed"
HORIZON = 90
BASELINE_MODELS = ("Last value", "Seasonal naive", "28-day moving average")


def demand_panel() -> pd.DataFrame:
    """Load a dense daily panel with one column for each store-item combination."""
    sales = pd.read_parquet(PROCESSED / "sales.parquet")
    panel = sales.pivot(index="date", columns=["store", "item"], values="sales")
    if panel.isna().to_numpy().any() or not panel.index.equals(
        pd.date_range(panel.index.min(), panel.index.max(), freq="D")
    ):
        raise ValueError("The forecasting panel requires complete daily series.")
    return panel.astype(float).asfreq("D")


def error_metrics(actual: ArrayLike, forecast: ArrayLike) -> dict[str, float]:
    """Compute point error with zero-safe MAPE and sMAPE, in percentage units."""
    observed = np.asarray(actual, dtype=float)
    predicted = np.asarray(forecast, dtype=float)
    if (
        observed.shape != predicted.shape or not observed.size
        or not np.isfinite(observed).all() or not np.isfinite(predicted).all()
    ):
        raise ValueError("Metric inputs must match in shape and contain finite pairs.")
    error = np.abs(observed - predicted)
    nonzero = observed != 0
    denominator = np.abs(observed) + np.abs(predicted)
    symmetric = np.divide(
        200 * error, denominator, out=np.zeros_like(error), where=denominator != 0
    )
    return {
        "MAE": float(error.mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAPE": float(100 * np.mean(error[nonzero] / np.abs(observed[nonzero])))
        if nonzero.any() else float("nan"),
        "sMAPE": float(symmetric.mean()),
    }


def baseline_forecast(
    history: ArrayLike, model: str, horizon: int = HORIZON
) -> NDArray[np.float64]:
    """Make a fixed-origin forecast from an ordered matrix of past observations."""
    values = np.asarray(history, dtype=float)
    if model == "Last value":
        return np.repeat(values[-1:], horizon, axis=0)
    if model == "Seasonal naive":
        return values[-7:][np.arange(horizon) % 7]
    if model == "28-day moving average":
        return np.repeat(values[-28:].mean(axis=0, keepdims=True), horizon, axis=0)
    raise ValueError(f"Unknown baseline {model!r}")


def run_baselines() -> pd.DataFrame:
    """Evaluate the three baseline forecasts on the final 90 date rows."""
    panel = demand_panel()
    train, test = panel.iloc[:-HORIZON], panel.iloc[-HORIZON:]
    scores = []
    for model in BASELINE_MODELS:
        started = perf_counter()
        predicted = baseline_forecast(train, model)
        elapsed = perf_counter() - started
        scores.append({
            "scope": "Full panel", "model": model, **error_metrics(test, predicted),
            "training_seconds": 0.0, "forecast_seconds": elapsed,
        })
    result = pd.DataFrame(scores)
    result.to_csv(PROCESSED / "baselines.csv", index=False)
    return result
