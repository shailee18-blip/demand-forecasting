"""Export future demand and simulate the inventory policies on labeled dates."""

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT
from src.evaluation import HORIZON, PROCESSED, demand_panel, error_metrics
from src.models import fit_predict, prediction_rows

SERVICE_TARGET = 0.95


def stock_buffer(errors: np.ndarray) -> np.ndarray:
    """Estimate one-day stock buffers from upper residual quantiles by series."""
    return np.quantile(errors, SERVICE_TARGET, axis=0, method="higher").clip(0)


def simulate(actual: np.ndarray, stock: np.ndarray) -> dict[str, float]:
    """Summarize an independent daily stock policy against observed unit sales."""
    shortages = (actual - stock).clip(0)
    excess = (stock - actual).clip(0)
    return {
        "stockout_day_pct": float(100 * (shortages > 0).mean()),
        "fill_rate_pct": float(100 * (1 - shortages.sum() / actual.sum())),
        "short_units": float(shortages.sum()),
        "excess_units_per_day": float(excess.mean()),
        "stock_units_per_day": float(stock.mean()),
    }


def run_inventory() -> dict[str, Any]:
    """Create 90-day forecasts, empirical intervals and simulated policy outcomes."""
    selection = json.loads((PROCESSED / "selection.json").read_text(encoding="utf-8"))
    panel = demand_panel()
    backtest = pd.read_parquet(PROCESSED / "holdout.parquet")
    shape = (HORIZON, panel.shape[1])
    actual, baseline, forecast = (
        backtest[key].to_numpy().reshape(shape) for key in ("actual", "baseline", "forecast")
    )
    with np.load(PROCESSED / "calibration.npz") as calibration:
        errors = calibration["model"]
        model_buffer = stock_buffer(errors)
        naive_buffer = stock_buffer(calibration["baseline"])
        lower, upper = np.quantile(errors, [0.025, 0.975], axis=0)

    stock = np.ceil(forecast + model_buffer)
    policies = {
        "Seasonal naive with calibrated stock": simulate(actual, np.ceil(baseline + naive_buffer)),
        "Selected forecast alone": simulate(actual, np.ceil(forecast)),
        "Selected forecast with calibrated stock": simulate(actual, stock),
    }
    risk = pd.DataFrame({
        "store": panel.columns.get_level_values("store"),
        "item": panel.columns.get_level_values("item"),
        "historical_sales_std": panel.std().to_numpy(),
        "test_mae": np.abs(actual - forecast).mean(axis=0),
        "stockout_day_pct": 100 * (actual > stock).mean(axis=0),
        "safety_stock": model_buffer,
    }).sort_values(["stockout_day_pct", "test_mae"], ascending=False)
    risk.to_csv(PROCESSED / "inventory_risk.csv", index=False)

    future, _, _, _ = fit_predict(panel, selection["selected_model"])
    dates = pd.date_range(panel.index[-1] + pd.Timedelta(days=1), periods=HORIZON)
    result = prediction_rows(panel, dates)
    result["forecast"] = future.ravel()
    result["lower_95"] = (future + lower).clip(0).ravel()
    result["upper_95"] = (future + upper).clip(0).ravel()
    result["safety_stock"] = np.tile(model_buffer, HORIZON)
    result["recommended_stock"] = np.ceil(future + model_buffer).astype(int).ravel()
    assert len(result) == HORIZON * panel.shape[1]
    assert not result.duplicated(["date", "store", "item"]).any()
    assert (result["upper_95"] >= result["lower_95"]).all()
    result.to_csv(PROCESSED / "forecasts.csv", index=False, float_format="%.6f")

    best_errors = error_metrics(actual, forecast)
    baseline_errors = error_metrics(actual, baseline)
    gain = selection["feature_gains"]
    top_drivers = sorted(gain, key=gain.get, reverse=True)[:5]
    impact = {
        "model": selection["selected_model"],
        "baseline": selection["baseline"],
        "service_target_pct": 100 * SERVICE_TARGET,
        "forecast_rows": len(result),
        "first_forecast_date": dates[0].date().isoformat(),
        "last_forecast_date": dates[-1].date().isoformat(),
        "mae_reduction_pct": 100 * (1 - best_errors["MAE"] / baseline_errors["MAE"]),
        "interval_coverage_pct": float(100 * (
            (actual >= (forecast + lower).clip(0)) & (actual <= (forecast + upper).clip(0))
        ).mean()),
        "policies": policies,
        "high_risk_series": risk.head(5).to_dict(orient="records"),
        "top_drivers": top_drivers,
    }
    (PROCESSED / "business_impact.json").write_text(json.dumps(impact, indent=2), encoding="utf-8")

    labels = ["Seasonal naive\nwith buffer", "LightGBM\npoint forecast", "LightGBM\nwith buffer"]
    summary = pd.DataFrame(policies).T
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for axis, metric, title, label in zip(
        axes, ("stockout_day_pct", "excess_units_per_day"),
        ("Days with a simulated stockout", "Average remaining stock"),
        ("Share of store-item-days (%)", "Units per store-item-day"),
    ):
        axis.bar(labels, summary[metric], color=["#6d827b", "#ca9758", "#216767"])
        axis.set(title=title, ylabel=label)
    fig.savefig(ROOT / "reports" / "figures" / "inventory_tradeoff.png", dpi=150)
    plt.close(fig)
    return impact
