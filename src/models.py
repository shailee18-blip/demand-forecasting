"""Tune and compare fixed-origin statistical and LightGBM forecasts."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.evaluation import (
    BASELINE_MODELS, HORIZON, PROCESSED, baseline_forecast, demand_panel, error_metrics,
)
from src.features import SEED, direct_features

CANDIDATES = {
    "LightGBM 31 leaves": (31, 180),
    "LightGBM 63 leaves": (63, 260),
}


def fit_predict(
    history: pd.DataFrame, model: str,
) -> tuple[np.ndarray, float, float, dict[str, float]]:
    """Fit a direct full-panel model, or use a baseline, at the supplied origin."""
    if model in BASELINE_MODELS:
        start = perf_counter()
        result = baseline_forecast(history, model)
        return result, 0.0, perf_counter() - start, {}
    leaves, rounds = CANDIDATES[model]
    start = perf_counter()
    features, _, target = direct_features(history, training=True)
    estimator = LGBMRegressor(
        objective="regression_l1", num_leaves=leaves, n_estimators=rounds,
        learning_rate=0.07, min_child_samples=400, n_jobs=4,
        random_state=SEED, deterministic=True, force_col_wise=True, verbosity=-1,
        importance_type="gain",
    )
    estimator.fit(features, target)
    training_seconds = perf_counter() - start
    start = perf_counter()
    future, scale, _ = direct_features(history, training=False)
    prediction = (estimator.predict(future) * scale).clip(0).reshape(HORIZON, -1)
    gains = {name: float(gain) for name, gain in zip(features.columns, estimator.feature_importances_)}
    return prediction, training_seconds, perf_counter() - start, gains


def statistical_forecast(history: pd.Series, model: str) -> tuple[np.ndarray, float, float]:
    """Estimate one statistical model and forecast its next 90 dates."""
    start = perf_counter()
    if model == "Holt-Winters":
        fitted = ExponentialSmoothing(
            history, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
        ).fit()
    elif model == "SARIMA":
        fitted = SARIMAX(
            history, order=(1, 0, 1), seasonal_order=(1, 1, 0, 7),
            enforce_stationarity=False, enforce_invertibility=False,
        ).fit(disp=False, maxiter=60)
    elif model == "Prophet":
        fitted = Prophet(
            weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False,
            holidays_prior_scale=0.1, uncertainty_samples=0,
        ).add_country_holidays(country_name="US")
        fitted.fit(pd.DataFrame({"ds": history.index, "y": history.to_numpy()}), seed=SEED)
    else:
        raise ValueError(f"Unknown statistical model {model!r}")
    trained = perf_counter()
    if model == "Prophet":
        prediction = fitted.predict(
            fitted.make_future_dataframe(periods=HORIZON, include_history=False)
        )["yhat"]
    else:
        prediction = fitted.forecast(HORIZON)
    return np.asarray(prediction, dtype=float).clip(0), trained - start, perf_counter() - trained


def prediction_rows(panel: pd.DataFrame, date: pd.DatetimeIndex) -> pd.DataFrame:
    """Map row-major prediction arrays back to their dates and demand series."""
    return pd.DataFrame({
        "date": np.repeat(date.to_numpy(), panel.shape[1]),
        "store": np.tile(panel.columns.get_level_values("store"), len(date)),
        "item": np.tile(panel.columns.get_level_values("item"), len(date)),
    })


def run_models() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select from rolling-origin scores and evaluate all fitted models on the holdout."""
    panel = demand_panel()
    train, test = panel.iloc[:-HORIZON], panel.iloc[-HORIZON:]
    fold_scores = []
    residuals = {name: [] for name in [*BASELINE_MODELS, *CANDIDATES]}
    for end in range(len(train) - 3 * HORIZON, len(train), HORIZON):
        past = train.iloc[:end]
        truth = train.iloc[end:end + HORIZON]
        for model in residuals:
            forecast, *_ = fit_predict(past, model)
            fold_scores.append({
                "fold_start": str(truth.index[0].date()), "model": model,
                **error_metrics(truth, forecast),
            })
            residuals[model].append(truth.to_numpy() - forecast)
    folds = pd.DataFrame(fold_scores)
    tuning = folds.groupby("model", as_index=False)[["MAE", "RMSE", "MAPE", "sMAPE"]].mean()
    tuning = tuning.sort_values("MAE", ignore_index=True)
    best_baseline = tuning.loc[tuning["model"].isin(BASELINE_MODELS), "model"].iloc[0]
    preferred = tuning.iloc[0]["model"]
    fitted_models = {model: fit_predict(train, model) for model in residuals}

    train_volume = train.mean().sort_values()
    sample = train_volume.index[[len(train_volume) // 10, len(train_volume) // 2,
                                len(train_volume) * 9 // 10]]
    scores = []
    test_sample = test.loc[:, sample]
    sample_columns = panel.columns.get_indexer(sample)

    def append_score(
        scope: str, model: str, actual: pd.DataFrame | pd.Series,
        predictions: np.ndarray, train_seconds: float, forecast_seconds: float,
    ) -> None:
        scores.append({
            "scope": scope, "model": model, **error_metrics(actual, predictions),
            "training_seconds": train_seconds, "forecast_seconds": forecast_seconds,
        })

    for model, (forecast, elapsed, inference, _) in fitted_models.items():
        append_score("Full panel", model, test, forecast, elapsed, inference)
        append_score("Three series", model, test_sample, forecast[:, sample_columns], elapsed, inference)
        append_score("Network total", model, test.sum(axis=1), forecast.sum(axis=1), elapsed, inference)

    for model in ("Holt-Winters", "SARIMA", "Prophet"):
        forecast, elapsed, inference = statistical_forecast(train.sum(axis=1), model)
        append_score("Network total", model, test.sum(axis=1), forecast, elapsed, inference)
        predictions = [statistical_forecast(train[key], model) for key in sample]
        append_score(
            "Three series", model, test_sample, np.column_stack([row[0] for row in predictions]),
            sum(row[1] for row in predictions), sum(row[2] for row in predictions),
        )

    comparison = pd.DataFrame(scores).sort_values(["scope", "MAE"], ignore_index=True)
    best_forecast = fitted_models[preferred][0]
    rows = prediction_rows(panel, test.index)
    rows["actual"] = test.to_numpy().ravel()
    rows["forecast"] = best_forecast.ravel()
    rows["baseline"] = fitted_models[best_baseline][0].ravel()
    rows["absolute_error"] = (rows["actual"] - rows["forecast"]).abs()
    rows["weekday"] = rows["date"].dt.day_name()
    diagnostics = pd.concat([
        rows.groupby(key, as_index=False).agg(MAE=("absolute_error", "mean"), mean_sales=("actual", "mean"))
        .rename(columns={key: "group"}).assign(dimension=key)
        for key in ("store", "item", "weekday")
    ], ignore_index=True).sort_values(["dimension", "MAE"], ascending=[True, False])
    folds.to_csv(PROCESSED / "rolling_folds.csv", index=False)
    comparison.to_csv(PROCESSED / "model_comparison.csv", index=False)
    rows.to_parquet(PROCESSED / "holdout.parquet", index=False)
    diagnostics.to_csv(PROCESSED / "error_analysis.csv", index=False)
    np.savez_compressed(
        PROCESSED / "calibration.npz", model=np.concatenate(residuals[preferred]),
        baseline=np.concatenate(residuals[best_baseline]),
    )
    selection = {
        "selected_model": preferred, "baseline": best_baseline,
        "selected_cv_mae": float(tuning.iloc[0]["MAE"]),
        "sample_series": [[int(store), int(item)] for store, item in sample],
        "feature_gains": fitted_models[preferred][3],
    }
    (PROCESSED / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return comparison, tuning, diagnostics
