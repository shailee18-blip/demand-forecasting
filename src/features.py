"""Build direct forecast features using the information available at each origin."""

import holidays
import numpy as np
import pandas as pd
from numpy.typing import NDArray

SEED = 42
MAX_LEAD = 90


def direct_features(
    history: pd.DataFrame, training: bool,
) -> tuple[pd.DataFrame, NDArray[np.float64], NDArray[np.float64] | None]:
    """Return features, per-row scale, and scaled targets for model training."""
    history_size, series_count = history.shape
    values = history.to_numpy()
    if training:
        target = np.arange(365, history_size)
        leads = np.random.default_rng(SEED).integers(1, MAX_LEAD + 1, len(target))
        origin = target - leads
        labels = values[target].ravel()
    else:
        target = np.arange(history_size, history_size + MAX_LEAD)
        leads = np.arange(1, MAX_LEAD + 1)
        origin = np.full(MAX_LEAD, history_size - 1)
        labels = None

    target_dates = history.index[0] + pd.to_timedelta(target, unit="D")
    prior_year = target - 365
    # Annual demand scale reduces variation in the target across items.
    scale = (
        history.rolling(365, min_periods=200).mean()
        .iloc[origin].to_numpy().ravel().clip(1)
    )
    feature = {}
    for lag in (7, 14, 28):
        feature[f"lag_{lag}"] = values[origin - lag + 1].ravel() / scale
    feature["lag_365"] = values[prior_year].ravel() / scale
    feature["same_weekday_last_year"] = values[target - 364].ravel() / scale
    feature["last_year_nearby_mean"] = (
        history.rolling(29, center=True, min_periods=7).mean()
        .iloc[prior_year].to_numpy().ravel() / scale
    )
    for days in (7, 28):
        rolling = history.rolling(days)
        feature[f"mean_{days}"] = rolling.mean().iloc[origin].to_numpy().ravel() / scale
        feature[f"std_{days}"] = rolling.std().iloc[origin].to_numpy().ravel() / scale

    cal = holidays.country_holidays("US", years=sorted(set(target_dates.year)))
    calendar = {
        "lead": leads,
        "weekday": target_dates.dayofweek,
        "month": target_dates.month,
        "week_of_year": target_dates.isocalendar().week.to_numpy(dtype=int),
        "is_weekend": target_dates.dayofweek >= 5,
        "holiday": [day in cal for day in target_dates],
        "annual_sin": np.sin(2 * np.pi * target_dates.dayofyear / 365.25),
        "annual_cos": np.cos(2 * np.pi * target_dates.dayofyear / 365.25),
    }
    feature.update({name: np.repeat(series, series_count) for name, series in calendar.items()})
    feature["annual_level"] = scale
    for key in ("store", "item"):
        feature[key] = pd.Categorical(np.tile(history.columns.get_level_values(key), len(target)))
    assert np.all(origin < target) and np.all(prior_year + 14 <= origin)
    return pd.DataFrame(feature), scale, None if labels is None else labels / scale
