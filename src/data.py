"""Validate the labeled daily sales panel and export clean Parquet plus an audit."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROSSMANN_NAMES = {
    "dayofweek": "day_of_week",
    "stateholiday": "state_holiday",
    "schoolholiday": "school_holiday",
}


def validate_sales(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return sorted sales and quality counts for a store or store-item daily panel."""
    raw_columns = pd.read_csv(path, nrows=0).columns.tolist()
    normalized = [ROSSMANN_NAMES.get(col.lower(), col.lower()) for col in raw_columns]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Column names are ambiguous after normalization.")
    if not {"date", "store", "sales"}.issubset(normalized):
        raise ValueError(f"Missing required date, store or sales columns: {raw_columns}")

    dtypes = {"state_holiday": "string"} if "state_holiday" in normalized else {}
    frame = pd.read_csv(path, header=0, names=normalized, dtype=dtypes)
    series_keys = ["store", "item"] if "item" in frame else ["store"]
    key = [*series_keys, "date"]
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    missing = {name: int(count) for name, count in frame.isna().sum().items()}
    if frame.empty or any(missing[col] for col in [*key, "sales"]):
        raise ValueError(f"Training data must have rows and non-null keys and sales: {missing}")

    numeric_columns = [
        col for col in [*series_keys, "sales", "customers", "open", "promo",
                        "day_of_week", "school_holiday"] if col in frame
    ]
    for col in numeric_columns:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype("Int64")

    duplicates = int(frame.duplicated().sum())
    clean = frame.drop_duplicates().sort_values(key, ignore_index=True)
    conflicting = int(clean.duplicated(key).sum())
    negatives = int(frame["sales"].lt(0).sum())
    if conflicting or negatives:
        raise ValueError(f"Conflicting duplicate keys: {conflicting}. Negative sales: {negatives}.")

    coverage = clean.groupby(series_keys)["date"].agg(["min", "max", "size"])
    missing_days = (coverage["max"] - coverage["min"]).dt.days + 1 - coverage["size"]
    first, last = clean["date"].agg(["min", "max"])
    calendar = pd.date_range(first, last, freq="D")
    audit = {
        "raw_columns": raw_columns,
        "rows_raw": len(frame),
        "rows_clean": len(clean),
        "first_date": first.date().isoformat(),
        "last_date": last.date().isoformat(),
        "holdout_start": (last - pd.Timedelta(days=89)).date().isoformat(),
        "series_keys": series_keys,
        "stores": int(clean["store"].nunique()),
        "items": int(clean["item"].nunique()) if "item" in clean else None,
        "series": len(coverage),
        "missing_values": missing,
        "exact_duplicate_rows": duplicates,
        "conflicting_duplicate_keys": conflicting,
        "negative_sales": negatives,
        "zero_sales": int(clean["sales"].eq(0).sum()),
        "missing_calendar_dates": len(calendar.difference(clean["date"])),
        "missing_internal_series_dates": int(missing_days.sum()),
        "series_with_internal_gaps": int(missing_days.gt(0).sum()),
        "dtypes": clean.dtypes.astype(str).to_dict(),
    }
    return clean, audit


def prepare_data() -> None:
    """Audit the raw CSV and write the reusable training panel and audit file."""
    clean, audit = validate_sales(ROOT / "data" / "raw" / "train.csv")
    processed = ROOT / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(processed / "sales.parquet", index=False)
    report = json.dumps(audit, indent=2)
    (processed / "validation.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    prepare_data()
