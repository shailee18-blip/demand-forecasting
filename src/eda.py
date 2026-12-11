"""Produce the pre-holdout EDA figures and an auditable business summary."""

import json
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

from src.data import ROOT

FIGURES = ROOT / "reports" / "figures"
PROCESSED = ROOT / "data" / "processed"


def explore() -> dict[str, Any]:
    """Analyze sales history available before the 90-day model holdout."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    audit = json.loads((PROCESSED / "validation.json").read_text())
    sales = pd.read_parquet(PROCESSED / "sales.parquet")
    train = sales.loc[sales["date"] < audit["holdout_start"]].copy()
    daily = train.groupby("date")["sales"].sum().astype(float)
    weekly = daily.groupby(daily.index.dayofweek).mean()
    monthly = daily.groupby(daily.index.month).mean()
    year_count = daily.groupby(daily.index.year).size()
    full_years = year_count.index[year_count >= 365]
    yearly = daily.groupby(daily.index.year).sum().loc[full_years]
    growth = yearly.pct_change().mul(100).dropna()
    stores = train.groupby("store")["sales"].sum().sort_values()
    items = train.groupby("item")["sales"].sum().sort_values()

    figure, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    daily.plot(ax=axes[0, 0], lw=0.5, alpha=0.45, label="Daily")
    daily.rolling(90).mean().plot(ax=axes[0, 0], lw=2, label="90-day mean")
    axes[0, 0].set(title="Network sales and trend", ylabel="Units per day")
    axes[0, 0].legend()
    growth.plot.bar(ax=axes[0, 1], rot=0, color="#216767")
    axes[0, 1].set(title="Year-over-year growth in full calendar years", ylabel="Growth (%)")
    weekly.index = pd.Index(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    weekly.plot.bar(ax=axes[1, 0], rot=0, color="#216767")
    axes[1, 0].set(title="Average sales by weekday", ylabel="Units per day")
    monthly.plot.bar(ax=axes[1, 1], rot=0, color="#216767")
    axes[1, 1].set(title="Average daily sales by month", ylabel="Units per day")
    figure.savefig(FIGURES / "sales_trend_seasonality.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    stores.plot.barh(ax=axes[0], color="#216767")
    pd.concat([items.head(5), items.tail(5)]).plot.barh(ax=axes[1], color="#216767")
    axes[0].set(title="Stores by sales volume", xlabel="Units sold", ylabel="Store")
    axes[1].set(title="Five lowest and five highest volume items", xlabel="Units sold", ylabel="Item")
    figure.savefig(FIGURES / "store_item_sales.png", dpi=150)
    plt.close(figure)

    sample = train.query("store == 1 and item == 1").set_index("date")["sales"]
    sample = sample.astype(float).asfreq("D")
    decomposition = STL(sample, period=7, robust=True).fit()
    figure = decomposition.plot()
    figure.set_size_inches(10, 7)
    figure.suptitle("Weekly STL decomposition · Store 1, item 1")
    figure.tight_layout()
    figure.savefig(FIGURES / "sample_stl.png", dpi=150)
    plt.close(figure)
    statistic, pvalue, *_ = adfuller(sample, autolag="AIC")
    peak_month = daily.index[0].replace(month=int(monthly.idxmax())).strftime("%B")
    quiet_month = daily.index[0].replace(month=int(monthly.idxmin())).strftime("%B")
    conclusion = "rejects" if pvalue < 0.05 else "does not reject"
    insights = (
        f"- The busiest weekday was **{weekly.idxmax()}**. Average network sales were "
        f"**{(weekly.max() / weekly.min() - 1):.1%}** above {weekly.idxmin()}, the quietest day.\n"
        f"- Average daily sales were highest in **{peak_month}** and lowest in **{quiet_month}**. "
        "Plan seasonal stock ahead of the peak.\n"
        f"- Full-year sales grew **{growth.iloc[-1]:.1f}%** in {growth.index[-1]}. "
        f"Store {stores.idxmax()} and item {items.idxmax()} led cumulative unit sales.\n"
        f"- For store 1, item 1, the ADF test {conclusion} a unit root at 5% (p = {pvalue:.3g}). "
        "The weekly decomposition shows the repeating pattern that weekly lags can capture."
    )
    findings = {
        "explored_through": daily.index.max().date().isoformat(),
        "annual_growth_percent": growth.to_dict(),
        "busiest_weekday": weekly.idxmax(),
        "quietest_weekday": weekly.idxmin(),
        "peak_month": peak_month,
        "quiet_month": quiet_month,
        "top_store": int(stores.idxmax()),
        "bottom_store": int(stores.idxmin()),
        "top_item": int(items.idxmax()),
        "bottom_item": int(items.idxmin()),
        "adf_statistic": float(statistic),
        "adf_p_value": float(pvalue),
        "business_insights": insights,
    }
    (PROCESSED / "eda.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    return findings
