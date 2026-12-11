# Demand Forecasting & Inventory Planning

A 90-day retail forecasting project covering **500 store-item combinations**. It compares statistical baselines and machine learning, then translates the best forecast into a daily stock plan with calibrated safety stock.

| Forecast coverage | Holdout accuracy | Inventory trade-off |
|---|---|---|
| 45,000 predictions, January–March 2018 | **5.84 MAE** and **12.32% sMAPE** for LightGBM | **12.32** leftover units per store-item-day and **95.26%** simulated day service |

## Data and evaluation

The [Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data?select=train.csv) supplied **913,000** daily unit-sales records from January 2013 through December 2017, spanning **10 stores and 50 items**. Validation found no missing records, duplicate keys, negative values, or calendar gaps. One observation recorded zero sales.

The final 90 observed days, October 3 to December 31, 2017, formed the holdout. Three expanding-window validation folds preceded it. LightGBM predicted each lead directly from origin-available lags, rolling statistics, prior-year sales, calendar information, and store and item IDs. The 31-leaf model achieved **6.18 MAE** across the validation folds and was selected for the final forecast.

## Model results

| Evaluation scope | Model | MAE | RMSE | MAPE | sMAPE | Fit time |
|---|---|---:|---:|---:|---:|---:|
| Full panel | LightGBM 31 leaves | 5.84 | 7.58 | 12.91% | 12.32% | 27.39 s |
| Full panel | LightGBM 63 leaves | 5.92 | 7.71 | 13.08% | 12.46% | 44.02 s |
| Full panel | Seasonal naive | 11.65 | 15.41 | 26.06% | 22.27% | 0.00 s |
| Full panel | 28-day moving average | 11.75 | 15.41 | 26.94% | 22.25% | 0.00 s |
| Full panel | Last value | 13.27 | 17.65 | 24.95% | 27.47% | 0.00 s |
| Network total | LightGBM 31 leaves | 283.48 | 544.65 | 1.12% | 1.11% | 27.39 s |
| Network total | LightGBM 63 leaves | 330.59 | 767.64 | 1.34% | 1.29% | 44.02 s |
| Network total | Prophet | 1110.92 | 1522.29 | 4.25% | 4.17% | 3.97 s |
| Network total | Holt-Winters | 3114.98 | 4149.34 | 12.88% | 11.67% | 0.86 s |
| Network total | SARIMA | 3248.81 | 4313.50 | 13.46% | 12.10% | 2.29 s |
| Network total | Seasonal naive | 3634.17 | 5050.29 | 15.37% | 13.35% | 0.00 s |
| Network total | 28-day moving average | 5042.04 | 6093.97 | 21.27% | 18.31% | 0.00 s |
| Network total | Last value | 5402.10 | 6640.37 | 18.37% | 20.46% | 0.00 s |
| Three series | LightGBM 31 leaves | 6.10 | 7.76 | 13.64% | 12.83% | 27.39 s |
| Three series | LightGBM 63 leaves | 6.26 | 7.92 | 14.07% | 13.18% | 44.02 s |
| Three series | Prophet | 7.08 | 9.09 | 15.62% | 14.43% | 4.06 s |
| Three series | Holt-Winters | 10.51 | 13.59 | 25.96% | 21.13% | 3.07 s |
| Three series | SARIMA | 11.71 | 15.21 | 28.48% | 22.72% | 7.26 s |
| Three series | Seasonal naive | 12.54 | 16.41 | 30.44% | 24.18% | 0.00 s |
| Three series | 28-day moving average | 12.98 | 16.76 | 29.72% | 24.20% | 0.00 s |
| Three series | Last value | 13.03 | 18.65 | 22.95% | 23.58% | 0.00 s |

Full-panel and three-series errors are in units per store-item-day. Network errors measure aggregate daily units. Holt-Winters, SARIMA, and Prophet were evaluated on the network and on three representative pairs. MAPE excludes zero actuals. The full exercise is in the [models notebook](notebooks/03_models.ipynb).

LightGBM reduced holdout MAE by **49.8%** compared with seasonal naive, from **11.65** to **5.84** units per store-item-day.

## Demand patterns and forecast drivers

- Sundays averaged **50.1%** more units than Mondays. **July** had the strongest average daily sales and **January** had the weakest. Full-year sales grew **8.6%** in 2016 versus 2015.
- Store **2**, item **38**, and **Sundays** recorded the highest absolute errors within their respective groups. Store **8**, item **38** had the highest simulated shortage frequency among the individual pairs, at **16.67%**.
- The largest shares of LightGBM split gain came from the **same weekday last year**, the **day of week**, and **nearby sales last year**. The dashboard shows all **21** input variables. Split gain measures model use and gives no estimate of a causal effect.

![Pre-holdout trends and sales seasonality](reports/figures/sales_trend_seasonality.png)

## Inventory results

The simulation used the 95th percentile of each pair’s rolling-origin error as its safety buffer, floored at zero, then rounded the total stock recommendation up to whole units. The central 95% prediction interval contained **95.21%** of holdout observations.

| Simulated policy | Store-item-days with a shortage | Unit fill rate | Leftover units per store-item-day |
|---|---:|---:|---:|
| Seasonal naive with calibrated stock | 0.98% | 99.93% | 31.19 |
| Selected forecast alone | 42.28% | 95.23% | 3.26 |
| Selected forecast with calibrated stock | 4.74% | 99.64% | 12.32 |

Buffered LightGBM reduced average remaining stock from **31.19** to **12.32** units per store-item-day compared with buffered seasonal naive. Shortage days rose from **0.98%** to **4.74%**. Adding the buffer to LightGBM improved its shortage rate from **42.28%** to **4.74%**.

These results come from a retrospective simulation that assumes one-day replenishment, a daily reset, and observed unit sales as a proxy for demand. The [business impact notebook](notebooks/04_business_impact.ipynb) documents the forecasts, interval calibration, and stock policy.

![Holdout comparison of shortage frequency and leftover stock](reports/figures/inventory_tradeoff.png)

## Dashboard

The browser dashboard updates forecasts, model diagnostics, and inventory tables in place when the store or item changes. Selecting a ranking bar drills into that group. The light and dark palettes distinguish actuals, forecasts, baselines, and table groups. The inventory view exports the selected stock plan as CSV.

![Light glass dashboard with the demand outlook, business KPIs, and store ranking](reports/figures/dashboard_outlook.jpg)

![Dark glass dashboard with all model inputs ranked by their share of split gain](reports/figures/dashboard_drivers.jpg)

![Dark inventory view with forecast demand, recommended stock, and shortage rankings](reports/figures/dashboard_inventory.jpg)

## Contributor

[@shailee18-blip](https://github.com/shailee18-blip)
