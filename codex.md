# Demand Forecasting System Progress Log

## 1. Project Overview

Forecast 90 days of daily unit sales for each store-item pair and evaluate the trade-off between remaining stock and shortage risk. The Store Item Demand Forecasting Challenge provides the unit sales for this portfolio project. The separately requested Rossmann dataset is also stored locally. The stack uses Python 3.13.6, pandas, NumPy, LightGBM, statsmodels, Prophet, Jupyter, Plotly, and Streamlit.

## 2. Status Dashboard

| Phase | Status | Start Date | End Date | Notes |
|---|---|---|---|---|
| 1. Setup and data validation | Done | 2026-12-11 | 2026-12-11 | 913,000 observations and 500 complete series |
| 2. Exploratory data analysis | Done | 2026-12-11 | 2026-12-11 | Sunday and July peaks, sales charts, sample STL and ADF |
| 3. Baselines | Done | 2026-12-11 | 2026-12-11 | Seasonal naive led the baselines on MAE at 11.65 units |
| 4. Models | Done | 2026-12-11 | 2026-12-11 | LightGBM achieved 5.84 MAE and 12.32% sMAPE |
| 5. Business impact | Done | 2026-12-11 | 2026-12-11 | 45,000 future forecasts and 95.26% simulated day service |
| 6. Dashboard | Done | 2026-12-11 | 2026-12-11 | Four analytics views, light and dark themes, verified CSV payload |
| 7. Documentation and polish | Done | 2026-12-11 | 2026-12-11 | README, live screenshots, and three resume bullets |

## 3. Timeline

- 2026-12-11 · Created this log, scaffolded the project, initialized Git, and set up the virtual environment. Added dependency pins and Git exclusions.
- 2026-12-11 · Kaggle returned HTTP 401 from the archive and training file endpoints. The user attempted a manual download and reported that it failed. Downloaded the two training files from public mirrors and recorded their checksums.
- 2026-12-11 · The Store Item file matched the requested schema and date range. It had one observed zero sale and no nulls, duplicate keys, negative sales, or date gaps. Rossmann had 1,017,209 rows for 1,115 stores from January 2013 through July 2015, with internal date gaps at 180 stores and no item column. Exported the Store Item data as typed Parquet.
- 2026-12-11 · Executed EDA through October 2, 2017. Sunday sales averaged 50.1% above Monday, July was the peak month, and sales grew 8.6% in 2016. The sample ADF p-value was 0.027.
- 2026-12-11 · Evaluated three baselines across 45,000 held-out observations. Seasonal naive led on MAE. The moving average narrowly led on RMSE and sMAPE.
- 2026-12-11 · Compared two LightGBM configurations on three rolling origins and ran Holt-Winters, SARIMA, and Prophet. LightGBM with 31 leaves led on rolling validation at 6.18 MAE and on the full holdout at 5.84 MAE, a 49.8% reduction versus seasonal naive. Store 2, item 38, and Sundays had the highest absolute errors within their respective groups.
- 2026-12-11 · Refit on all labeled dates and exported 45,000 predictions for January 1 through March 31, 2018. The prediction interval covered 95.21% of holdout actuals. Buffered LightGBM averaged 12.32 leftover units per store-item-day, compared with 31.19 for buffered seasonal naive. Stockout days rose from 0.98% to 4.74%. Adding safety stock to the LightGBM point forecast reduced stockout days from 42.28% to 4.74%.
- 2026-12-11 · Verified the Streamlit server, both filters, three KPI cards, the forecast chart, the 90-row inventory table, scoped model comparisons, and the CSV payload. Captured the two live views and checked the page at a 375 px viewport.
- 2026-12-11 · Verified the four executed notebooks, forecast grid, inventory and interval ordering, dependencies, README links, and Git exclusions. Added measured portfolio bullets and documented how to rerun the project.

- 2026-12-11 · Expanded the dashboard into four themed analytics views. Added network and pair scopes, seasonality, all-input feature importance, scored model comparisons, weekday error maps, and a visual replenishment trade-off. Verified the browser themes, narrow layout, and filtered inventory export payload.

- 2026-12-11 · Restyled both dashboard themes with glass surfaces and bundled Manrope. Moved the four views into top navigation, removed the Plotly toolbar and zoom, refined filter cursor behavior, and captured updated screenshots. Reworked the README to present measured results and credit GitHub contributor shailee18-blip.

- 2026-12-11 · Replaced the Streamlit screen with a browser dashboard backed by the existing forecast artifacts. Filters update the charts and tables in place. Added chart drill-downs, group-specific colors in both themes, square graph surfaces, and browser-verified navigation and export links.

## 4. Work Completed

- [x] Created the project directories, `codex.md`, `requirements.txt`, and `.gitignore`. Installed the pinned environment in `.venv/`.
- [x] Downloaded `data/raw/train.csv` and `data/raw/rossmann/train.csv`. Added `src/download_data.py` and `src/data.py`. Exported `data/processed/sales.parquet` and `data/processed/validation.json`.
- [x] Executed `notebooks/01_eda.ipynb` using `src/eda.py`. Saved three EDA charts under `reports/figures/` and the numerical summary at `data/processed/eda.json`.
- [x] Executed `notebooks/02_baselines.ipynb` using `src/evaluation.py`. Saved `data/processed/baselines.csv`.
- [x] Executed `notebooks/03_models.ipynb` using `src/features.py` and `src/models.py`. Saved model scores, calibration residuals, holdout forecasts, and diagnostics under `data/processed/`.
- [x] Executed `notebooks/04_business_impact.ipynb` using `src/inventory.py`. Saved `data/processed/forecasts.csv`, risk and simulation reports, and `reports/figures/inventory_tradeoff.png`.
- [x] Added and tested `app/streamlit_app.py` and `.streamlit/config.toml`.
- [x] Wrote `README.md` and saved `reports/figures/dashboard_outlook.jpg` and `reports/figures/dashboard_inventory.jpg`.

## 5. Work Remaining

All seven project phases are complete.

## 6. Key Decisions and Rationale

- Use Store Item for the inventory analysis because it measures unit sales. Rossmann measures store-level turnover. Both local copies came from public mirrors.
- Store Item mirror SHA-256 is `038F25690A65149C94F86DDD3DECEDA20C037A5CFD754CAFDFC539A72992F2ED`. [Store Item training CSV](https://github.com/DharitShah13/Kaggle-Store-Item-Demand-Forecasting-Challenge/blob/master/train.csv)
- Rossmann mirror SHA-256 is `F6E4597C142D7D909A13D53B68A8E85C00B9A4C7B5FF40ADBB37D6829CC1F4CC`. [Rossmann training CSV](https://github.com/SuyashLakhotia/RossmannStoreSales/blob/master/data/train.csv)
- Reserve October 3 through December 31, 2017, for the 90-day holdout. EDA and tuning stop before those labels. Refit the selected model on all labels only when forecasting the future dates.
- LightGBM models the whole panel with one direct forecast at each origin. Short lags and rolling statistics use information available at the origin. The 365-day lag is relative to the target date. US holiday flags are a calendar proxy because the competition gives no geography and documents no holiday effects.
- Compare statistical models at matched network and three-series scopes. The three series were sampled by training volume. Select the production model by rolling-origin full-panel MAE.
- Calibrate signed residuals separately by series. Use the 95th percentile for daily safety stock, floored at zero, and the 2.5th and 97.5th percentiles for the prediction band. The simulation assumes daily replenishment, no carryover, and observed unit sales as a proxy for demand.

## 7. Results Tracker

| Scope | Model | MAE | RMSE | MAPE | sMAPE | Training time |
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

## 8. Issues and Blockers

- Resolved Kaggle authentication errors using public mirrors. The Store Item data matched the documented schema, date range, and panel size. Checksums identify the local copies.
- The Windows Python launcher had no registered installation, but Python 3.13.6 was available on PATH.
- Updated statsmodels to 0.14.6 for SciPy compatibility. Updated Prophet to 1.2.1 and pinned CmdStanPy 1.3.2 after an older Prophet wheel lacked a file required by the backend. Verified a real Prophet fit, then reran the full model notebook successfully.
- The browser download automation did not confirm the saved file. A Streamlit check verified the selected series, 90 dates, stock values, and the filename passed to the download widget.

## 9. Next Steps

1. Use the README run steps for a fresh checkout.
2. Use the forecast export and dashboard for portfolio demonstrations.
3. For a future deployment, collect inventory and lead-time data to test a carryover policy.

## 10. Resume Bullets (draft)

- Built a reproducible Python demand forecasting pipeline for 913,000 daily sales records across 10 stores and 50 items, publishing 45,000 daily forecasts and stock recommendations through a filterable Streamlit dashboard.
- Tuned a direct 90-day LightGBM model with three rolling-origin backtests and reduced held-out MAE by 49.8%, from 11.65 to 5.84 units per store-item-day versus seasonal naive.
- Simulated a daily replenishment policy that cut average leftover inventory from 31.19 to 12.32 units per store-item-day and achieved 95.26% observed day service, versus 99.02% for the buffered baseline.
