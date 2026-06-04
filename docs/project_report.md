# AI-Powered Electricity Demand Forecasting Agent
## Project Report

**Author:** Thurpati Vishal  
**Date:** May 2026  
**Stack:** Python · Facebook Prophet · LangChain · Claude Sonnet · Streamlit  
**Data Source:** U.S. Energy Information Administration (EIA) Open Data API v2

---

## 1. Project Objective

This project builds an end-to-end AI system that forecasts electricity demand growth for the U.S. Lower 48 states and makes those forecasts accessible through a conversational natural-language interface.

The core goals were:

1. **Ingest** raw hourly electricity demand data from the EIA Open Data API.
2. **Forecast** demand up to two years ahead using a production-ready time-series model.
3. **Wrap** the forecast in an AI agent that answers plain-English questions about demand trends, seasonal peaks, and year-over-year growth.
4. **Surface** the agent through a browser-based chat UI that any analyst can use without writing code.

The system is designed to be extensible — the same pipeline can be applied to individual grid regions (ERCOT, PJM, CAISO) or other energy commodities with minimal changes.

---

## 2. Data Summary

| Attribute | Value |
|---|---|
| **Source** | EIA Open Data API v2 — `/electricity/rto/region-data/data/` |
| **Region** | US48 (United States Lower 48 states aggregate) |
| **Series type** | Demand (type = `D`) |
| **Raw granularity** | Hourly |
| **Date range** | 2019-01-01 → 2024-12-31 |
| **Raw rows downloaded** | 52,608 hourly records |
| **Clean rows (after processing)** | 52,318 |
| **Rows removed** | 290 (outliers beyond 3 standard deviations) |
| **Missing values** | 0 (forward-filled before outlier removal) |
| **Demand range** | 304,812 MWh – 689,169 MWh per hour |
| **Mean hourly demand** | 461,323 MWh |

### 2.1 Cleaning Steps

The raw API response was processed through the following pipeline (`src/download_and_clean.py`):

1. **Column rename** — `period` → `ds`, `value` → `y` (Prophet-compatible naming).
2. **Datetime parsing** — UTC-aware timestamps via `pd.to_datetime(..., utc=True)`.
3. **Numeric coercion** — demand values coerced to float; non-numeric rows flagged.
4. **Forward-fill** — missing demand values filled forward (back-fill for leading NaNs).
5. **Deduplication** — duplicate timestamps removed, keeping first occurrence.
6. **Outlier removal** — rows where |z-score| > 3.0 dropped (290 rows, ~0.55% of data).

### 2.2 Key Patterns (EDA)

Exploratory analysis (`src/eda.py`) revealed four structural patterns:

- **Dual-peak seasonality:** Demand peaks in summer (Jul/Aug, air conditioning) and winter (Jan, heating), with a spring trough (Apr/May) ~25% below summer peak.
- **Weekly cycle:** Weekday demand is ~6–8% higher than weekends, with a consistent Monday ramp-up and Saturday trough visible in the hour × day-of-week heatmap.
- **COVID-19 suppression:** A sharp demand drop in April–May 2020 (lowest day: 352,215 MWh on Apr 5, 2020) corresponds directly with the first wave of commercial and industrial lockdowns.
- **Demand growth trend:** Annual average demand rose from 458,274 MWh/day in 2019 to 476,171 MWh/day in 2024 (+3.9%), with 2024 being the highest year on record — consistent with data centre expansion and rising EV penetration.

---

## 3. Model Approach

### 3.1 Model Selection: Facebook Prophet

Prophet was selected over ARIMA and ML-based models for this use case because:

- It handles **multiple seasonalities** (yearly, weekly) natively without manual feature engineering.
- It is **robust to missing data and outliers**, which is common in grid telemetry.
- The **changepoint detection** mechanism adapts automatically to structural trend shifts.
- It supports **custom holiday/event regressors**, which was critical for modelling the COVID-19 demand shock.
- Forecasts come with **calibrated uncertainty intervals**, essential for grid planning.

### 3.2 Data Resampling

Hourly data was resampled to **daily averages** before fitting. Prophet can handle hourly data but produces better long-horizon forecasts on daily aggregates, and the 2-year forecast horizon (730 days) does not require sub-daily resolution.

### 3.3 Model Configuration

| Parameter | Value | Rationale |
|---|---|---|
| `yearly_seasonality` | `True` | Captures summer/winter dual peaks |
| `weekly_seasonality` | `True` | Captures weekday/weekend cycle |
| `daily_seasonality` | `False` | Not needed after daily resampling |
| `seasonality_mode` | `multiplicative` | Seasonal swings scale with trend level — appropriate for growing demand |
| `changepoint_prior_scale` | `0.05` | Conservative trend flexibility; prevents overfitting to short-term fluctuations |
| `holidays_prior_scale` | `10.0` | Strong weight on the COVID anomaly regressor |

### 3.4 Anomaly Handling: COVID-19 Regressor

A custom `holidays` dataframe was constructed to flag the COVID-19 lockdown period:

```
Label           : covid_lockdown
Window          : 2020-03-15 to 2020-06-30 (108 days)
Effect          : Modelled as a negative demand shock regressor
```

This prevents the model from misinterpreting the 2020 demand collapse as a permanent structural decline in the trend component.

### 3.5 U.S. Federal Holidays

`model.add_country_holidays(country_name='US')` adds all U.S. federal holidays (Thanksgiving, Christmas, Labor Day, etc.) as additional regressors. These holidays show a consistent ~5–10% demand reduction pattern in the data.

### 3.6 Train / Test Split

| Split | Period | Days |
|---|---|---|
| **Training** | 2019-01-01 → 2023-12-31 | 1,826 |
| **Test (holdout)** | 2024-01-01 → 2024-12-31 | 366 |

The full year of 2024 was withheld from training — a clean out-of-sample evaluation with no data leakage.

---

## 4. Results

### 4.1 Forecast Accuracy (2024 Holdout)

| Metric | Value | Interpretation |
|---|---|---|
| **MAE** | 20,140 MWh | Average absolute error per day |
| **RMSE** | 26,907 MWh | Penalises large errors more heavily |
| **MAPE** | **4.11%** | Average % error — primary metric |
| MAE as % of mean | 4.36% | Error relative to mean daily demand |
| RMSE as % of mean | 5.83% | Error spread relative to mean |

A MAPE of **4.11%** on a full out-of-sample year is consistent with state-of-the-art short-to-medium horizon demand forecasting benchmarks. Grid operators typically target ±5% for day-ahead planning, placing this model within operational tolerance.

### 4.2 Component Decomposition

Prophet's component plot (`docs/06_components_plot.png`) shows:

- **Trend:** Gradual upward slope from 2019, with a notable 2020 dip and recovery. The trend acceleration in 2023–2024 is captured via automatic changepoints.
- **Yearly seasonality:** Clear M-shaped curve with summer peak (~+20% above baseline) and secondary winter peak (~+10% above baseline).
- **Weekly seasonality:** Smooth sinusoidal curve with Monday as the highest day and Sunday as the lowest (~8% swing).
- **Holiday effects:** Thanksgiving, Christmas, and July 4th show the largest negative effects (−5 to −12%).
- **COVID regressor:** Large negative spike confined to the flagged March–June 2020 window.

### 4.3 Validation Plot

The 2024 actual vs. forecast chart (`docs/07_2024_validation.png`) shows the model tracks seasonal shape well. The primary deviation occurs during the 2024 summer heat wave (July), where actual peak demand slightly exceeded the 80% confidence interval — indicating an extreme weather event beyond normal seasonal variation.

---

## 5. Agent Architecture

### 5.1 Overview

```
User (browser or CLI)
        │
        ▼
  Streamlit UI / CLI loop
        │
        ▼
  LangChain ReAct Agent
  (Claude Sonnet via Anthropic API)
        │
        ├── Reasons about the question
        ├── Decides date range to query
        ▼
  query_forecast tool
        │
        ├── Loads: forecast_output.csv   (yhat, CI, trend — 2019–2025)
        ├── Loads: electricity_demand_clean.csv  (actual y — 2019–2024)
        ├── Merges: actual takes priority over yhat for historical dates
        ├── Computes: mean, min, max, peak date, YoY comparison, CI band
        └── Returns: formatted plain-text stats string
        │
        ▼
  Claude Sonnet formats answer in plain English
        │
        ▼
  Response displayed to user
```

### 5.2 Tool Design: `query_forecast`

The single tool takes `start_date` and `end_date` (YYYY-MM-DD strings) and returns a structured text block including:

- Average, peak, and lowest daily demand for the period
- Whether values are historical actuals, model forecasts, or a mix
- 80% confidence interval (for forecast periods)
- Year-over-year comparison against the same window one year prior

Using a **single unified tool** rather than separate `query_historical` and `query_forecast` tools simplifies the agent's reasoning — Claude can query any date range without knowing in advance whether it falls in the historical or forecast window.

### 5.3 LLM: Claude Sonnet

| Parameter | Value |
|---|---|
| Model | `claude-sonnet-4-6` |
| Temperature | 0 (deterministic, factual) |
| Max tokens | 1,024 |
| Framework | LangChain + LangGraph `create_react_agent` |
| Multi-turn | Yes — last 20 messages retained per session |

The system prompt instructs Claude to always call the tool before answering, express values in GWh for readability, clearly flag forecast vs. actual data, and keep answers to 3–5 sentences.

### 5.4 Web UI: Streamlit

The Streamlit app (`agent/app.py`) provides:

- **Dark-themed chat interface** using `st.chat_message` with user and agent avatars
- **Sidebar** with dataset stats, model metadata, and one-click suggestion buttons for 6 common questions
- **Model performance strip** showing MAE, RMSE, MAPE, and 2025 peak forecast at the top of every session
- **Session state** for multi-turn conversation history
- **API key handling** via environment variable, Streamlit secrets, or sidebar text input
- **Cached agent loading** via `@st.cache_resource` — Prophet model and forecast CSV loaded once per session

---

## 6. 2025 Forecast Highlights

| Metric | Value |
|---|---|
| **Mean daily demand** | 463,781 MWh |
| **Peak day** | July 23, 2025 — **564,294 MWh** |
| **Lowest day** | April 20, 2025 — 378,577 MWh |
| **Summer 2025 avg** | 529,625 MWh/day (Jun–Aug) |
| **Winter 2025 avg** | ~480,000 MWh/day (Dec–Feb, est.) |
| **YoY vs 2024** | Broadly flat to slight decline (-0.3%) |

The 2025 forecast shows demand broadly in line with 2024 levels. The model does not project aggressive growth within the 2-year horizon because the 2019–2023 training data reflects a moderate trend — data centre and EV demand acceleration evident in 2024 would require retraining with updated data to propagate fully into the forecast.

---

## 7. File Structure

```
demand-forecasting-agent/
├── data/
│   ├── raw/electricity_demand_raw.csv          # 52,608 hourly rows from EIA API
│   └── processed/electricity_demand_clean.csv  # 52,318 cleaned daily rows
├── docs/
│   ├── 01_demand_over_time.png                 # EDA: full time series
│   ├── 02_monthly_seasonality.png              # EDA: monthly avg + std
│   ├── 03_weekly_pattern.png                   # EDA: day-of-week + heatmap
│   ├── 04_year_over_year.png                   # EDA: YoY comparison
│   ├── 05_forecast_plot.png                    # Prophet forecast chart
│   ├── 06_components_plot.png                  # Prophet components
│   ├── 07_2024_validation.png                  # Actual vs forecast 2024
│   ├── forecast_output.csv                     # Full Prophet forecast dataframe
│   ├── sample_queries.txt                      # 5 example Q&A pairs
│   └── project_report.md                       # This report
├── src/
│   ├── download_and_clean.py                   # EIA download + cleaning pipeline
│   ├── eda.py                                  # EDA and visualisation script
│   ├── prophet_forecast.py                     # Prophet model training + evaluation
│   └── prophet_model.json                      # Serialised trained model (329 KB)
├── agent/
│   ├── forecasting_agent.py                    # LangChain agent + CLI
│   └── app.py                                  # Streamlit web UI
├── notebooks/                                  # Jupyter notebooks (exploration)
├── requirements.txt
└── README.md
```

---

## 8. Next Steps

### 8.1 Multi-Region Expansion

The current model targets the US48 aggregate. Extending to individual balancing authorities (ERCOT, PJM, MISO, CAISO, NYISO, SPP) would allow regional operators to use the same agent for their specific grid. The EIA API supports all major BAs via the same endpoint — only the `facets[respondent][]` parameter changes.

### 8.2 Real-Time EIA API Integration

Currently the data is a static snapshot (2019–2024). Integrating a scheduled daily pull from the EIA API would keep the forecast rolling. A cron job running `src/download_and_clean.py` with a 24-hour lookback followed by model retraining would enable:

- Rolling 365-day refit as new actuals arrive
- Automatic detection of trend changepoints (e.g., new industrial load or EV charging peaks)
- Drift alerting when actual demand deviates from forecast by more than 1 standard deviation

### 8.3 Weather Feature Integration

Electricity demand has a strong non-linear relationship with temperature (cooling degree days in summer, heating degree days in winter). Adding NOAA temperature data as an external regressor in Prophet via `model.add_regressor('temperature')` could reduce MAPE from ~4% to ~2–3%.

### 8.4 Multi-Model Ensemble

Combining Prophet with an XGBoost model trained on lagged features and calendar variables through a simple stacking ensemble typically improves accuracy by 15–25% on short-horizon (1–7 day) forecasts. The agent tool could be extended to route short-horizon questions to the ensemble model and long-horizon questions to Prophet.

### 8.5 Anomaly Detection and Alerts

The agent could proactively flag when the latest actual demand deviates significantly from the forecast — a useful signal for grid operators managing reserve margins. This would involve adding a second tool, `check_recent_anomaly`, that compares the last 7 days of actuals against the Prophet prediction interval.

### 8.6 Deployment

For production deployment:

- **Containerise** the app with Docker (Dockerfile + docker-compose)
- **Deploy** to AWS ECS, Google Cloud Run, or Azure Container Apps
- **Secure** the Anthropic API key via a secrets manager (AWS Secrets Manager / GCP Secret Manager)
- **Monitor** LLM costs and latency with LangSmith tracing

---

*Report generated: May 2026 | Model trained: 2019–2023 | Evaluated on: 2024 holdout*
