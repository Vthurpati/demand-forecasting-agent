# AI-Powered Electricity Demand Forecasting Agent
## Presentation Summary

---

## 1. Project Goal

Build an end-to-end AI system that:
1. **Ingests** real hourly electricity demand data from the U.S. government (EIA)
2. **Forecasts** national demand up to two years ahead using a production-grade model
3. **Answers questions** about demand in plain English through a conversational AI agent
4. **Displays results** in a clean browser-based chat interface — no coding required

**Why it matters:** Grid operators, energy analysts, and policymakers need accurate demand forecasts to plan generation capacity, manage reserves, and price electricity. Traditional tools require spreadsheet expertise. This agent makes forecast data instantly accessible to anyone.

---

## 2. Data Source

| Attribute | Detail |
|---|---|
| **Provider** | U.S. Energy Information Administration (EIA) — federal government open data |
| **API** | EIA Open Data API v2 — `/electricity/rto/region-data/data/` |
| **Region** | US48 — United States Lower 48 states aggregate |
| **Raw granularity** | Hourly demand measurements |
| **Date range** | January 1, 2019 → December 31, 2024 |
| **Raw rows** | 52,608 hourly records |
| **After cleaning** | 52,318 rows (290 outliers removed, 0 missing values) |
| **Demand range** | 304,812 MWh – 689,169 MWh per hour |

**Cleaning pipeline:** Column rename → datetime parsing (UTC) → forward-fill → deduplication → 3σ outlier removal.

---

## 3. Model Choice — Why Prophet?

**Facebook Prophet** was selected over alternatives (ARIMA, XGBoost, LSTM) for four reasons:

| Reason | Detail |
|---|---|
| **Dual seasonality out-of-the-box** | Handles yearly (summer/winter peaks) and weekly (weekday/weekend) cycles natively — no feature engineering |
| **Handles anomalies explicitly** | COVID-19 demand shock registered as a custom holiday regressor, preventing the model from misreading it as a permanent trend decline |
| **Calibrated uncertainty** | Returns 80% confidence intervals automatically — critical for risk-aware planning |
| **Interpretable components** | Trend, yearly seasonality, weekly seasonality, and holiday effects are separately visible and explainable |

**Key model settings:**

```
seasonality_mode        = multiplicative  (seasonal swings scale with trend)
changepoint_prior_scale = 0.05            (conservative — prevents overfitting)
yearly_seasonality      = True
weekly_seasonality      = True
US country holidays     = added
COVID lockdown regressor= 2020-03-15 to 2020-06-30
Forecast horizon        = 730 days
```

**Data resampled** from hourly to daily averages before fitting — improves long-horizon accuracy and reduces noise.

---

## 4. Key Results

### Model Accuracy — 2024 Full-Year Holdout

| Metric | Value | Benchmark |
|---|---|---|
| **MAE** | 20,140 MWh/day | — |
| **RMSE** | 26,907 MWh/day | — |
| **MAPE** | **4.11%** | Industry target: ≤ 5% |
| MAE as % of mean | 4.36% | — |
| RMSE as % of mean | 5.83% | — |

> **A MAPE of 4.11% on a completely held-out full year is within operational tolerance for grid planning.** The model was never shown any 2024 data during training.

### What the Model Learned

- **Trend:** Gradual upward demand growth 2019→2024, with a clear COVID dip in 2020 and re-acceleration from 2022 onward
- **Summer peak:** July/August AC load drives demand ~20% above annual baseline
- **Winter secondary peak:** January heating load creates a secondary ~10% above-baseline peak
- **Weekend drop:** Saturday/Sunday demand is consistently 6–8% below weekday levels
- **Holiday effect:** Thanksgiving and Christmas show the largest single-day demand drops (−8 to −12%)

---

## 5. Agent Architecture

```
┌─────────────────────────────────────────────────────┐
│               Streamlit Web UI / CLI                │
│   • Chat input  • Conversation history              │
│   • Sidebar stats + suggestion buttons              │
└────────────────────┬────────────────────────────────┘
                     │ user question
                     ▼
┌─────────────────────────────────────────────────────┐
│         LangChain ReAct Agent (LangGraph)           │
│         LLM: Claude Sonnet  (temperature=0)         │
│                                                     │
│  1. Reads question                                  │
│  2. Identifies date range                           │
│  3. Calls query_forecast tool                       │
│  4. Formats plain-English answer                    │
└────────────────────┬────────────────────────────────┘
                     │ start_date, end_date
                     ▼
┌─────────────────────────────────────────────────────┐
│            query_forecast Tool                      │
│                                                     │
│  Inputs : start_date (YYYY-MM-DD)                   │
│           end_date   (YYYY-MM-DD)                   │
│                                                     │
│  Data   : forecast_output.csv  (yhat, CI, trend)    │
│           electricity_demand_clean.csv (actuals)    │
│  Logic  : actual y  overrides yhat for 2019–2024    │
│           yhat used for 2025 forecast window        │
│                                                     │
│  Output : mean / peak / lowest demand               │
│           source label (actual vs forecast)         │
│           80% CI band (forecast only)               │
│           year-over-year comparison                 │
└─────────────────────────────────────────────────────┘
```

**Design principle:** One unified tool handles all dates 2019–2025. The tool automatically uses measured actuals where they exist and falls back to the Prophet forecast for future dates — Claude never needs to know which mode it's in.

**Multi-turn memory:** The last 20 LangChain messages are retained per session, enabling follow-up questions like *"What about the same period in 2023?"*

---

## 6. 2025 Forecast Highlights

| Metric | Value | Date |
|---|---|---|
| Annual mean demand | 463,781 MWh/day | — |
| **Peak day** | **564,294 MWh** | **July 23, 2025** |
| Lowest day | 378,577 MWh | April 20, 2025 |
| Summer 2025 avg | 529,625 MWh/day | Jun–Aug |
| Jan 2025 avg | 468,729 MWh/day | — |
| 80% CI (annual) | ±~40,000 MWh/day | — |

**Key observation:** The 2025 forecast is broadly flat vs. 2024 because the training data (2019–2023) reflects moderate growth. The strong 2024 demand surge driven by data centres and EV charging would lift the 2026+ forecast if the model were retrained with 2024 actuals.

---

## 7. Next Steps

| Priority | Initiative | Impact |
|---|---|---|
| 🔴 High | **Real-time EIA API pull** — daily automated data refresh + rolling model refit | Keeps forecast current; captures 2024 growth trend |
| 🔴 High | **Weather regressor** — add NOAA temperature data (cooling/heating degree days) to Prophet | Expected to reduce MAPE from 4.1% → 2–3% |
| 🟡 Medium | **Multi-region expansion** — replicate pipeline for ERCOT, PJM, CAISO, MISO | Enables regional grid operators to use the same agent |
| 🟡 Medium | **Multi-model ensemble** — stack Prophet + XGBoost for short-horizon (1–7 day) accuracy | ~15–25% MAPE improvement on day-ahead forecasts |
| 🟢 Lower | **Anomaly alert tool** — second agent tool that flags when actuals deviate >1σ from forecast | Proactive early warning for grid stress events |
| 🟢 Lower | **Cloud deployment** — Docker + AWS ECS / GCP Cloud Run with secrets manager | Production-ready, accessible to distributed teams |

---

## Quick Reference

| Component | Technology |
|---|---|
| Data ingestion | EIA API v2 + Python `requests` |
| Data cleaning | `pandas` + `numpy` |
| Forecasting model | Facebook `prophet` |
| Evaluation | `scikit-learn` (MAE, RMSE, MAPE) |
| AI agent | `langchain` + `langgraph` |
| LLM | Anthropic Claude Sonnet (`claude-sonnet-4-6`) |
| Web UI | `streamlit` |
| Visualisation | `matplotlib` + `seaborn` |
| Tests | `pytest` |

---

*Prepared by Thurpati Vishal · May 2026*
