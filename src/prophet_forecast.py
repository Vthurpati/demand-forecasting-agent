"""
Prophet-based electricity demand forecasting.
Reads  : data/processed/electricity_demand_clean.csv
Outputs: docs/forecast_output.csv
         docs/05_forecast_plot.png
         docs/06_components_plot.png
         docs/07_2024_validation.png
         src/prophet_model.json
"""

import os
import sys
import subprocess
import warnings
warnings.filterwarnings("ignore")

# ── 1. SETUP ───────────────────────────────────────────────────────────────────
def ensure_package(pkg, import_name=None):
    name = import_name or pkg
    try:
        __import__(name)
    except ImportError:
        print(f"Installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

ensure_package("prophet")
ensure_package("holidays")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates

from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 54)
print("  PROPHET ELECTRICITY DEMAND FORECASTING")
print("=" * 54)

CLEAN_PATH   = "data/processed/electricity_demand_clean.csv"
DOCS_DIR     = "docs"
MODEL_PATH   = "src/prophet_model.json"
os.makedirs(DOCS_DIR, exist_ok=True)

# ── 2. DATA PREP ───────────────────────────────────────────────────────────────
print("\n[1/7] Loading and resampling data ...")

df_raw = pd.read_csv(CLEAN_PATH, parse_dates=["ds"])
df_raw["ds"] = pd.to_datetime(df_raw["ds"], utc=True)
df_raw = df_raw.sort_values("ds").reset_index(drop=True)

# Resample hourly -> daily average; strip timezone for Prophet compatibility
daily = (
    df_raw
    .set_index("ds")["y"]
    .resample("D")
    .mean()
    .reset_index()
)
daily["ds"] = daily["ds"].dt.tz_localize(None)   # Prophet requires tz-naive
daily.rename(columns={"y": "y"}, inplace=True)   # already named correctly

print(f"  Hourly rows : {len(df_raw):,}")
print(f"  Daily rows  : {len(daily):,}")
print(f"  Date range  : {daily['ds'].min().date()}  ->  {daily['ds'].max().date()}")

# ── 3. ANOMALY HANDLING (holidays dataframe) ───────────────────────────────────
print("\n[2/7] Building anomaly / holiday dataframe ...")

covid_dates = pd.date_range("2020-03-15", "2020-06-30", freq="D")
anomalies = pd.DataFrame({
    "holiday":         "covid_lockdown",
    "ds":              covid_dates,
    "lower_window":    0,
    "upper_window":    1,
})
print(f"  COVID lockdown window: {covid_dates[0].date()} -> {covid_dates[-1].date()}  ({len(covid_dates)} days)")

# ── 4. MODEL CONFIG ────────────────────────────────────────────────────────────
print("\n[3/7] Configuring Prophet model ...")

model = Prophet(
    yearly_seasonality      = True,
    weekly_seasonality      = True,
    daily_seasonality       = False,
    seasonality_mode        = "multiplicative",
    changepoint_prior_scale = 0.05,
    holidays                = anomalies,
    holidays_prior_scale    = 10.0,
)
model.add_country_holidays(country_name="US")
print("  yearly_seasonality      : True")
print("  weekly_seasonality      : True")
print("  daily_seasonality       : False")
print("  seasonality_mode        : multiplicative")
print("  changepoint_prior_scale : 0.05")
print("  US country holidays     : added")
print("  Custom anomaly period   : covid_lockdown")

# ── 5. TRAIN / TEST SPLIT ──────────────────────────────────────────────────────
print("\n[4/7] Splitting train / test ...")

train = daily[daily["ds"] < "2024-01-01"].copy()
test  = daily[daily["ds"] >= "2024-01-01"].copy()

print(f"  Train: {train['ds'].min().date()}  ->  {train['ds'].max().date()}  ({len(train):,} days)")
print(f"  Test : {test['ds'].min().date()}   ->  {test['ds'].max().date()}   ({len(test):,} days)")

# ── 6. FIT & FORECAST ──────────────────────────────────────────────────────────
print("\n[5/7] Fitting model and generating 730-day forecast ...")

model.fit(train)

future   = model.make_future_dataframe(periods=730, freq="D")
forecast = model.predict(future)

# Save forecast CSV
forecast_csv = os.path.join(DOCS_DIR, "forecast_output.csv")
forecast.to_csv(forecast_csv, index=False)
print(f"  Forecast saved -> {forecast_csv}  ({os.path.getsize(forecast_csv)/1024:.1f} KB)")

# ── 7. EVALUATE on 2024 holdout ────────────────────────────────────────────────
print("\n[6/7] Evaluating on 2024 holdout ...")

eval_df = test.merge(
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]],
    on="ds", how="inner"
)

mae  = mean_absolute_error(eval_df["y"], eval_df["yhat"])
rmse = mean_squared_error(eval_df["y"], eval_df["yhat"]) ** 0.5
mape = (((eval_df["y"] - eval_df["yhat"]).abs() / eval_df["y"]) * 100).mean()

print()
print("  +----------------------------------+")
print(f"  |  MAE   : {mae:>10,.0f} MWh       |")
print(f"  |  RMSE  : {rmse:>10,.0f} MWh       |")
print(f"  |  MAPE  : {mape:>10.2f} %          |")
print("  +----------------------------------+")

# ── 8. SAVE OUTPUTS ────────────────────────────────────────────────────────────
print("\n[7/7] Saving plots and model ...")

# ── Plot 5: Prophet built-in forecast chart ────────────────────────────────────
fig5 = model.plot(forecast, uncertainty=True)
fig5.set_size_inches(14, 6)
ax5  = fig5.gca()
ax5.set_title("U.S. Lower 48 Electricity Demand — Prophet Forecast (2019–2025)", fontsize=13)
ax5.set_xlabel("Date")
ax5.set_ylabel("Demand (MWh)")
ax5.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
# Shade the 2024 test region
ax5.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"),
            alpha=0.08, color="green", label="2024 holdout")
ax5.axvline(pd.Timestamp("2024-01-01"), color="green", linestyle="--", linewidth=1, alpha=0.7)
ax5.legend(["Actual", "Forecast", "Uncertainty", "2024 holdout"], loc="upper left",
           frameon=False, fontsize=9)
fig5.tight_layout()
out5 = os.path.join(DOCS_DIR, "05_forecast_plot.png")
fig5.savefig(out5, dpi=150)
plt.close(fig5)
print(f"  Saved -> {out5}")

# ── Plot 6: Components (trend + seasonality) ───────────────────────────────────
fig6 = model.plot_components(forecast)
fig6.set_size_inches(12, 10)
fig6.suptitle("Prophet Model Components — Trend & Seasonality", fontsize=13, y=1.01)
fig6.tight_layout()
out6 = os.path.join(DOCS_DIR, "06_components_plot.png")
fig6.savefig(out6, dpi=150, bbox_inches="tight")
plt.close(fig6)
print(f"  Saved -> {out6}")

# ── Plot 7: 2024 actual vs predicted ──────────────────────────────────────────
fig7, ax7 = plt.subplots(figsize=(14, 5))

ax7.plot(eval_df["ds"], eval_df["y"]    / 1000, color="#2c7bb6", linewidth=1.6, label="Actual 2024")
ax7.plot(eval_df["ds"], eval_df["yhat"] / 1000, color="#d7191c", linewidth=1.6,
         linestyle="--", label="Prophet Forecast")
ax7.fill_between(eval_df["ds"],
                 eval_df["yhat_lower"] / 1000,
                 eval_df["yhat_upper"] / 1000,
                 alpha=0.18, color="#d7191c", label="80% confidence interval")

ax7.xaxis.set_major_locator(mdates.MonthLocator())
ax7.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax7.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}k"))
ax7.set_title("2024 Holdout Validation — Actual vs Prophet Forecast", fontsize=13)
ax7.set_xlabel("Month (2024)")
ax7.set_ylabel("Daily Avg Demand (GWh)")

# Metrics annotation box
textstr = f"MAE  = {mae/1000:,.1f} GWh\nRMSE = {rmse/1000:,.1f} GWh\nMAPE = {mape:.2f}%"
props   = dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85, edgecolor="gray")
ax7.text(0.01, 0.97, textstr, transform=ax7.transAxes, fontsize=9,
         verticalalignment="top", bbox=props)

ax7.legend(frameon=False, fontsize=9)
fig7.tight_layout()
out7 = os.path.join(DOCS_DIR, "07_2024_validation.png")
fig7.savefig(out7, dpi=150)
plt.close(fig7)
print(f"  Saved -> {out7}")

# ── Save model JSON ───────────────────────────────────────────────────────────
with open(MODEL_PATH, "w") as f:
    f.write(model_to_json(model))
print(f"  Model saved -> {MODEL_PATH}  ({os.path.getsize(MODEL_PATH)/1024:.1f} KB)")

# ── Final summary ─────────────────────────────────────────────────────────────
print()
print("=" * 54)
print("  FORECAST SUMMARY")
print("=" * 54)
print(f"  Training period : {train['ds'].min().date()}  ->  {train['ds'].max().date()}")
print(f"  Forecast horizon: 730 days (through end of 2025)")
print(f"  MAE             : {mae:>10,.0f} MWh  ({mae/daily['y'].mean()*100:.2f}% of mean)")
print(f"  RMSE            : {rmse:>10,.0f} MWh  ({rmse/daily['y'].mean()*100:.2f}% of mean)")
print(f"  MAPE            : {mape:>10.2f} %")

# 2025 forecast summary
fc_2025 = forecast[(forecast["ds"] >= "2025-01-01") & (forecast["ds"] <= "2025-12-31")]
print()
print("  2025 forecast (daily avg demand):")
print(f"    Mean   : {fc_2025['yhat'].mean():>10,.0f} MWh")
print(f"    Min    : {fc_2025['yhat'].min():>10,.0f} MWh  ({fc_2025.loc[fc_2025['yhat'].idxmin(), 'ds'].strftime('%b %d')})")
print(f"    Max    : {fc_2025['yhat'].max():>10,.0f} MWh  ({fc_2025.loc[fc_2025['yhat'].idxmax(), 'ds'].strftime('%b %d')})")
print("=" * 54)
print("\nDone.")
