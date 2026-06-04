"""
Exploratory Data Analysis for US Lower 48 hourly electricity demand.
Reads  : data/processed/electricity_demand_clean.csv
Outputs: docs/01_demand_over_time.png
         docs/02_monthly_seasonality.png
         docs/03_weekly_pattern.png
         docs/04_year_over_year.png
"""

import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns

# ── style ──────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.dpi":      150,
    "figure.facecolor": "white",
    "axes.facecolor":  "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family":     "sans-serif",
    "axes.titlesize":  14,
    "axes.labelsize":  11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

CLEAN_PATH = "data/processed/electricity_demand_clean.csv"
DOCS_DIR   = "docs"
os.makedirs(DOCS_DIR, exist_ok=True)

MONTH_LABELS = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]
DOW_LABELS   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

# ── load ───────────────────────────────────────────────────────────────────────
print("Loading data ...")
df = pd.read_csv(CLEAN_PATH, parse_dates=["ds"])
df["ds"] = pd.to_datetime(df["ds"], utc=True)
df.sort_values("ds", inplace=True)
df.reset_index(drop=True, inplace=True)

# convenience time columns
df["year"]  = df["ds"].dt.year
df["month"] = df["ds"].dt.month
df["dow"]   = df["ds"].dt.dayofweek   # 0=Mon
df["hour"]  = df["ds"].dt.hour
df["date"]  = df["ds"].dt.date

print(f"Loaded {len(df):,} rows  |  {df['year'].min()} - {df['year'].max()}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Demand over time  (daily average to reduce clutter)
# ─────────────────────────────────────────────────────────────────────────────
print("Generating plot 1: demand over time ...")

daily = df.groupby("date")["y"].mean().reset_index()
daily["date"] = pd.to_datetime(daily["date"])

# 30-day rolling mean for trend line
daily["rolling"] = daily["y"].rolling(30, center=True, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(14, 5))
ax.fill_between(daily["date"], daily["y"], alpha=0.25, color="#4C72B0", label="Daily avg demand")
ax.plot(daily["date"], daily["rolling"], color="#C44E52", linewidth=1.8,
        label="30-day rolling mean")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
ax.set_title("U.S. Lower 48 Electricity Demand Over Time (2019-2024)")
ax.set_xlabel("Date")
ax.set_ylabel("Demand (MWh)")
ax.legend(frameon=False)
fig.tight_layout()
out1 = os.path.join(DOCS_DIR, "01_demand_over_time.png")
fig.savefig(out1)
plt.close(fig)
print(f"  Saved -> {out1}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Monthly seasonality
# ─────────────────────────────────────────────────────────────────────────────
print("Generating plot 2: monthly seasonality ...")

monthly_stats = df.groupby("month")["y"].agg(["mean","std"]).reset_index()
monthly_stats["lower"] = monthly_stats["mean"] - monthly_stats["std"]
monthly_stats["upper"] = monthly_stats["mean"] + monthly_stats["std"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(monthly_stats["month"], monthly_stats["mean"],
              color=sns.color_palette("coolwarm", 12), edgecolor="white", width=0.7)
ax.errorbar(monthly_stats["month"], monthly_stats["mean"],
            yerr=monthly_stats["std"], fmt="none", color="gray",
            capsize=4, linewidth=1.2, label="+/- 1 std dev")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(MONTH_LABELS)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
ax.set_title("Average Monthly Electricity Demand (2019-2024)")
ax.set_xlabel("Month")
ax.set_ylabel("Average Demand (MWh)")
ax.legend(frameon=False)

# annotate peak and trough
peak_m  = monthly_stats.loc[monthly_stats["mean"].idxmax()]
trough_m = monthly_stats.loc[monthly_stats["mean"].idxmin()]
ax.annotate(f"Peak\n{MONTH_LABELS[int(peak_m['month'])-1]}",
            xy=(peak_m["month"], peak_m["mean"]),
            xytext=(peak_m["month"], peak_m["mean"] + 18000),
            ha="center", fontsize=8, color="#C44E52",
            arrowprops=dict(arrowstyle="-", color="#C44E52", lw=1))
ax.annotate(f"Trough\n{MONTH_LABELS[int(trough_m['month'])-1]}",
            xy=(trough_m["month"], trough_m["mean"]),
            xytext=(trough_m["month"], trough_m["mean"] - 28000),
            ha="center", fontsize=8, color="#4C72B0",
            arrowprops=dict(arrowstyle="-", color="#4C72B0", lw=1))
fig.tight_layout()
out2 = os.path.join(DOCS_DIR, "02_monthly_seasonality.png")
fig.savefig(out2)
plt.close(fig)
print(f"  Saved -> {out2}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Weekly pattern (day-of-week × hour heatmap + bar summary)
# ─────────────────────────────────────────────────────────────────────────────
print("Generating plot 3: weekly pattern ...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 3a — bar: average demand by day of week
dow_means = df.groupby("dow")["y"].mean()
colors = ["#4C72B0"]*5 + ["#C44E52"]*2      # weekday vs weekend
axes[0].bar(dow_means.index, dow_means.values, color=colors, edgecolor="white", width=0.65)
axes[0].set_xticks(range(7))
axes[0].set_xticklabels(DOW_LABELS)
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
axes[0].set_title("Avg Demand by Day of Week")
axes[0].set_ylabel("Average Demand (MWh)")
# legend patch
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#4C72B0", label="Weekday"),
                   Patch(facecolor="#C44E52", label="Weekend")]
axes[0].legend(handles=legend_elements, frameon=False, fontsize=9)

# 3b — heatmap: hour × day-of-week
pivot = df.groupby(["dow", "hour"])["y"].mean().unstack("hour")
pivot.index = DOW_LABELS
sns.heatmap(pivot / 1000, ax=axes[1], cmap="YlOrRd",
            cbar_kws={"label": "Avg Demand (GWh)", "shrink": 0.8},
            linewidths=0.3, linecolor="white")
axes[1].set_title("Avg Demand Heatmap: Hour x Day of Week")
axes[1].set_xlabel("Hour of Day (UTC)")
axes[1].set_ylabel("")
axes[1].tick_params(axis="y", rotation=0)

fig.tight_layout()
out3 = os.path.join(DOCS_DIR, "03_weekly_pattern.png")
fig.savefig(out3)
plt.close(fig)
print(f"  Saved -> {out3}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4 — Year-over-year comparison
# ─────────────────────────────────────────────────────────────────────────────
print("Generating plot 4: year-over-year comparison ...")

# Use day-of-year as x-axis; plot each year as a separate line
df["doy"] = df["ds"].dt.dayofyear
yoy = df.groupby(["year", "doy"])["y"].mean().reset_index()

years  = sorted(yoy["year"].unique())
colors = sns.color_palette("tab10", len(years))

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# 4a — YoY daily average lines
for yr, col in zip(years, colors):
    sub = yoy[yoy["year"] == yr]
    axes[0].plot(sub["doy"], sub["y"] / 1000, label=str(yr), color=col, linewidth=1.2, alpha=0.85)
axes[0].set_title("Year-over-Year Daily Avg Demand")
axes[0].set_xlabel("Day of Year")
axes[0].set_ylabel("Avg Demand (GWh)")
axes[0].legend(title="Year", frameon=False, fontsize=9)

# 4b — Monthly average per year (grouped bar chart)
monthly_yr = df.groupby(["year", "month"])["y"].mean().reset_index()
width = 0.13
x = np.arange(1, 13)
for i, (yr, col) in enumerate(zip(years, colors)):
    sub = monthly_yr[monthly_yr["year"] == yr]
    axes[1].bar(x + i * width - (len(years)-1)*width/2,
                sub["y"] / 1000, width=width, label=str(yr), color=col, alpha=0.85)
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(MONTH_LABELS)
axes[1].set_title("Monthly Avg Demand by Year")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Avg Demand (GWh)")
axes[1].legend(title="Year", frameon=False, fontsize=9, ncol=2)

fig.tight_layout()
out4 = os.path.join(DOCS_DIR, "04_year_over_year.png")
fig.savefig(out4)
plt.close(fig)
print(f"  Saved -> {out4}")

# ─────────────────────────────────────────────────────────────────────────────
# KEY STATS
# ─────────────────────────────────────────────────────────────────────────────
peak_row   = df.loc[df["y"].idxmax()]
lowest_row = df.loc[df["y"].idxmin()]

print()
print("==============================================")
print("  KEY STATISTICS")
print("==============================================")
print(f"  Total hourly records : {len(df):,}")
print(f"  Date range           : {df['ds'].min().date()}  ->  {df['ds'].max().date()}")
print(f"  Min demand           : {df['y'].min():>12,.0f} MWh")
print(f"  Max demand           : {df['y'].max():>12,.0f} MWh")
print(f"  Mean demand          : {df['y'].mean():>12,.0f} MWh")
print(f"  Median demand        : {df['y'].median():>12,.0f} MWh")
print(f"  Std deviation        : {df['y'].std():>12,.0f} MWh")
print(f"  Peak demand date     : {peak_row['ds']}  ({peak_row['y']:,.0f} MWh)")
print(f"  Lowest demand date   : {lowest_row['ds']}  ({lowest_row['y']:,.0f} MWh)")
print()
print("  Avg demand by year:")
for yr, grp in df.groupby("year"):
    print(f"    {yr}: {grp['y'].mean():>10,.0f} MWh  (peak: {grp['y'].max():,.0f})")
print("==============================================")
print()
print("All plots saved to docs/")
