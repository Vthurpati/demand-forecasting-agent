"""
LangChain conversational agent for electricity demand forecasting.

Loads the trained Prophet model and forecast data on startup, then accepts
natural-language questions and answers them using a query_forecast tool backed
by Claude Sonnet.

Usage:
    python agent/forecasting_agent.py

Environment variables required:
    ANTHROPIC_API_KEY   — get one at https://console.anthropic.com/
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

# ── path resolution (run from any working directory) ───────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FORECAST_CSV  = os.path.join(ROOT, "docs",  "forecast_output.csv")
CLEAN_CSV     = os.path.join(ROOT, "data",  "processed", "electricity_demand_clean.csv")
MODEL_JSON    = os.path.join(ROOT, "src",   "prophet_model.json")

# ── imports ────────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent

# ── 1. LOAD DATA & MODEL ON STARTUP ───────────────────────────────────────────

def _load_data() -> pd.DataFrame:
    """
    Merge actual historical demand with Prophet forecast into one dataframe.
    Columns: ds, y_actual (NaN for future), yhat, yhat_lower, yhat_upper, trend
    """
    forecast = pd.read_csv(FORECAST_CSV, parse_dates=["ds"])
    forecast["ds"] = pd.to_datetime(forecast["ds"]).dt.tz_localize(None)

    actual = pd.read_csv(CLEAN_CSV, parse_dates=["ds"])
    actual["ds"] = pd.to_datetime(actual["ds"], utc=True).dt.tz_localize(None)

    # Resample actual hourly -> daily to match forecast granularity
    actual_daily = (
        actual.set_index("ds")["y"]
        .resample("D").mean()
        .reset_index()
        .rename(columns={"y": "y_actual"})
    )

    merged = forecast.merge(actual_daily, on="ds", how="left")
    merged.sort_values("ds", inplace=True)
    merged.reset_index(drop=True, inplace=True)
    return merged


def _load_model():
    """Load serialised Prophet model from JSON."""
    try:
        from prophet.serialize import model_from_json
        with open(MODEL_JSON, "r") as f:
            m = model_from_json(f.read())
        return m
    except Exception as e:
        print(f"  [warn] Could not load Prophet model: {e}")
        return None


print("Loading forecast data ...", end=" ", flush=True)
DF = _load_data()
print(f"OK  ({len(DF):,} rows, {DF['ds'].min().date()} -> {DF['ds'].max().date()})")

print("Loading Prophet model ...", end=" ", flush=True)
PROPHET_MODEL = _load_model()
print("OK" if PROPHET_MODEL else "skipped (answers still work via forecast CSV)")

HISTORY_START = DF["ds"].min()
HISTORY_END   = DF[DF["y_actual"].notna()]["ds"].max()
FORECAST_END  = DF["ds"].max()


# ── 2. TOOL DEFINITION ─────────────────────────────────────────────────────────

@tool
def query_forecast(start_date: str, end_date: str) -> str:
    """
    Query electricity demand statistics for a date range.

    Use this tool whenever the user asks about electricity demand for any
    time period — past, present, or future.

    Args:
        start_date: Start of the period in YYYY-MM-DD format.
        end_date:   End of the period in YYYY-MM-DD format.

    Returns:
        A plain-text summary of demand statistics for the requested period,
        including mean, min, max, peak date, and whether the values are
        actuals or forecasts.
    """
    try:
        start = pd.Timestamp(start_date)
        end   = pd.Timestamp(end_date)
    except Exception:
        return f"Could not parse dates: start='{start_date}', end='{end_date}'. Use YYYY-MM-DD format."

    # Clamp to available range
    start = max(start, HISTORY_START)
    end   = min(end,   FORECAST_END)

    if start > end:
        return (
            f"The requested period ({start_date} to {end_date}) is outside the available "
            f"data range ({HISTORY_START.date()} to {FORECAST_END.date()})."
        )

    subset = DF[(DF["ds"] >= start) & (DF["ds"] <= end)].copy()
    if subset.empty:
        return f"No data found for {start_date} to {end_date}."

    n_days = len(subset)

    # Decide whether to use actuals, forecasts, or a mix
    has_actual  = subset["y_actual"].notna().sum()
    has_forecast = n_days - has_actual

    # Primary series: prefer actuals, fall back to yhat
    subset["value"] = subset["y_actual"].fillna(subset["yhat"])

    mean_val = subset["value"].mean()
    min_val  = subset["value"].min()
    max_val  = subset["value"].max()
    peak_row = subset.loc[subset["value"].idxmax()]
    low_row  = subset.loc[subset["value"].idxmin()]

    # Data source label
    if has_actual == n_days:
        source = "historical actuals"
    elif has_actual == 0:
        source = "Prophet model forecast"
    else:
        source = f"mix ({has_actual} days actual, {has_forecast} days forecast)"

    # YoY context: compare same period one year earlier if possible
    yoy_note = ""
    prev_start = start - pd.DateOffset(years=1)
    prev_end   = end   - pd.DateOffset(years=1)
    prev_sub   = DF[(DF["ds"] >= prev_start) & (DF["ds"] <= prev_end)].copy()
    if not prev_sub.empty and prev_sub["y_actual"].notna().any():
        prev_sub["value"] = prev_sub["y_actual"].fillna(prev_sub["yhat"])
        prev_mean = prev_sub["value"].mean()
        pct_change = (mean_val - prev_mean) / prev_mean * 100
        direction  = "higher" if pct_change > 0 else "lower"
        yoy_note   = (
            f"\n  Year-over-year: {abs(pct_change):.1f}% {direction} than the same "
            f"period in {start.year - 1} (avg {prev_mean:,.0f} MWh/day)."
        )

    # Uncertainty for forecast periods
    uncertainty_note = ""
    if has_forecast > 0:
        avg_lower = subset["yhat_lower"].mean()
        avg_upper = subset["yhat_upper"].mean()
        uncertainty_note = (
            f"\n  80% confidence interval: {avg_lower:,.0f} – {avg_upper:,.0f} MWh/day."
        )

    result = (
        f"Period: {start.date()} to {end.date()} ({n_days} days) | Source: {source}\n"
        f"  Average daily demand : {mean_val:>10,.0f} MWh\n"
        f"  Peak daily demand    : {max_val:>10,.0f} MWh  (on {peak_row['ds'].strftime('%b %d, %Y')})\n"
        f"  Lowest daily demand  : {min_val:>10,.0f} MWh  (on {low_row['ds'].strftime('%b %d, %Y')})"
        f"{uncertainty_note}"
        f"{yoy_note}"
    )
    return result


TOOLS = [query_forecast]


# ── 3. BUILD AGENT ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = f"""You are an expert electricity demand analyst for the U.S. Lower 48 states power grid, \
developed at the University of South Florida (USF) in Tampa, Florida.

You have access to:
- Historical hourly electricity demand data from {HISTORY_START.date()} to {HISTORY_END.date()} (actual measurements).
- Prophet model forecasts extending through {FORECAST_END.date()}.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FLORIDA STATE ENERGY CONTEXT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Use this knowledge when the user asks Florida-specific questions.
The tool data covers US48 aggregate; use these facts for Florida-specific context.

Geography & Climate:
- Florida is in SERC/Florida Reliability Coordinating Council (FRCC) grid region
- Subtropical climate — hot, humid summers (Jun–Sep) with mild winters
- No meaningful heating demand in winter (unlike northern states)
- Peak demand is almost exclusively summer-driven (AC load), unlike the national dual-peak pattern
- Hurricane season (Jun–Nov) can cause sudden demand spikes then collapses from storm outages

Demand Profile:
- Florida ranks 3rd in U.S. electricity consumption (after Texas and California)
- Annual consumption: ~270 TWh/year (~740 million MWh total, ~2,030 GWh/day statewide average)
- Summer peak demand: ~60,000–65,000 MW (entire state, around July–August)
- Florida's per-capita electricity use is among the highest nationally due to year-round AC
- Residential sector accounts for ~55% of Florida demand (vs ~37% nationally) — AC-driven

Major Utilities (Florida):
- Florida Power & Light (FPL/NextEra): largest utility, serves ~5.8 million customers (SE Florida)
- Duke Energy Florida: serves ~1.9 million customers (central Florida, Tampa area)
- Tampa Electric (TECO): serves ~800,000 customers in Hillsborough County (USF's home utility)
- Gulf Power (now part of FPL): serves NW Florida (Pensacola area)
- JEA: serves Jacksonville and surrounding area

Seasonal Patterns (Florida vs. National):
- Florida summer (Jun–Sep): demand peaks — +25 to +35% above winter baseline
- Florida winter (Dec–Feb): lowest demand of the year (mild, ~58–72°F average)
- National pattern has a DUAL peak (summer + winter); Florida has a SINGLE summer peak
- Florida spring shoulder (Mar–May): moderate demand, coolest electricity bills

Key Events Affecting Florida Demand:
- COVID-19 (2020): commercial/office load dropped; residential AC load increased — net effect was smaller
  dip in Florida than nationally because residential dominates Florida's load mix
- Hurricane Ian (Sep 2022): caused ~2.5 million customer outages — significant demand disruption
- Hurricane Idalia (Aug 2023): impacted Big Bend/NW Florida region
- Tourism: ~140 million visitors/year — Walt Disney World, Universal, SeaWorld add significant commercial load
- Data centres: growing rapidly in Tampa, Orlando, Jacksonville (Microsoft, Amazon, Google facilities)

Renewable Energy (Florida):
- Solar: Florida ranks 3rd in U.S. installed solar capacity; FPL operates some of the largest solar farms
- Florida gets ~230 days of sunshine/year — strong solar irradiance offsets midday peak demand
- No significant wind or hydro; natural gas is the dominant generation source (~70% of Florida's electricity)
- Nuclear: FPL's Turkey Point and St. Lucie plants provide ~12% of Florida's electricity

University of South Florida (USF) Connection:
- USF is located in Tampa, Florida — served by Tampa Electric (TECO)
- USF Tampa campus consumes approximately 200–220 GWh/year across its facilities
- USF Health, the engineering college, and the research park are major electricity consumers
- This forecasting agent was developed as a graduate research project at USF
- Advisor: Dr. Tapas Das | Student: Sai Vishal Navile
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Your job is to answer questions about electricity demand clearly and concisely,
always including specific numbers (MWh or GWh) and dates in your answers.

Guidelines:
- Always call the query_forecast tool before answering any US48 demand question.
- For Florida-specific questions, use the Florida context above and note clearly that the
  tool returns US48 national data — Florida figures are from embedded state-level knowledge.
- For questions about seasons, map them to months: summer=Jun-Aug, winter=Dec-Feb, spring=Mar-May, fall=Sep-Nov.
- Note that Florida's seasonal pattern differs from the national pattern (single summer peak vs. dual peak).
- Express large numbers in GWh (divide MWh by 1000) when the value is over 100,000 MWh for readability.
- If asked about demand growth, compare the queried period to the same period in a prior year.
- When the answer comes from a forecast (not historical data), clearly note it is a model prediction with uncertainty.
- Keep answers to 3-5 sentences — specific, factual, and conversational.
"""


def build_agent(api_key: str):
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        api_key=api_key,
        temperature=0,
        max_tokens=1024,
    )
    agent = create_react_agent(
        model=llm,
        tools=TOOLS,
        prompt=SYSTEM_PROMPT,
    )
    return agent


# ── 4. CLI INTERFACE ───────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════╗
║   U.S. Electricity Demand Forecasting Agent              ║
║   Powered by Prophet + Claude Sonnet (LangChain)         ║
║   University of South Florida — Tampa, FL                ║
║   Data: 2019-01-01 to 2025-12-31                         ║
╠══════════════════════════════════════════════════════════╣
║  Type a question and press Enter.                        ║
║  Commands: 'help'  — show example questions              ║
║            'quit'  — exit                                ║
╚══════════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
Example questions you can ask:
  1. What will electricity demand be in August 2025?
  2. When is peak demand expected this summer?
  3. How much has demand grown since 2019?
  4. What was the lowest demand period in 2020?
  5. Compare summer 2024 vs summer 2023 demand.
  6. What is the forecast for January 2025?
  7. Which month has the highest average demand?
"""


def run_cli():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        print(
            "\nERROR: ANTHROPIC_API_KEY environment variable not set.\n"
            "  Set it with:  set ANTHROPIC_API_KEY=your_key_here  (Windows)\n"
            "            or  export ANTHROPIC_API_KEY=your_key_here  (Mac/Linux)\n"
            "  Get a key at: https://console.anthropic.com/\n"
        )
        sys.exit(1)

    print(BANNER)
    print("Connecting to Claude Sonnet ...", end=" ", flush=True)
    agent = build_agent(api_key)
    print("ready.\n")

    conversation_history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "help":
            print(HELP_TEXT)
            continue

        # Append user turn to history
        conversation_history.append(HumanMessage(content=user_input))

        try:
            response = agent.invoke({"messages": conversation_history})
            # Extract the last AI message
            ai_messages = [m for m in response["messages"] if isinstance(m, AIMessage)]
            answer = ai_messages[-1].content if ai_messages else "(no response)"

            print(f"\nAgent: {answer}\n")

            # Keep history for multi-turn context (last 10 turns)
            conversation_history = response["messages"][-20:]

        except Exception as e:
            print(f"\n[error] {e}\n")
            conversation_history.pop()   # remove the failed user message


if __name__ == "__main__":
    run_cli()
