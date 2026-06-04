# User Guide — U.S. Electricity Demand Forecasting Agent

**Version:** 1.0 | **Data:** EIA US48, 2019–2024 (actuals) + 2025 (Prophet forecast)

---

## What Is This?

An AI-powered chat assistant that answers natural-language questions about U.S. electricity demand for the Lower 48 states. It combines a trained Prophet forecasting model with Claude Sonnet so you can ask questions in plain English and get back specific numbers, dates, and trend context — no spreadsheets needed.

---

## How to Run

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10+ (Anaconda) | Run `python --version` to check |
| Anthropic API key | Free tier available at [console.anthropic.com](https://console.anthropic.com) |
| Dependencies installed | `pip install -r requirements.txt` |

### Step 1 — Set your API key

**Windows (Command Prompt):**
```
set ANTHROPIC_API_KEY=sk-ant-your-key-here
```

**Windows (PowerShell):**
```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-your-key-here"
```

**Mac / Linux:**
```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### Step 2 — Launch the web app

```bash
cd demand-forecasting-agent
streamlit run agent/app.py
```

Your browser will open automatically at `http://localhost:8501`.

### Step 3 — Or use the command-line interface

```bash
cd demand-forecasting-agent
python agent/forecasting_agent.py
```

Type questions at the `You:` prompt. Type `help` for examples, `quit` to exit.

---

## What the App Can Answer

The agent has access to two data sources merged into one:

| Data | Period | Type |
|---|---|---|
| EIA hourly actuals (resampled daily) | 2019-01-01 → 2024-12-31 | Historical measurements |
| Prophet model forecast | 2025-01-01 → 2025-12-30 | AI prediction with confidence intervals |

For every query it returns:
- **Average daily demand** (MWh) over the period
- **Peak demand** — highest day and its date
- **Lowest demand** — lowest day and its date
- **80% confidence interval** (forecast periods only)
- **Year-over-year comparison** against the same window one year earlier (where data exists)

---

## 10 Example Questions and Expected Answers

---

**Q1. What will electricity demand be in August 2025?**

> August 2025 is forecast at an average of **540,747 MWh/day**. The peak is expected on
> August 6 at 555,254 MWh, and the lowest day should be around 502,002 MWh on August 31.
> The 80% confidence interval for the month is roughly 512,000 – 570,000 MWh/day.

---

**Q2. When is peak demand expected in summer 2025?**

> The peak for summer 2025 (June–August) is forecast on **July 23, 2025** at **564,294 MWh**.
> The full summer averages 529,625 MWh/day. Summer peaks are driven by air conditioning load
> and late July consistently shows the highest grid stress.

---

**Q3. How much has demand grown since 2019?**

> Annual average demand rose from **458,274 MWh/day in 2019** to **476,171 MWh/day in 2024**
> — an increase of **+3.9% over five years** (~0.8%/year). 2024 is the highest year on record,
> consistent with data centre and EV adoption driving load growth.

---

**Q4. What was the lowest electricity demand day in 2020?**

> The lowest day in 2020 was **April 5, 2020 at 352,215 MWh** — a record low for the
> dataset. This was during the first wave of COVID-19 lockdowns when commercial, industrial,
> and office load collapsed simultaneously. The 2020 annual mean was 443,355 MWh/day,
> making this day about 20% below normal.

---

**Q5. Compare summer 2024 vs summer 2023 demand.**

> Summer 2024 (Jun–Aug) averaged **546,458 MWh/day**, up **2.9%** from summer 2023's
> 530,803 MWh/day. The 2024 peak was 586,401 MWh on July 17, versus 576,983 MWh on
> August 15 in 2023. Both summers saw heat-driven peaks, but 2024's overall floor was
> consistently higher.

---

**Q6. What was demand during the COVID lockdown period?**

> During the COVID lockdown window (March 15 – June 30, 2020), average daily demand was
> **412,887 MWh** — **3.8% below** the same period in 2019 (429,302 MWh/day).
> The hardest hit day was April 5, 2020 at just 352,215 MWh.

---

**Q7. What was the Q1 2021 electricity demand? Was there anything unusual?**

> Q1 2021 (January–March) averaged **446,045 MWh/day**, which was 3.9% above Q1 2020.
> The peak day was **February 15, 2021 at 527,476 MWh** — driven by the historic
> Texas winter storm (Winter Storm Uri), which caused extreme heating load across
> the southern grid.

---

**Q8. What is the forecast for January 2025?**

> January 2025 is forecast at an average of **468,729 MWh/day**. The peak is projected
> on January 20 at 490,349 MWh, and the lowest day is January 1 at 428,078 MWh
> (holiday demand dip). The 80% confidence interval is 443,000 – 495,000 MWh/day.

---

**Q9. What was 2023's annual electricity demand?**

> Calendar year 2023 averaged **464,408 MWh/day** across 365 days — about 1.6% below
> 2022's 471,834 MWh/day average. The 2023 peak was **576,983 MWh on August 15**
> (summer heat wave), and the lowest day was 380,532 MWh on April 9.

---

**Q10. What is December 2024 electricity demand?**

> December 2024 averaged **473,918 MWh/day**, peaking on December 6 at 520,753 MWh
> (early cold spell). This is **4.7% higher** than December 2023's 452,578 MWh/day,
> one of the larger year-over-year winter demand increases in the dataset.

---

## Tips for Best Results

- **Be specific about dates:** "August 2025" works better than "next summer"
- **Name the year:** "summer 2024" is clearer than "last summer"
- **Ask for comparisons directly:** "Compare 2023 vs 2022 annual demand"
- **Ask follow-ups:** The agent remembers the last several turns of conversation
- **Use the sidebar buttons:** The 6 pre-loaded suggestion buttons in the web UI cover the most common query types

---

## Limitations

| Limitation | Detail |
|---|---|
| Forecast horizon | Data ends 2025-12-30; queries beyond that return an out-of-range message |
| Forecast uncertainty | 2025 predictions carry ±40,000 MWh/day uncertainty (80% CI) |
| Historical start | Data begins 2019-01-01; queries before that date are unavailable |
| Granularity | All values are **daily averages** — sub-daily (hourly) peaks are not available through the agent |
| Region | U.S. Lower 48 aggregate only — individual states or grid regions not supported |

---

## Running the Tests

```bash
cd demand-forecasting-agent
python -m pytest tests/test_agent.py -v
```

All 5 test cases (28 individual assertions) verify that the `query_forecast` tool
returns realistic demand values between 300,000 and 700,000 MWh for any queried period.
