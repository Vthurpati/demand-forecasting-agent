"""
Unit tests for the query_forecast tool.

Run with:
    cd demand-forecasting-agent
    python -m pytest tests/test_agent.py -v

Each test verifies:
  - The tool returns a non-empty string response
  - The response contains the expected section headers
  - Parsed demand values (mean, min, max) lie within the realistic
    U.S. Lower 48 range of 300,000 – 700,000 MWh/day
"""

import os
import sys
import re
import pytest

# ── resolve project root ───────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# ── import the tool under test ─────────────────────────────────────────────────
from agent.forecasting_agent import query_forecast   # noqa: E402

# ── constants ──────────────────────────────────────────────────────────────────
MIN_REALISTIC = 300_000   # MWh — absolute floor (COVID spring 2020 was ~304k)
MAX_REALISTIC = 700_000   # MWh — absolute ceiling (never exceeded in dataset)


# ── helpers ────────────────────────────────────────────────────────────────────

def invoke(start: str, end: str) -> str:
    """Call the tool and return the string result."""
    return query_forecast.invoke({"start_date": start, "end_date": end})


def parse_mwh(label: str, text: str) -> float:
    """
    Extract a numeric MWh value from lines like:
      Average daily demand :    446,045 MWh
      Peak daily demand    :    527,476 MWh
      Lowest daily demand  :    376,889 MWh
    """
    pattern = rf"{label}\s*:\s*([\d,]+)\s*MWh"
    match = re.search(pattern, text, re.IGNORECASE)
    assert match, f"Could not find '{label}' in tool response:\n{text}"
    return float(match.group(1).replace(",", ""))


def assert_demand_in_range(value: float, label: str, period: str) -> None:
    assert MIN_REALISTIC <= value <= MAX_REALISTIC, (
        f"{label} for {period} = {value:,.0f} MWh is outside realistic range "
        f"[{MIN_REALISTIC:,} – {MAX_REALISTIC:,}] MWh"
    )


# ── Test Case 1: Historical date range ────────────────────────────────────────

class TestHistoricalDateRange:
    """Q1 2021 — 90 days of cold-season historical actuals."""

    PERIOD = "2021-01-01 to 2021-03-31"

    @pytest.fixture(scope="class")
    def result(self):
        return invoke("2021-01-01", "2021-03-31")

    def test_returns_non_empty_string(self, result):
        assert isinstance(result, str) and len(result) > 20

    def test_source_is_historical(self, result):
        assert "historical actuals" in result.lower(), (
            "Expected 'historical actuals' source label"
        )

    def test_mean_demand_in_range(self, result):
        mean = parse_mwh("Average daily demand", result)
        assert_demand_in_range(mean, "Mean", self.PERIOD)

    def test_peak_demand_in_range(self, result):
        peak = parse_mwh("Peak daily demand", result)
        assert_demand_in_range(peak, "Peak", self.PERIOD)

    def test_lowest_demand_in_range(self, result):
        low = parse_mwh("Lowest daily demand", result)
        assert_demand_in_range(low, "Lowest", self.PERIOD)

    def test_peak_greater_than_mean(self, result):
        mean = parse_mwh("Average daily demand", result)
        peak = parse_mwh("Peak daily demand", result)
        assert peak >= mean, "Peak demand must be >= mean demand"

    def test_mean_greater_than_lowest(self, result):
        mean = parse_mwh("Average daily demand", result)
        low  = parse_mwh("Lowest daily demand", result)
        assert mean >= low, "Mean demand must be >= lowest demand"

    def test_feb_2021_cold_snap_captured(self, result):
        """Feb 15 2021 was a historic cold snap — should appear as peak date."""
        assert "Feb 15, 2021" in result, (
            "Expected the Feb 15 2021 Texas cold snap to be the peak date"
        )


# ── Test Case 2: Forecast date range ──────────────────────────────────────────

class TestForecastDateRange:
    """Summer 2025 — 92 days entirely in the Prophet forecast window."""

    PERIOD = "2025-06-01 to 2025-08-31"

    @pytest.fixture(scope="class")
    def result(self):
        return invoke("2025-06-01", "2025-08-31")

    def test_returns_non_empty_string(self, result):
        assert isinstance(result, str) and len(result) > 20

    def test_source_is_forecast(self, result):
        assert "prophet model forecast" in result.lower(), (
            "Expected 'Prophet model forecast' source label for future dates"
        )

    def test_confidence_interval_present(self, result):
        assert "confidence interval" in result.lower(), (
            "Forecast periods should include an 80% confidence interval"
        )

    def test_mean_demand_in_range(self, result):
        mean = parse_mwh("Average daily demand", result)
        assert_demand_in_range(mean, "Mean", self.PERIOD)

    def test_peak_demand_in_range(self, result):
        peak = parse_mwh("Peak daily demand", result)
        assert_demand_in_range(peak, "Peak", self.PERIOD)

    def test_lowest_demand_in_range(self, result):
        low = parse_mwh("Lowest daily demand", result)
        assert_demand_in_range(low, "Lowest", self.PERIOD)

    def test_summer_mean_above_annual_mean(self, result):
        """Summer average should exceed the annual mean of ~463k MWh."""
        mean = parse_mwh("Average daily demand", result)
        assert mean > 463_000, (
            f"Summer 2025 mean {mean:,.0f} MWh should exceed annual mean of ~463,000 MWh"
        )


# ── Test Case 3: COVID lockdown period ────────────────────────────────────────

class TestCOVIDPeriod:
    """COVID lockdown window — 108 days with known demand suppression."""

    PERIOD = "2020-03-15 to 2020-06-30"

    @pytest.fixture(scope="class")
    def result(self):
        return invoke("2020-03-15", "2020-06-30")

    def test_returns_non_empty_string(self, result):
        assert isinstance(result, str) and len(result) > 20

    def test_source_is_historical(self, result):
        assert "historical actuals" in result.lower()

    def test_mean_demand_in_range(self, result):
        mean = parse_mwh("Average daily demand", result)
        assert_demand_in_range(mean, "Mean", self.PERIOD)

    def test_peak_demand_in_range(self, result):
        peak = parse_mwh("Peak daily demand", result)
        assert_demand_in_range(peak, "Peak", self.PERIOD)

    def test_lowest_demand_in_range(self, result):
        low = parse_mwh("Lowest daily demand", result)
        assert_demand_in_range(low, "Lowest", self.PERIOD)

    def test_covid_suppression_visible(self, result):
        """
        COVID lockdown mean should be meaningfully below 450k MWh —
        the approximate pre-COVID spring baseline.
        """
        mean = parse_mwh("Average daily demand", result)
        assert mean < 450_000, (
            f"COVID period mean {mean:,.0f} MWh should show demand suppression (<450,000)"
        )

    def test_lowest_day_is_april_2020(self, result):
        """Apr 5 2020 is the dataset's all-time lowest demand day."""
        assert "Apr 05, 2020" in result, (
            "Expected Apr 05, 2020 to appear as the lowest demand day during COVID"
        )


# ── Test Case 4: Single day query ─────────────────────────────────────────────

class TestSingleDayQuery:
    """July 23, 2024 — a single high-demand summer day."""

    PERIOD = "2024-07-23"

    @pytest.fixture(scope="class")
    def result(self):
        return invoke("2024-07-23", "2024-07-23")

    def test_returns_non_empty_string(self, result):
        assert isinstance(result, str) and len(result) > 20

    def test_source_is_historical(self, result):
        assert "historical actuals" in result.lower()

    def test_single_day_period_label(self, result):
        assert "1 days" in result, "Single-day query should show '1 days' in period label"

    def test_mean_equals_peak_equals_lowest(self, result):
        """For a single day, all three stats must be identical."""
        mean = parse_mwh("Average daily demand", result)
        peak = parse_mwh("Peak daily demand", result)
        low  = parse_mwh("Lowest daily demand", result)
        assert mean == peak == low, (
            f"Single-day mean/peak/lowest must be equal: "
            f"mean={mean:,.0f} peak={peak:,.0f} low={low:,.0f}"
        )

    def test_demand_in_range(self, result):
        val = parse_mwh("Average daily demand", result)
        assert_demand_in_range(val, "Single-day demand", self.PERIOD)

    def test_is_high_summer_demand(self, result):
        """A mid-July weekday should be well above the annual mean (~461k MWh)."""
        val = parse_mwh("Average daily demand", result)
        assert val > 500_000, (
            f"July 23 2024 demand {val:,.0f} MWh should be above 500,000 MWh (summer peak)"
        )


# ── Test Case 5: Full year query ──────────────────────────────────────────────

class TestFullYearQuery:
    """Calendar year 2023 — 365 days of complete annual actuals."""

    PERIOD = "2023-01-01 to 2023-12-31"

    @pytest.fixture(scope="class")
    def result(self):
        return invoke("2023-01-01", "2023-12-31")

    def test_returns_non_empty_string(self, result):
        assert isinstance(result, str) and len(result) > 20

    def test_source_is_historical(self, result):
        assert "historical actuals" in result.lower()

    def test_full_year_period_label(self, result):
        assert "365 days" in result, "Full year query should show '365 days'"

    def test_mean_demand_in_range(self, result):
        mean = parse_mwh("Average daily demand", result)
        assert_demand_in_range(mean, "Mean", self.PERIOD)

    def test_peak_demand_in_range(self, result):
        peak = parse_mwh("Peak daily demand", result)
        assert_demand_in_range(peak, "Peak", self.PERIOD)

    def test_lowest_demand_in_range(self, result):
        low = parse_mwh("Lowest daily demand", result)
        assert_demand_in_range(low, "Lowest", self.PERIOD)

    def test_annual_mean_in_expected_band(self, result):
        """2023 annual average should be between 440k and 490k MWh."""
        mean = parse_mwh("Average daily demand", result)
        assert 440_000 <= mean <= 490_000, (
            f"2023 annual mean {mean:,.0f} MWh is outside expected band [440,000 – 490,000]"
        )

    def test_peak_is_summer_month(self, result):
        """Annual peak should fall in Jun–Sep (summer cooling season)."""
        summer_months = ["Jun", "Jul", "Aug", "Sep"]
        assert any(m in result for m in summer_months), (
            "Annual peak date should fall in a summer month (Jun–Sep)"
        )

    def test_yoy_comparison_present(self, result):
        assert "year-over-year" in result.lower(), (
            "Full year query should include a year-over-year comparison"
        )
