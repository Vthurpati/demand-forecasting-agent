# Demand Forecasting Agent

An AI-powered agent for forecasting electricity demand growth using historical consumption data, weather patterns, and socioeconomic indicators.

## Overview

This project combines classical time-series forecasting models with a LangChain-based AI agent to produce interpretable, actionable electricity demand forecasts. The agent can autonomously select forecasting strategies, explain its reasoning, and surface anomalies or growth drivers to energy analysts.

## Features

- **Multi-model forecasting**: Supports Prophet, ARIMA/SARIMA (statsmodels), and ML-based regressors (scikit-learn)
- **AI agent layer**: LangChain agent that orchestrates model selection, interprets results, and answers natural-language queries about demand trends
- **Automated EDA**: Identifies seasonality, trend breakpoints, and outliers in raw electricity data
- **Scenario analysis**: Simulates demand growth under different temperature, population, and economic assumptions
- **Visualization**: Rich plots for actual vs. forecast, confidence intervals, and feature importance

## Project Structure

```
demand-forecasting-agent/
├── data/
│   ├── raw/           # Raw electricity consumption CSVs, weather data
│   └── processed/     # Cleaned, feature-engineered datasets
├── notebooks/         # Exploratory analysis and model experiments
├── src/               # Core forecasting logic and utilities
├── agent/             # LangChain agent definitions and tools
├── docs/              # Architecture diagrams and methodology notes
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- (Recommended) a virtual environment

### Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running the Agent

```bash
python agent/main.py
```

### Notebooks

Launch Jupyter to explore data and experiment with models:

```bash
jupyter notebook notebooks/
```

## Data

Place raw electricity demand files (CSV) in `data/raw/`. Expected columns:

| Column       | Description                        |
|--------------|------------------------------------|
| `timestamp`  | Datetime of measurement            |
| `demand_mw`  | Electricity demand in megawatts    |
| `temperature`| Ambient temperature (°C)           |
| `region`     | Grid region identifier             |

## Models

| Model    | Best for                              |
|----------|---------------------------------------|
| Prophet  | Long-horizon forecasts with holidays  |
| SARIMA   | Short-term, stationary series         |
| XGBoost  | High-frequency with many features     |

## Agent Architecture

The LangChain agent exposes tools for loading data, running forecasts, and generating summaries. It uses a ReAct loop to reason step-by-step before returning a final forecast report.

## License

MIT
