# AI What-If Decision Simulator

### A Data Science project for business decision-making, scenario simulation, forecasting, and risk analysis.

![AI What-If Decision Simulator](docs/images/project_banner.png)

The **AI What-If Decision Simulator** is a Python-based business analytics project that helps explore how different business decisions could affect sales, demand, revenue, and business performance.

Instead of simply predicting what might happen, the project explores possible outcomes under different business scenarios.

**Example business questions:**
- What if product prices increase by 10%?
- What if customer demand decreases by 20%?
- How would revenue change under different price elasticity assumptions?
- What are the expected sales for the next 12 weeks?
- How accurate are the forecasting models?

The project combines statistical modelling, Monte Carlo simulation, sensitivity analysis, time-series forecasting, and interactive data visualization.

---

## Project Highlights

- Business-focused What-If scenario analysis.
- Price elasticity modelling and statistical estimation.
- Instrumental Variables (IV) / Two-Stage Least Squares (2SLS).
- Monte Carlo simulation with uncertainty intervals.
- Sensitivity analysis.
- Walmart M5 historical retail dataset integration.
- Weekly sales and revenue forecasting.
- Forecast model evaluation using MAE, RMSE, and MAPE.
- Interactive Streamlit analytics dashboard.
- Automated testing with pytest.

## Project Architecture

This project contains three complementary components.

### 1. Original Business Decision Simulator

Uses synthetic business data to demonstrate a statistical decision-making workflow.

Features:
- Demand modelling.
- Price elasticity estimation.
- Instrumental Variables (IV) / Two-Stage Least Squares (2SLS).
- Ordinary Least Squares (OLS) comparison.
- Monte Carlo simulation.
- Sensitivity analysis.
- Scenario validation against synthetic ground truth.

The synthetic validation uses a known true price elasticity of -1.6.

### 2. Walmart M5 What-If Simulator

Uses historical data from the Walmart M5 Forecasting dataset.

Features:
- Historical weekly sales analysis.
- Revenue and price analysis.
- Price-change scenario simulation.
- Bootstrap-based Monte Carlo simulation.
- Elasticity sensitivity analysis.
- Business scenario reports and visualizations.

**Dataset summary**

| Feature | Value |
|---|---:|
| Complete weekly observations | 273 |
| Total historical units | 65,695,409 |
| Start date | January 2011 |
| End date | April 2016 |
| Main variables | Units, revenue, price |

The dataset was aggregated from the original M5 sales, calendar, and selling-price files.

### 3. Weekly Sales Forecasting Engine

A forecasting component built using Python, NumPy, and Pandas.

It uses a trend-seasonal forecasting approach to estimate future weekly sales and revenue.

Features:
- Historical weekly sales analysis.
- Trend and seasonal pattern modelling.
- Configurable forecast horizon from 4 to 52 weeks.
- Weekly units and revenue predictions.
- Chronological 26-week walk-forward evaluation.
- Comparison against a seasonal-naive baseline.

**Forecast evaluation results**

The following results are from the trend-seasonal model evaluated on a 26-week chronological holdout.

| Metric | Units | Revenue |
|---|---:|---:|
| MAE | 30,010 | $111,103 |
| RMSE | 32,016 | $114,184 |
| MAPE | 10.72% | 12.66% |

The trend-seasonal model performed slightly better than the seasonal-naive baseline on this evaluation.

These metrics describe historical holdout performance, not guaranteed future accuracy.

---

## Interactive Streamlit Dashboard

The project includes an interactive dashboard built with Streamlit and Plotly.

Dashboard capabilities:
- Historical Walmart sales analysis.
- Revenue and units visualization.
- Business scenario analysis.
- What-If price simulation.
- Weekly sales forecasting.
- Forecast performance metrics.
- Historical versus forecasted sales charts.
- Forecast data tables.

### Launch the dashboard

```bash
python -m streamlit run dashboard.py
```

---

## Project Visualization

### Walmart M5 Price Scenario

![Walmart M5 What-If Simulation](docs/images/walmart_scenario_chart.png)

### Weekly Sales Forecast

The dashboard visualizes historical weekly sales alongside future forecasted sales.

---

## Walmart M5 Scenario Example

**Business question: What happens if Walmart increases prices by 10%?**

Simulation settings:

- Price change: +10%
- Planning horizon: 52 weeks
- Monte Carlo simulations: 10,000
- Assumed price elasticity: -1.50
- Elasticity uncertainty: 0.25
- Random seed: 42

### Simulation Results

| Metric | Baseline | Scenario |
|---|---:|---:|
| Units | 14,181,686 | 12,290,413 |
| Revenue | 43,841,941 | 41,794,670 |

Estimated changes:

- Units: -13.3%
- Revenue: -4.7%

**Important:** These are assumption-based scenario estimates, not causal estimates or guaranteed future outcomes.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical calculations |
| Scikit-learn | Statistical modelling support in the original simulator |
| Statsmodels | Statistical estimation |
| SciPy | Statistical calculations |
| Matplotlib | Data visualization |
| Plotly | Interactive visualizations |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| Git & GitHub | Version control |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Vinothdevaraj/ai-what-if-decision-simulator.git
cd ai-what-if-decision-simulator
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install core dependencies:

```bash
pip install -r requirements.txt
```

Install dashboard dependencies:

```bash
pip install -r requirements_dashboard.txt
```

**Note:** The Walmart dataset is not included in the repository. Place your processed dataset at:

```text
data/walmart_m5_weekly.csv
```

---

## Running the Original Simulator

Run a scenario:

```bash
python -m whatif "What if product prices increase by 10%?"
```

View additional options:

```bash
python -m whatif --help
```

## Running the Walmart M5 Simulator

Run a 10% price increase scenario:

```bash
python -m whatif.walmart_cli --data data/walmart_m5_weekly.csv --price-change 10
```

Customize the simulation:

```bash
python -m whatif.walmart_cli --data data/walmart_m5_weekly.csv --price-change 10 --elasticity -1.5 --elasticity-sd 0.25 --horizon 52 --sims 10000
```

## Running the Forecasting Engine

The forecasting engine can also be used independently:

```python
from whatif.forecast import WalmartForecaster

forecaster = WalmartForecaster.from_csv(
    "data/walmart_m5_weekly.csv"
)

forecast = forecaster.forecast(horizon=12)

evaluation = forecaster.evaluate(test_size=26)

print(forecast)
print(evaluation)
```

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

**Current test status: 55 tests passed.**

The tests cover the original simulator, Walmart extension, and forecasting functionality.

---

## Statistical Methods

The project explores several Data Science techniques:

1. **Regression modelling:** Analyses relationships between business variables.
2. **Instrumental Variables (IV):** Demonstrates an approach to estimating price elasticity when price may be endogenous.
3. **OLS comparison:** Compares ordinary regression estimates with IV estimates.
4. **Monte Carlo simulation:** Models uncertainty across repeated simulations.
5. **Bootstrap resampling:** Uses historical observations to generate scenario distributions.
6. **Trend-seasonal forecasting:** Estimates future sales using historical trend and seasonal patterns.
7. **Forecast evaluation:** Measures prediction errors using MAE, RMSE, and MAPE.
8. **Sensitivity analysis:** Evaluates how assumptions influence business outcomes.

---

## Assumptions and Limitations

This project is designed as a decision-support prototype. Its results depend on the quality of the data and the assumptions used.

### Original Simulator

- The supplier-cost instrument must satisfy relevance and exclusion assumptions.
- Marketing is treated as exogenous conditional on model controls.
- Demand elasticities are assumed constant within the model.
- Synthetic validation does not establish real-world causal validity.

### Walmart M5 What-If Simulator

- Price elasticity is supplied by the user; it is not causally estimated from aggregated M5 data.
- Historical weeks are bootstrap-resampled.
- Future promotions, product mix changes, and other external factors are not explicitly modelled.
- Uncertainty intervals do not capture every possible source of business risk.

### Forecasting Engine

- Uses a simple trend-seasonal forecasting approach.
- Historical patterns may not continue into the future.
- Evaluation results are based on a 26-week chronological holdout.
- Forecast accuracy may change with new data and changing business conditions.

These limitations should be considered before using outputs for real business decisions.

---

## Future Improvements

- Product-level and store-level forecasting.
- Improved seasonal and promotional modelling.
- Advanced forecasting model comparisons.
- More robust uncertainty modelling.
- Scenario comparison across multiple business strategies.
- Improved causal identification using suitable external variables.
- Dashboard deployment and cloud hosting.

---

## Dashboard Preview

### 1. Dashboard Overview
![Dashboard Overview](docs/images/dashboard_overview.png)

### 2. What-If Simulation
![What-If Simulation](docs/images/whatif_simulation.png)

### 3. Weekly Sales Forecast
![Weekly Sales Forecast](docs/images/forecast_dashboard.png)