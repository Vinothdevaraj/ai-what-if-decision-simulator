![AI What-If Decision Simulator](docs/images/project_banner.png)

# AI What-If Decision Simulator

### A Data Science project for business decision-making, scenario simulation, and risk analysis.

The **AI What-If Decision Simulator** helps businesses explore how changing important business factors could affect revenue, demand, units sold, and profit.

Instead of simply predicting what might happen, the simulator explores what could happen under different business decisions.

Examples:

- What if product prices increase by 10%?
- What if marketing spending doubles?
- What if employee costs increase by 10%?
- What if customer demand decreases by 20%?

The project combines statistical modelling, Monte Carlo simulation, sensitivity analysis, and business-focused reporting.

---

## Project Highlights

- Business-focused What-If scenario analysis.
- Statistical modelling and price elasticity estimation.
- Monte Carlo simulations with uncertainty intervals.
- Sensitivity analysis.
- Natural-language scenario parsing.
- Walmart M5 real-world dataset integration.
- Automated reports, CSV summaries, and visualizations.
- Automated testing with pytest.

## Project Architecture

This project contains two complementary simulation engines.

### 1. Original Business Decision Simulator

The original engine uses synthetic business data to demonstrate a statistical decision-making workflow.

It includes:

- Demand modelling.
- Price elasticity estimation.
- Instrumental Variables (IV) / Two-Stage Least Squares (2SLS).
- Ordinary Least Squares (OLS) comparison.
- Monte Carlo simulation.
- Sensitivity analysis.
- Scenario validation against synthetic ground truth.

The synthetic validation uses a known true price elasticity of -1.6.

### 2. Walmart M5 What-If Simulator

The Walmart extension uses historical data from the Walmart M5 Forecasting dataset.

It allows users to explore price-change scenarios using historical weekly sales, revenue, and price information.

**Dataset summary:**

| Feature | Value |
|---|---:|
| Weekly observations | 274 |
| Total historical units | 65,695,409 |
| Start date | January 2011 |
| End date | April 2016 |
| Main columns | Units, revenue, price |

The dataset was aggregated from the original M5 sales, calendar, and selling-price files.

---

## How It Works

The simulator follows this workflow:

1. Load historical business data.
2. Validate and prepare the dataset.
3. Estimate or specify the scenario assumptions.
4. Generate Monte Carlo simulations.
5. Calculate baseline and scenario outcomes.
6. Estimate uncertainty intervals.
7. Perform sensitivity analysis.
8. Generate reports and visualizations.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical calculations |
| Scikit-learn / Statistical libraries | Modelling support |
| Statsmodels | Statistical estimation |
| Matplotlib | Data visualization |
| SciPy | Statistical calculations |
| Pytest | Automated testing |


## Project Visualization

### Walmart M5 Price Scenario

![Walmart M5 What-If Simulation](docs/images/walmart_scenario_chart.png)

## Walmart M5 Scenario Example

Example scenario:

**What happens if Walmart increases prices by 10%?**

Simulation settings:

- Price change: +10%
- Planning horizon: 52 weeks
- Monte Carlo simulations: 10,000
- Assumed price elasticity: -1.50
- Elasticity uncertainty: 0.25
- Random seed: 42

### Simulation results

| Metric | Baseline | Scenario |
|---|---:|---:|
| Units | 14,181,686 | 12,290,413 |
| Revenue | 43,841,941 | 41,794,670 |

Estimated changes:

- Units: -13.3%
- Revenue: -4.7%

The simulation estimates that increasing prices by 10% could reduce both units sold and revenue under the selected elasticity assumption.

**Important:** These are assumption-based scenario estimates, not causal estimates or guaranteed future outcomes.

## Price Elasticity Sensitivity Analysis

The simulator also explores how different elasticity assumptions affect the result.

| Elasticity | Change in Units | Change in Revenue |
|---:|---:|---:|
| -0.5 | -4.65% | +4.88% |
| -1.0 | -9.09% | 0.00% |
| -1.5 | -13.32% | -4.65% |
| -2.0 | -17.36% | -9.09% |
| -2.5 | -21.20% | -13.32% |

This helps demonstrate how sensitive business decisions can be to customer price responsiveness.

---

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd decision_simulator
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Original Simulator

Run a scenario:

```bash
python -m whatif "What if product prices increase by 10%?"
```

Additional options:

```bash
python -m whatif --help
```

## Running the Walmart M5 Simulator

Place the processed dataset at:

```text
data/walmart_m5_weekly.csv
```

Run a 10% price increase scenario:

```bash
python -m whatif.walmart_cli --data data/walmart_m5_weekly.csv --price-change 10
```

You can also customize the simulation:

```bash
python -m whatif.walmart_cli --data data/walmart_m5_weekly.csv --price-change 10 --elasticity -1.5 --elasticity-sd 0.25 --horizon 52 --sims 10000
```

## Generated Outputs

The Walmart simulator generates:

```text
outputs/
└── walmart/
    ├── walmart_scenario_report.txt
    ├── walmart_scenario_summary.csv
    ├── walmart_elasticity_sensitivity.csv
    └── walmart_scenario_chart.png
```

These outputs provide:

- Scenario summaries.
- Baseline versus scenario comparisons.
- Monte Carlo uncertainty intervals.
- Elasticity sensitivity results.
- Visual business insights.

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

**Current test status:** 27 tests passed.

The tests cover the original simulator and Walmart extension.

---

## Statistical Methods

The project explores several Data Science techniques:

1. **Regression modelling:** Analyses relationships between business variables.
2. **Instrumental Variables (IV):** Demonstrates an approach to estimating price elasticity when price may be endogenous.
3. **OLS comparison:** Compares ordinary regression estimates with IV estimates.
4. **Monte Carlo simulation:** Models uncertainty across repeated simulations.
5. **Bootstrap resampling:** Uses historical weekly observations to generate scenario distributions.
6. **Sensitivity analysis:** Evaluates how assumptions influence outcomes.
7. **Scenario analysis:** Compares business outcomes under alternative decisions.

## Assumptions and Limitations

The project is designed as a decision-support prototype. Its outputs depend on assumptions.

### Original simulator

- The supplier-cost instrument must satisfy relevance and exclusion assumptions.
- Marketing is treated as exogenous conditional on model controls.
- Demand elasticities are assumed constant within the model.
- Employee and unit costs are assumed not to directly affect demand.
- The synthetic validation does not establish real-world causal validity.

### Walmart M5 extension

- Price elasticity is supplied by the user; it is not causally estimated from the aggregated M5 data.
- Historical weeks are bootstrap-resampled.
- The simulation does not explicitly model future promotions, seasonality, trends, or changes in product mix.
- Revenue is calculated using a constant-elasticity assumption.
- Uncertainty intervals do not capture every possible source of future business risk.

These limitations should be considered before using the outputs for real business decisions.

---

## Why This Project Matters

Businesses need more than predictions. They need to understand the possible consequences of their decisions.

This project demonstrates how Data Science can support questions such as:

- Should a business increase or decrease prices?
- How sensitive is revenue to price changes?
- What happens when demand decreases?
- How uncertain are the projected outcomes?
- Which assumptions have the biggest influence on results?

The goal is to transform historical data and business assumptions into understandable decision-support insights.

## Future Improvements

- Product-level and store-level scenario simulation.
- More advanced demand forecasting.
- Seasonal and promotional effects.
- Better uncertainty modelling.
- Interactive Streamlit dashboard.
- Scenario comparison across multiple business strategies.
- Improved causal identification using suitable external variables.

---

## Author

**Data Science Portfolio Project**

Built using Python, statistical modelling, Monte Carlo simulation, and real-world retail data.

    