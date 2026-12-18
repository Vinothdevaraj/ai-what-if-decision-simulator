import numpy as np
import pandas as pd
import pytest

from whatif.walmart import WalmartScenarioEngine


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "week_start": pd.date_range("2020-01-04", periods=20, freq="W-SAT"),
        "wm_yr_wk": range(1, 21),
        "units": np.linspace(1000, 1200, 20),
        "revenue": np.linspace(2500, 3000, 20),
        "price": np.linspace(2.5, 2.6, 20),
    })


def test_engine_accepts_weekly_data(sample_data):
    engine = WalmartScenarioEngine(sample_data)
    assert len(engine.data) == 20


def test_price_increase_with_negative_elasticity_reduces_units(sample_data):
    result = WalmartScenarioEngine(sample_data).run(
        price_change_pct=10, elasticity=-1.5, elasticity_sd=0,
        horizon=52, n_sims=500, seed=1,
    )
    assert np.all(result.scenario_units < result.baseline_units)


def test_price_increase_can_raise_revenue_with_elasticity_above_minus_one(sample_data):
    result = WalmartScenarioEngine(sample_data).run(
        price_change_pct=10, elasticity=-0.5, elasticity_sd=0,
        horizon=52, n_sims=500, seed=1,
    )
    assert np.all(result.scenario_revenue > result.baseline_revenue)


def test_sensitivity_returns_expected_rows(sample_data):
    table = WalmartScenarioEngine(sample_data).sensitivity(10)
    assert len(table) == 5
    assert "revenue_change_pct" in table.columns


def test_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="missing"):
        WalmartScenarioEngine(pd.DataFrame({"units": [1], "price": [2]}))


def test_invalid_price_change_is_rejected(sample_data):
    with pytest.raises(ValueError, match="greater than -100"):
        WalmartScenarioEngine(sample_data).run(-100, n_sims=500)
