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

@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("column", ["units", "revenue", "price"])
def test_non_finite_numeric_values_are_rejected(sample_data, column, bad_value):
    sample_data.loc[0, column] = bad_value

    with pytest.raises(ValueError, match="finite"):
        WalmartScenarioEngine(sample_data)


def test_duplicate_week_start_is_rejected(sample_data):
    sample_data.loc[1, "week_start"] = sample_data.loc[0, "week_start"]

    with pytest.raises(ValueError, match="duplicate"):
        WalmartScenarioEngine(sample_data)


def test_duplicate_week_identifier_is_rejected(sample_data):
    sample_data.loc[1, "wm_yr_wk"] = sample_data.loc[0, "wm_yr_wk"]

    with pytest.raises(ValueError, match="duplicate"):
        WalmartScenarioEngine(sample_data)


def test_invalid_week_start_is_rejected(sample_data):
    sample_data["week_start"] = sample_data["week_start"].astype(object)
    sample_data.loc[0, "week_start"] = "not-a-date"

    with pytest.raises(ValueError, match="invalid dates"):
        WalmartScenarioEngine(sample_data)


@pytest.mark.parametrize(
    "parameters",
    [
        {"price_change_pct": np.nan},
        {"price_change_pct": np.inf},
        {"elasticity": np.nan},
        {"elasticity": np.inf},
        {"elasticity_sd": np.nan},
        {"elasticity_sd": np.inf},
    ],
)
def test_non_finite_simulation_parameters_are_rejected(sample_data, parameters):
    engine = WalmartScenarioEngine(sample_data)

    with pytest.raises(ValueError, match="finite"):
     engine.run(
        price_change_pct=parameters.get("price_change_pct", 10),
        elasticity=parameters.get("elasticity", -1.5),
        elasticity_sd=parameters.get("elasticity_sd", 0.25),
        n_sims=500,
    )


def test_missing_csv_file_has_clear_error(tmp_path):
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="CSV file not found"):
        WalmartScenarioEngine.from_csv(missing_file)

@pytest.mark.parametrize(
    "parameter,value,error_message",
    [
        ("horizon", 2.5, "horizon must be an integer"),
        ("horizon", 0, "horizon must be at least 1"),
        ("n_sims", 2.5, "n_sims must be an integer"),
        ("n_sims", 50, "n_sims must be at least 100"),
        ("lookback", -1, "lookback must be at least 1"),
        ("lookback", 2.5, "lookback must be an integer"),
        ("seed", -5, "seed cannot be negative"),
        ("seed", 2.5, "seed must be an integer"),
        ("horizon", True, "horizon must be an integer"),
    ],
)
def test_invalid_integer_parameters_are_rejected(
    sample_data, parameter, value, error_message
):
    engine = WalmartScenarioEngine(sample_data)

    with pytest.raises(ValueError, match=error_message):
        engine.run(
            price_change_pct=10,
            **{parameter: value},
        )
