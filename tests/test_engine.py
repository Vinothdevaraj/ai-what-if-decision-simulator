import numpy as np
import pytest

from whatif import (ParseError, Scenario, WhatIfEngine, build_baseline, fit_demand, generate_data,
                    global_sensitivity, parse_question, run_scenarios, tornado)
from whatif.validate import calibration_study, summarise


@pytest.fixture(scope="module")
def data():
    return generate_data(seed=0)


@pytest.fixture(scope="module")
def engine(data):
    return WhatIfEngine(data[0], n_sims=4000, seed=1)


# ---------------------------------------------------------------- parser
@pytest.mark.parametrize("text,lever,mult", [
    ("What if product prices increase by 10%?", "price", 1.10),
    ("What if marketing spending doubles?", "marketing", 2.0),
    ("What if employee costs increase?", "payroll", 1.10),          # default magnitude
    ("What if demand decreases by 20%?", "demand", 0.80),
    ("what if we halve marketing", "marketing", 0.5),
    ("What if supplier costs go up 5%", "unit_cost", 1.05),
    ("What if we cut prices by 15 percent?", "price", 0.85),
])
def test_parser_single_lever(text, lever, mult):
    sc = parse_question(text).scenario
    assert getattr(sc, lever) == pytest.approx(mult)
    assert set(sc.changes()) == {lever}


def test_parser_combined_and_horizon():
    p = parse_question("What if prices rise 5% and demand falls 10% over the next 6 months?")
    assert p.scenario.price == pytest.approx(1.05) and p.scenario.demand == pytest.approx(0.90)
    assert p.horizon_weeks == 26


def test_parser_notes_default_magnitude():
    assert parse_question("What if employee costs increase?").notes


def test_parser_rejects_nonsense():
    with pytest.raises(ParseError):
        parse_question("What is the weather like?")


# ---------------------------------------------------------------- causal inference
def test_iv_recovers_true_elasticity_and_ols_is_biased(data):
    df, truth = data
    iv, ols = fit_demand(df, "iv"), fit_demand(df, "ols")
    assert abs(iv.price_elasticity - truth.price_elasticity) < 3 * iv.coef_se("log_price")
    assert ols.price_elasticity - truth.price_elasticity > 0.25     # endogeneity bias: too inelastic
    assert iv.first_stage_f > 10                                    # strong instrument


def test_covariance_is_psd(data):
    m = fit_demand(data[0])
    assert np.linalg.eigvalsh(m.cov).min() > -1e-10


# ---------------------------------------------------------------- Monte Carlo invariants
def test_payroll_scenario_is_exact(engine):
    res = engine.run([Scenario("p", payroll=1.10)])["p"]
    expected = -0.10 * engine.base.payroll * engine.base.horizon
    assert np.allclose(res.delta("profit"), expected)


def test_demand_shift_scales_units_exactly(engine):
    res = engine.run([Scenario("d", demand=0.80)])["d"]
    assert np.allclose(res.outcomes["units"], 0.8 * res.baseline["units"])


def test_noop_scenario_changes_nothing(engine):
    res = engine.run([Scenario("none")])["none"]
    assert np.allclose(res.delta("profit"), 0)


def test_price_up_reduces_units_and_marketing_up_raises_units(engine):
    r = engine.run([Scenario("p", price=1.1), Scenario("m", marketing=2.0)])
    assert r["p"].delta("units").mean() < 0
    assert r["m"].delta("units").mean() > 0


def test_reproducible(data):
    a = WhatIfEngine(data[0], n_sims=1000, seed=7).run([Scenario("x", price=1.1)])["x"].delta("profit")
    b = WhatIfEngine(data[0], n_sims=1000, seed=7).run([Scenario("x", price=1.1)])["x"].delta("profit")
    assert np.array_equal(a, b)


def test_longer_horizon_scales_exposure(data):
    df = data[0]
    m = fit_demand(df)
    r26 = run_scenarios(m, build_baseline(df, 26), [Scenario("x", payroll=1.1)], n=200)["x"]
    r52 = run_scenarios(m, build_baseline(df, 52), [Scenario("x", payroll=1.1)], n=200)["x"]
    assert r52.delta("profit").mean() == pytest.approx(2 * r26.delta("profit").mean())


# ---------------------------------------------------------------- sensitivity
def test_tornado_signs(engine):
    t = engine.tornado(0.10).set_index("lever")
    assert t.loc["payroll", "plus"] < 0 < t.loc["payroll", "minus"]
    assert t.loc["unit_cost", "plus"] < 0 < t.loc["unit_cost", "minus"]
    assert t.loc["demand", "plus"] > 0 > t.loc["demand", "minus"]
    assert t.loc["marketing", "plus"] < 0          # extra spend does not pay for itself


def test_global_sensitivity_shares_are_sane(engine):
    g = engine.global_sensitivity(n=8000)
    assert (g.first_order_share >= 0).all()
    assert g.first_order_share.sum() <= 1.05
    s1 = g.set_index("factor").first_order_share
    # Weekly noise averages out over a year: negligible next to the business levers.
    assert s1["Weekly demand noise"] < 0.02
    assert s1[["Product price", "Unit cost (COGS)", "Marketing spend", "Baseline demand"]].min() > 0.10


# ---------------------------------------------------------------- end-to-end honesty
def test_calibration_study():
    n_seeds = 120
    scen, coef = calibration_study(n_seeds=n_seeds, n_sims=1000)
    s, c = summarise(scen, coef)
    # A coverage estimate from n_seeds runs has binomial error; allow 3 standard errors below nominal.
    floor = 0.90 - 3 * np.sqrt(0.9 * 0.1 / n_seeds)
    iv = s[s.method == "iv"].set_index("scenario")
    ols = s[s.method == "ols"].set_index("scenario")
    assert (iv.coverage_90 >= floor).all()                    # honest uncertainty
    # Causal estimate is nearly unbiased; naive OLS overstates the price-rise gain by tens of percent.
    assert abs(iv.loc["Price +10%", "bias"]) < 0.05 * abs(iv.loc["Price +10%", "true_change"])
    assert ols.loc["Price +10%", "bias"] > 0.25 * abs(ols.loc["Price +10%", "true_change"])
    assert ols.loc["Price +10%", "coverage_90"] < 0.10
    ce = c.set_index("method")
    assert abs(ce.loc["iv", "mean_elasticity"] + 1.6) < 0.05
    assert ce.loc["ols", "mean_elasticity"] > -1.4
