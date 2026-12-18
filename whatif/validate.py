"""Calibration study: does the engine recover the *true* answer, and are its intervals honest?

Because the demo data is synthetic we know the true causal effect of every
scenario. We regenerate the data under many random seeds, refit, and check:

* **bias**     - does the estimated change in profit match the truth on average?
* **coverage** - does the nominal 90% interval contain the true change ~90% of the time?

The IV model is compared against a naive OLS model to show what causal
inference buys you.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TrueParams, generate_data
from .model import fit_demand
from .simulate import Draws, Scenario, build_baseline, evaluate_scenario, run_scenarios

DEFAULT_SCENARIOS = [
    Scenario("Price +10%", price=1.10),
    Scenario("Marketing x2", marketing=2.0),
    Scenario("Employee costs +10%", payroll=1.10),
    Scenario("Demand -20%", demand=0.80),
]


def calibration_study(n_seeds: int = 100, n_sims: int = 2000, scenarios=None, level: float = 0.90,
                      first_seed: int = 1000):
    """Returns (scenario_results, coefficient_results) DataFrames, one row per seed x method (x scenario)."""
    scenarios = scenarios or DEFAULT_SCENARIOS
    truth = TrueParams()
    tail = (1 - level) / 2
    scen_rows, coef_rows = [], []
    for k in range(n_seeds):
        df, _ = generate_data(seed=first_seed + k)
        base = build_baseline(df, 52)
        true_draws = Draws(truth.vector()[None, :], np.full((1, 52), truth.noise_sd ** 2 / 2))
        true_base_profit = evaluate_scenario(base, true_draws, Scenario())["profit"][0]
        true_delta = {sc.name: evaluate_scenario(base, true_draws, sc)["profit"][0] - true_base_profit
                      for sc in scenarios}
        for method in ("iv", "ols"):
            model = fit_demand(df, method)
            e, se = model.price_elasticity, model.coef_se("log_price")
            coef_rows.append({"seed": k, "method": method, "elasticity": e, "se": se,
                              "covered95": abs(e - truth.price_elasticity) <= 1.96 * se})
            res = run_scenarios(model, base, scenarios, n=n_sims, seed=k, include_noise=False)
            for sc in scenarios:
                d = res[sc.name].delta("profit")
                lo, hi = np.quantile(d, [tail, 1 - tail])
                t = true_delta[sc.name]
                scen_rows.append({"seed": k, "method": method, "scenario": sc.name, "estimate": d.mean(),
                                  "truth": t, "error": d.mean() - t, "covered": bool(lo <= t <= hi),
                                  "width": hi - lo})
    return pd.DataFrame(scen_rows), pd.DataFrame(coef_rows)


def summarise(scen: pd.DataFrame, coef: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = (scen.groupby(["scenario", "method"])
         .agg(true_change=("truth", "mean"), mean_estimate=("estimate", "mean"),
              bias=("error", "mean"), rmse=("error", lambda x: float(np.sqrt((x ** 2).mean()))),
              coverage_90=("covered", "mean"))
         .reset_index())
    c = (coef.groupby("method")
         .agg(mean_elasticity=("elasticity", "mean"), sd_elasticity=("elasticity", "std"),
              coverage_95=("covered95", "mean"))
         .reset_index())
    return s, c
