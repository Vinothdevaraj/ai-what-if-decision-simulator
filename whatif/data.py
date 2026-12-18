"""Synthetic weekly business data with a *known* causal ground truth.

Why synthetic?  To prove the engine works, we need to know the right answer.
The data-generating process (DGP) deliberately contains the traps that make
naive regression fail on real business data:

* **Price endogeneity** - managers raise prices in weeks when demand is hot
  (price responds to the demand shock), so a plain regression of sales on price
  is biased towards "customers aren't price sensitive".
* **Valid instrument** - supplier unit cost moves prices (cost pass-through) but
  has no direct effect on customer demand, so it can identify the true elasticity.
* **Seasonality and trend** - demand has an annual cycle and drifts upward.
* **Diminishing returns** - marketing works through log-spend.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import control_matrix, WEEKS_PER_YEAR

BASE_PRICE = 50.0
BASE_COST = 31.25          # 1.6x markup at the base price
BASE_MKT = 8_000.0         # weekly marketing spend
BASE_PAYROLL = 7_000.0     # weekly employee costs


@dataclass(frozen=True)
class TrueParams:
    """Ground-truth demand parameters used by the simulator."""
    const: float = 12.2683       # puts weekly units near 1,000 at the base price / spend
    trend: float = 0.03          # log-points per year
    sin1: float = 0.12
    cos1: float = -0.08
    sin2: float = 0.04
    cos2: float = 0.03
    price_elasticity: float = -1.6
    marketing_elasticity: float = 0.10
    noise_sd: float = 0.10

    def vector(self) -> np.ndarray:
        return np.array([
            self.const, self.trend, self.sin1, self.cos1, self.sin2, self.cos2,
            self.price_elasticity, self.marketing_elasticity,
        ])


def generate_data(n_weeks: int = 208, seed: int = 0, truth: TrueParams | None = None,
                  start: str = "2023-01-02") -> tuple[pd.DataFrame, TrueParams]:
    """Return (weekly DataFrame, true parameters)."""
    truth = truth or TrueParams()
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    ctrl = control_matrix(t)
    w = 2 * np.pi * t / WEEKS_PER_YEAR

    # Supplier cost: persistent AR(1) shocks in logs (the instrument).
    z = np.zeros(n_weeks)
    z[0] = rng.normal(0, 0.114)
    for i in range(1, n_weeks):
        z[i] = 0.85 * z[i - 1] + rng.normal(0, 0.06)
    unit_cost = BASE_COST * np.exp(z)

    # Demand shock (structural error term) ...
    u = rng.normal(0, truth.noise_sd, n_weeks)
    # ... which managers partly react to when setting price  => endogeneity.
    log_price = np.log(BASE_PRICE) + z + 0.6 * u + rng.normal(0, 0.03, n_weeks)
    price = np.exp(log_price)

    log_mkt = np.log(BASE_MKT) + 0.3 * np.sin(w + 1.0) + rng.normal(0, 0.25, n_weeks)
    marketing = np.exp(log_mkt)

    payroll = BASE_PAYROLL * 1.03 ** (t / WEEKS_PER_YEAR)

    beta = truth.vector()
    log_q = ctrl @ beta[:6] + beta[6] * log_price + beta[7] * log_mkt + u
    units = np.exp(log_q)

    df = pd.DataFrame({
        "date": pd.date_range(start, periods=n_weeks, freq="W-MON"),
        "units": units,
        "price": price,
        "unit_cost": unit_cost,
        "marketing": marketing,
        "payroll": payroll,
    })
    df["revenue"] = df.units * df.price
    df["profit"] = df.revenue - df.units * df.unit_cost - df.marketing - df.payroll
    return df, truth
