"""Causal demand model: log-log regression estimated by 2SLS (instrumental variables).

    log(units_t) = controls_t'g + e * log(price_t) + b * log(marketing_t) + u_t

* ``e``  is the **price elasticity** (causal, thanks to the instrument).
* ``b``  is the **marketing elasticity** (diminishing returns: doubling spend
  multiplies sales by 2**b, not by 2).

Price is instrumented with supplier unit cost. A naive OLS fit is stored
alongside so the bias can be shown.  Standard errors are heteroskedasticity
robust (HC1), and the full coefficient covariance matrix is kept so the
Monte Carlo engine can propagate *parameter uncertainty* into every forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import PARAM_NAMES, IDX_PRICE, IDX_MKT, control_matrix

REQUIRED_COLUMNS = ["units", "price", "unit_cost", "marketing", "payroll"]


def _tsls(y: np.ndarray, X: np.ndarray, Z: np.ndarray):
    """Two-stage least squares with HC1-robust covariance. With Z == X this is OLS."""
    n, k = X.shape
    Xh = Z @ np.linalg.solve(Z.T @ Z, Z.T @ X)          # first-stage fitted values
    beta = np.linalg.solve(Xh.T @ X, Xh.T @ y)
    u = y - X @ beta
    bread = np.linalg.inv(Xh.T @ X)
    meat = (Xh * (u ** 2)[:, None]).T @ Xh
    cov = bread @ meat @ bread.T * n / (n - k)
    return beta, cov, u


@dataclass
class DemandModel:
    method: str
    names: list
    beta: np.ndarray
    cov: np.ndarray
    sigma: float
    n_obs: int
    first_stage_f: float | None
    naive_beta: np.ndarray
    naive_cov: np.ndarray

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    def coef(self, name: str) -> float:
        return float(self.beta[self.names.index(name)])

    def coef_se(self, name: str) -> float:
        return float(self.se[self.names.index(name)])

    @property
    def price_elasticity(self) -> float:
        return float(self.beta[IDX_PRICE])

    @property
    def marketing_elasticity(self) -> float:
        return float(self.beta[IDX_MKT])

    def summary(self) -> pd.DataFrame:
        se = self.se
        return pd.DataFrame({
            "estimate": self.beta, "std_err": se,
            "ci95_low": self.beta - 1.96 * se, "ci95_high": self.beta + 1.96 * se,
            "naive_ols": self.naive_beta,
        }, index=self.names)

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw coefficient vectors from the (asymptotic) sampling distribution."""
        return rng.multivariate_normal(self.beta, self.cov, size=n)


def fit_demand(df: pd.DataFrame, method: str = "iv", instrument: str = "unit_cost") -> DemandModel:
    """Fit the demand model. ``method`` is "iv" (causal, default) or "ols" (naive)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"data is missing required columns: {missing}")
    if method not in ("iv", "ols"):
        raise ValueError("method must be 'iv' or 'ols'")
    n = len(df)
    if n < 40:
        raise ValueError("need at least 40 weekly observations to fit the demand model")

    C = control_matrix(np.arange(n))
    y = np.log(df["units"].to_numpy(float))
    logp = np.log(df["price"].to_numpy(float))
    logm = np.log(df["marketing"].to_numpy(float))
    X = np.column_stack([C, logp, logm])

    naive_beta, naive_cov, naive_u = _tsls(y, X, X)

    f_stat = None
    if method == "iv":
        Z = np.column_stack([C, logm, np.log(df[instrument].to_numpy(float))])
        beta, cov, u = _tsls(y, X, Z)
        b1, c1, _ = _tsls(logp, Z, Z)                    # first stage, robust t on instrument
        f_stat = float(b1[-1] ** 2 / c1[-1, -1])
    else:
        beta, cov, u = naive_beta, naive_cov, naive_u

    sigma = float(np.sqrt(u @ u / (n - X.shape[1])))
    return DemandModel(method, list(PARAM_NAMES), beta, cov, sigma, n, f_stat, naive_beta, naive_cov)
