"""Monte Carlo scenario engine.

Every simulation draw combines two sources of uncertainty:

1. **Parameter uncertainty** - coefficients are drawn from the model's sampling
   distribution (e.g. "elasticity is -1.6, but could plausibly be -1.3 .. -1.9").
2. **Weekly noise** - residual demand shocks, drawn independently each week.

All scenarios (and the baseline) are evaluated on the *same* draws ("common
random numbers"), so the change vs. baseline is estimated precisely and
P(scenario beats baseline) is a paired comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .features import N_CTRL, IDX_PRICE, IDX_MKT, control_matrix
from .model import DemandModel

LEVERS = ("price", "marketing", "payroll", "demand", "unit_cost")
LEVER_LABELS = {
    "price": "Product price",
    "marketing": "Marketing spend",
    "payroll": "Employee costs",
    "demand": "Baseline demand",
    "unit_cost": "Unit cost (COGS)",
}


@dataclass(frozen=True)
class Scenario:
    """A what-if expressed as multipliers on the baseline (1.0 = unchanged)."""
    name: str = "baseline"
    price: float = 1.0        # product price
    marketing: float = 1.0    # weekly marketing spend
    payroll: float = 1.0      # employee costs
    demand: float = 1.0       # exogenous demand shift (units, holding price/marketing)
    unit_cost: float = 1.0    # cost of goods per unit

    def changes(self) -> dict:
        return {k: getattr(self, k) for k in LEVERS if abs(getattr(self, k) - 1.0) > 1e-12}

    def describe(self) -> str:
        ch = self.changes()
        if not ch:
            return "no change (baseline)"
        return ", ".join(f"{LEVER_LABELS[k].lower()} x{v:.2f}" for k, v in ch.items())


@dataclass
class Baseline:
    """'Business as usual' for the planning horizon."""
    horizon: int
    controls: np.ndarray      # (horizon, N_CTRL) seasonal / trend features for future weeks
    price: float
    marketing: float
    unit_cost: float
    payroll: float


def build_baseline(df: pd.DataFrame, horizon: int = 52, lookback: int = 52) -> Baseline:
    """Baseline = recent operating levels held flat over the next ``horizon`` weeks."""
    n = len(df)
    recent = df.tail(min(lookback, n))
    t = np.arange(n, n + horizon)
    return Baseline(
        horizon=horizon,
        controls=control_matrix(t),
        price=float(np.exp(np.log(recent["price"]).mean())),
        marketing=float(np.exp(np.log(recent["marketing"]).mean())),
        unit_cost=float(recent["unit_cost"].mean()),
        payroll=float(recent["payroll"].mean()),
    )


@dataclass
class Draws:
    betas: np.ndarray   # (n, k) coefficient draws
    eps: np.ndarray     # (n, horizon) weekly log-demand shocks

    @property
    def n(self) -> int:
        return self.betas.shape[0]


def make_draws(model: DemandModel, horizon: int, n: int, rng: np.random.Generator,
               include_noise: bool = True, include_param_uncertainty: bool = True) -> Draws:
    betas = model.draw_params(n, rng) if include_param_uncertainty else np.tile(model.beta, (n, 1))
    if include_noise:
        eps = rng.normal(0.0, model.sigma, size=(n, horizon))
    else:  # expected-value mode: the lognormal mean correction exp(sigma^2/2)
        eps = np.full((n, horizon), model.sigma ** 2 / 2)
    return Draws(betas, eps)


def evaluate(base: Baseline, draws: Draws, price=1.0, marketing=1.0, payroll=1.0,
             demand=1.0, unit_cost=1.0) -> dict:
    """Vectorised profit model. Lever multipliers may be scalars or length-n arrays."""
    n, horizon = draws.eps.shape

    def v(x):
        return np.broadcast_to(np.asarray(x, dtype=float), (n,))

    price, marketing, payroll, demand, unit_cost = map(v, (price, marketing, payroll, demand, unit_cost))
    b = draws.betas
    log_q = (
        b[:, :N_CTRL] @ base.controls.T
        + (b[:, IDX_PRICE] * (np.log(base.price) + np.log(price)))[:, None]
        + (b[:, IDX_MKT] * (np.log(base.marketing) + np.log(marketing)))[:, None]
        + draws.eps
    )
    units = np.exp(log_q).sum(axis=1) * demand
    revenue = base.price * price * units
    cogs = base.unit_cost * unit_cost * units
    mkt_cost = base.marketing * marketing * horizon
    pay_cost = base.payroll * payroll * horizon
    return {
        "profit": revenue - cogs - mkt_cost - pay_cost,
        "revenue": revenue,
        "units": units,
        "cogs": cogs,
        "marketing_cost": mkt_cost,
        "payroll_cost": pay_cost,
    }


def evaluate_scenario(base: Baseline, draws: Draws, scenario: Scenario) -> dict:
    return evaluate(base, draws, price=scenario.price, marketing=scenario.marketing,
                    payroll=scenario.payroll, demand=scenario.demand, unit_cost=scenario.unit_cost)


@dataclass
class ScenarioResult:
    scenario: Scenario
    outcomes: dict
    baseline: dict
    horizon: int

    def delta(self, metric: str = "profit") -> np.ndarray:
        return self.outcomes[metric] - self.baseline[metric]

    def prob_profit_up(self) -> float:
        return float((self.delta("profit") > 0).mean())

    def table(self) -> pd.DataFrame:
        rows = {}
        for m in ("profit", "revenue", "units"):
            d = self.delta(m)
            b = float(self.baseline[m].mean())
            rows[m] = {
                "baseline": b,
                "scenario": float(self.outcomes[m].mean()),
                "scenario_p5": float(np.quantile(self.outcomes[m], 0.05)),
                "scenario_p95": float(np.quantile(self.outcomes[m], 0.95)),
                "delta": float(d.mean()),
                "delta_p5": float(np.quantile(d, 0.05)),
                "delta_p95": float(np.quantile(d, 0.95)),
                "delta_pct": float(100 * d.mean() / abs(b)) if b else float("nan"),
                "prob_up": float((d > 0).mean()),
            }
        return pd.DataFrame(rows).T


def run_scenarios(model: DemandModel, base: Baseline, scenarios, n: int = 10_000, seed: int = 0,
                  include_noise: bool = True) -> dict:
    """Simulate scenarios on shared random draws. Returns {scenario name: ScenarioResult}."""
    rng = np.random.default_rng(seed)
    draws = make_draws(model, base.horizon, n, rng, include_noise=include_noise)
    baseline = evaluate_scenario(base, draws, Scenario())
    return {sc.name: ScenarioResult(sc, evaluate_scenario(base, draws, sc), baseline, base.horizon)
            for sc in scenarios}


__all__ = ["Scenario", "Baseline", "Draws", "ScenarioResult", "LEVERS", "LEVER_LABELS", "build_baseline",
           "make_draws", "evaluate", "evaluate_scenario", "run_scenarios", "replace"]
