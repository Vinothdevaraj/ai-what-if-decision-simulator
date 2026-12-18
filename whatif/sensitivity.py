"""Sensitivity analysis: which levers and which uncertainties matter most?

* ``tornado``            - local, one-at-a-time: +/- X% on each lever, effect on expected profit.
* ``global_sensitivity`` - global: all levers *and* model uncertainty vary together;
                           reports Spearman rank correlation and first-order variance
                           share (S1) for each factor. ``1 - sum(S1)`` is the share of
                           outcome variance due to interactions between factors.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .features import IDX_PRICE, IDX_MKT
from .model import DemandModel
from .simulate import (LEVERS, LEVER_LABELS, Baseline, Scenario, evaluate, evaluate_scenario,
                       make_draws)

DEFAULT_RANGES = {
    "price": (0.80, 1.20),
    "marketing": (0.50, 2.00),
    "payroll": (0.90, 1.30),
    "demand": (0.70, 1.10),
    "unit_cost": (0.90, 1.20),
}


def tornado(model: DemandModel, base: Baseline, swing: float = 0.10, n: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Change in expected annual profit when each lever moves by -swing / +swing."""
    rng = np.random.default_rng(seed)
    draws = make_draws(model, base.horizon, n, rng)
    ref = evaluate_scenario(base, draws, Scenario())["profit"].mean()
    rows = []
    for lever in LEVERS:
        lo = evaluate_scenario(base, draws, replace(Scenario(), **{lever: 1 - swing}))["profit"].mean() - ref
        hi = evaluate_scenario(base, draws, replace(Scenario(), **{lever: 1 + swing}))["profit"].mean() - ref
        rows.append({"lever": lever, "label": LEVER_LABELS[lever], "minus": lo, "plus": hi,
                     "swing": max(abs(lo), abs(hi))})
    return pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)


def first_order_index(x: np.ndarray, y: np.ndarray, bins: int = 25) -> float:
    """Share of Var(y) explained by x alone (binned conditional-mean estimator)."""
    order = np.argsort(x)
    chunks = np.array_split(y[order], bins)
    means = np.array([c.mean() for c in chunks])
    sizes = np.array([len(c) for c in chunks])
    between = (sizes * (means - y.mean()) ** 2).sum() / len(y)
    return float(between / y.var())


def global_sensitivity(model: DemandModel, base: Baseline, ranges: dict | None = None,
                       n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Variance-based global sensitivity of annual profit to levers and model uncertainty."""
    ranges = {**DEFAULT_RANGES, **(ranges or {})}
    rng = np.random.default_rng(seed)
    levers = {k: rng.uniform(lo, hi, n) for k, (lo, hi) in ranges.items()}
    draws = make_draws(model, base.horizon, n, rng)
    y = evaluate(base, draws, **levers)["profit"]

    factors = {LEVER_LABELS[k]: v for k, v in levers.items()}
    factors["Price elasticity (uncertainty)"] = draws.betas[:, IDX_PRICE]
    factors["Marketing elasticity (uncertainty)"] = draws.betas[:, IDX_MKT]
    factors["Weekly demand noise"] = draws.eps.mean(axis=1)

    rows = []
    for name, x in factors.items():
        rows.append({"factor": name, "spearman": float(spearmanr(x, y).statistic),
                     "first_order_share": max(0.0, first_order_index(x, y))})
    out = pd.DataFrame(rows).sort_values("first_order_share", ascending=False).reset_index(drop=True)
    out.attrs["interaction_share"] = float(max(0.0, 1 - out["first_order_share"].sum()))
    return out
