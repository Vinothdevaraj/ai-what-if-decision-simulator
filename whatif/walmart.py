"""Assumption-based what-if analysis for the aggregated Walmart M5 weekly data.

This module deliberately does not estimate a causal price elasticity. The M5
weekly aggregate contains units, revenue and weighted-average price, but no
valid instrument or the cost/marketing fields required by the original IV
model. Elasticity is therefore an explicit scenario assumption supplied by
the user.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"units", "revenue", "price"}


@dataclass
class WalmartScenarioResult:
    """Monte Carlo outcomes for one price-change scenario."""

    price_change_pct: float
    elasticity_mean: float
    elasticity_sd: float
    horizon: int
    n_sims: int
    baseline_units: np.ndarray
    scenario_units: np.ndarray
    baseline_revenue: np.ndarray
    scenario_revenue: np.ndarray
    elasticity_draws: np.ndarray

    @staticmethod
    def _metric_summary(baseline: np.ndarray, scenario: np.ndarray) -> dict:
        delta = scenario - baseline
        base_mean = float(np.mean(baseline))
        scenario_mean = float(np.mean(scenario))
        return {
            "baseline_mean": base_mean,
            "scenario_mean": scenario_mean,
            "change_mean": float(np.mean(delta)),
            "change_p5": float(np.quantile(delta, 0.05)),
            "change_p95": float(np.quantile(delta, 0.95)),
            "change_pct": float(100 * np.mean(delta) / base_mean) if base_mean else float("nan"),
            "probability_increase": float(np.mean(delta > 0)),
        }

    def summary(self) -> pd.DataFrame:
        """Return paired baseline/scenario summaries for units and revenue."""
        return pd.DataFrame({
            "units": self._metric_summary(self.baseline_units, self.scenario_units),
            "revenue": self._metric_summary(self.baseline_revenue, self.scenario_revenue),
        }).T

    def report(self) -> str:
        s = self.summary()
        multiplier = 1.0 + self.price_change_pct / 100.0
        lines = [
            "WALMART M5 WHAT-IF DECISION SIMULATOR",
            "=" * 43,
            f"Price change: {self.price_change_pct:+.1f}%",
            f"Planning horizon: {self.horizon} weeks",
            f"Monte Carlo runs: {self.n_sims:,}",
            f"Assumed price elasticity: {self.elasticity_mean:.2f} "
            f"(normal uncertainty SD {self.elasticity_sd:.2f})",
            f"Price multiplier: {multiplier:.3f}",
            "",
            "PROJECTED OUTCOMES",
            "-" * 43,
            f"{'Metric':<12}{'Baseline':>16}{'Scenario':>16}{'Change':>16}{'Change %':>12}",
        ]
        for metric, label in (("units", "Units"), ("revenue", "Revenue")):
            row = s.loc[metric]
            lines.append(
                f"{label:<12}{row.baseline_mean:>16,.0f}{row.scenario_mean:>16,.0f}"
                f"{row.change_mean:>+16,.0f}{row.change_pct:>+11.1f}%"
            )
            lines.append(
                f"  90% interval of change: [{row.change_p5:,.0f}, {row.change_p95:,.0f}]"
            )
        rev = s.loc["revenue"]
        lines += [
            "",
            "INTERPRETATION",
            "-" * 43,
            f"Under the supplied elasticity assumption, expected revenue changes by "
            f"{rev.change_pct:+.1f}%.",
            "",
            "IMPORTANT LIMITATIONS",
            "-" * 43,
            "* This is an assumption-based scenario, not a causal estimate.",
            "* Elasticity and its uncertainty are user-supplied assumptions, not fitted from M5.",
            "* Weekly historical units/revenue are resampled from the selected lookback window.",
            "* The bootstrap does not model future trend, seasonality, promotions, or changing product mix.",
            "* Revenue is projected using the assumed constant-elasticity relationship.",
            "* The interval reflects the specified elasticity distribution and historical-week resampling; "
            "it does not cover model misspecification or all future business risks.",
        ]
        return "\n".join(lines)


class WalmartScenarioEngine:
    """Scenario calculator for weekly aggregated Walmart M5 data."""

    def __init__(self, data: pd.DataFrame):
        missing = REQUIRED_COLUMNS.difference(data.columns)
        if missing:
            raise ValueError(f"data is missing required columns: {sorted(missing)}")

        df = data.copy()
        numeric_columns = ["units", "revenue", "price"]

        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[numeric_columns].isna().any().any():
            raise ValueError(
                "units, revenue and price must contain finite numeric values"
            )

        if not np.isfinite(df[numeric_columns].to_numpy(dtype=float)).all():
            raise ValueError(
                "units, revenue and price must contain finite numeric values"
            )

        if (df[numeric_columns] <= 0).any().any():
            raise ValueError(
                "units, revenue and price must all be greater than zero"
            )

        if "week_start" in df.columns:
            df["week_start"] = pd.to_datetime(
                df["week_start"], format="mixed", errors="coerce"
            )

            if df["week_start"].isna().any():
                raise ValueError("week_start contains invalid dates")

            if df["week_start"].duplicated().any():
                raise ValueError("duplicate week_start dates found")

            df = df.sort_values("week_start")
        elif "wm_yr_wk" in df.columns:
            if df["wm_yr_wk"].duplicated().any():
                raise ValueError("duplicate wm_yr_wk values found")
            df = df.sort_values("wm_yr_wk")

        if len(df) < 10:
            raise ValueError("need at least 10 weekly observations")
        if "wm_yr_wk" in df.columns and df["wm_yr_wk"].duplicated().any():
            raise ValueError("duplicate weekly observations found")
        self.data = df.reset_index(drop=True)

    @classmethod
    def from_csv(cls, path: str | Path) -> "WalmartScenarioEngine":
        csv_path = Path(path)

        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        try:
            data = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV file is empty: {csv_path}") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"CSV file could not be parsed: {csv_path}") from exc

        return cls(data)
    def run(
        self,
        price_change_pct: float,
        elasticity: float = -1.5,
        elasticity_sd: float = 0.25,
        horizon: int = 52,
        n_sims: int = 10_000,
        seed: int = 42,
        lookback: int = 52,
    ) -> WalmartScenarioResult:
        """Run a paired bootstrap scenario using an explicit elasticity assumption."""
        parameters = {
            "price_change_pct": price_change_pct,
            "elasticity": elasticity,
            "elasticity_sd": elasticity_sd,
        }

        # Validate numeric simulation parameters.
        for name, value in parameters.items():
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a finite number")

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be a finite number") from None

            if not np.isfinite(numeric_value):
                raise ValueError(f"{name} must be finite")

            parameters[name] = numeric_value

        price_change_pct = parameters["price_change_pct"]
        elasticity = parameters["elasticity"]
        elasticity_sd = parameters["elasticity_sd"]

        # Validate integer parameters.
        integer_parameters = {
            "horizon": horizon,
            "n_sims": n_sims,
            "seed": seed,
            "lookback": lookback,
        }

        for name, value in integer_parameters.items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise ValueError(f"{name} must be an integer")

        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        if n_sims < 100:
            raise ValueError("n_sims must be at least 100")

        if lookback < 1:
            raise ValueError("lookback must be at least 1")

        if seed < 0:
            raise ValueError("seed cannot be negative")

        if price_change_pct <= -100:
            raise ValueError("price_change_pct must be greater than -100")

        if elasticity_sd < 0:
            raise ValueError("elasticity_sd cannot be negative")

        recent = self.data.tail(min(lookback, len(self.data)))
        rng = np.random.default_rng(seed)
        # Common bootstrap weeks keep baseline and scenario comparisons paired.
        indices = rng.integers(0, len(recent), size=(n_sims, horizon))
        units = recent["units"].to_numpy(float)[indices].sum(axis=1)
        revenue = recent["revenue"].to_numpy(float)[indices].sum(axis=1)

        elasticity_draws = rng.normal(elasticity, elasticity_sd, size=n_sims)
        price_multiplier = 1.0 + price_change_pct / 100.0
        quantity_multiplier = np.power(price_multiplier, elasticity_draws)

        return WalmartScenarioResult(
            price_change_pct=float(price_change_pct),
            elasticity_mean=float(elasticity),
            elasticity_sd=float(elasticity_sd),
            horizon=int(horizon),
            n_sims=int(n_sims),
            baseline_units=units,
            scenario_units=units * quantity_multiplier,
            baseline_revenue=revenue,
            scenario_revenue=revenue * price_multiplier * quantity_multiplier,
            elasticity_draws=elasticity_draws,
        )

    def sensitivity(
        self,
        price_change_pct: float,
        elasticities=(-0.5, -1.0, -1.5, -2.0, -2.5),
        horizon: int = 52,
        lookback: int = 52,
    ) -> pd.DataFrame:
        """Deterministic sensitivity table across alternative elasticity assumptions."""
        if price_change_pct <= -100:
            raise ValueError("price_change_pct must be greater than -100")
        if horizon < 1 or lookback < 1:
            raise ValueError("horizon and lookback must be positive")

        recent = self.data.tail(min(lookback, len(self.data)))
        base_units = float(recent["units"].mean() * horizon)
        base_revenue = float(recent["revenue"].mean() * horizon)
        p_mult = 1.0 + price_change_pct / 100.0
        rows = []
        for e in elasticities:
            q_mult = p_mult ** float(e)
            rows.append({
                "elasticity_assumption": float(e),
                "units_change_pct": 100.0 * (q_mult - 1.0),
                "revenue_change_pct": 100.0 * (p_mult * q_mult - 1.0),
                "projected_units": base_units * q_mult,
                "projected_revenue": base_revenue * p_mult * q_mult,
            })
        return pd.DataFrame(rows)
