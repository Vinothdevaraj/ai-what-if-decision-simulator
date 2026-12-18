"""High-level API: load data -> fit causal model -> answer what-if questions."""
from __future__ import annotations

import pandas as pd

from .data import generate_data
from .model import DemandModel, REQUIRED_COLUMNS, fit_demand
from .parser import ParsedQuestion, parse_question
from .report import format_answer
from .sensitivity import global_sensitivity, tornado
from .simulate import (Baseline, Scenario, ScenarioResult, build_baseline, run_scenarios)


class WhatIfEngine:
    """Fit once, then ask as many what-if questions as you like."""

    def __init__(self, data: pd.DataFrame, method: str = "iv", horizon: int = 52,
                 n_sims: int = 10_000, seed: int = 0):
        missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            raise ValueError(f"data is missing required columns: {missing}")
        if "date" in data.columns:
            data = data.sort_values("date")
        self.data = data.reset_index(drop=True)
        self.method, self.horizon, self.n_sims, self.seed = method, horizon, n_sims, seed
        self.model: DemandModel = fit_demand(self.data, method)
        self.base: Baseline = build_baseline(self.data, horizon)

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_csv(cls, path: str, **kw) -> "WhatIfEngine":
        df = pd.read_csv(path, parse_dates=["date"]) if "date" in pd.read_csv(path, nrows=0).columns \
            else pd.read_csv(path)
        return cls(df, **kw)

    @classmethod
    def demo(cls, data_seed: int = 0, **kw) -> "WhatIfEngine":
        df, _ = generate_data(seed=data_seed)
        return cls(df, **kw)

    # -- asking questions ---------------------------------------------------
    def _support_notes(self, base: Baseline, sc: Scenario) -> list:
        """Warn when a scenario pushes a lever outside the range the data has actually seen."""
        notes = []
        for lever in ("price", "marketing"):
            mult = getattr(sc, lever)
            if mult == 1.0:
                continue
            new = getattr(base, lever) * mult
            lo, hi = float(self.data[lever].min()), float(self.data[lever].max())
            if new < lo or new > hi:
                notes.append(f"Extrapolation warning: the scenario {lever} level ({new:,.1f}) is outside the "
                             f"range in your history ({lo:,.1f} to {hi:,.1f}), so the demand response there "
                             f"is an assumption rather than an observation.")
        return notes

    def ask(self, question: str) -> tuple[ParsedQuestion, ScenarioResult]:
        parsed = parse_question(question)
        base = build_baseline(self.data, parsed.horizon_weeks) if parsed.horizon_weeks else self.base
        parsed.notes.extend(self._support_notes(base, parsed.scenario))
        res = run_scenarios(self.model, base, [parsed.scenario], n=self.n_sims, seed=self.seed)
        return parsed, res[parsed.scenario.name]

    def answer(self, question: str) -> str:
        parsed, res = self.ask(question)
        return format_answer(parsed.text, res, self.model, parsed.notes, self.n_sims)

    def run(self, scenarios: list[Scenario]) -> dict:
        return run_scenarios(self.model, self.base, scenarios, n=self.n_sims, seed=self.seed)

    # -- sensitivity --------------------------------------------------------
    def tornado(self, swing: float = 0.10) -> pd.DataFrame:
        return tornado(self.model, self.base, swing=swing, seed=self.seed)

    def global_sensitivity(self, **kw) -> pd.DataFrame:
        return global_sensitivity(self.model, self.base, seed=self.seed, **kw)
