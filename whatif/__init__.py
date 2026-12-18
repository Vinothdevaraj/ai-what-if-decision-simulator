"""AI Decision Simulator - What-If Engine.

Causal demand model (2SLS) + Monte Carlo scenario simulation + sensitivity analysis.
"""
from .data import TrueParams, generate_data
from .engine import WhatIfEngine
from .model import DemandModel, fit_demand
from .parser import ParseError, parse_question
from .sensitivity import global_sensitivity, tornado
from .simulate import Scenario, build_baseline, run_scenarios

__all__ = ["WhatIfEngine", "Scenario", "fit_demand", "DemandModel", "generate_data", "TrueParams",
           "parse_question", "ParseError", "build_baseline", "run_scenarios", "tornado",
           "global_sensitivity"]
