"""Plain-language reporting of scenario results."""
from __future__ import annotations

import numpy as np

from .model import DemandModel
from .simulate import ScenarioResult


def _n(x: float) -> str:
    return f"{x:,.0f}"


def _signed(x: float) -> str:
    return f"{x:+,.0f}"


def verdict(result: ScenarioResult) -> str:
    d = result.delta("profit")
    mean, p = float(d.mean()), float((d > 0).mean())
    lo, hi = np.quantile(d, [0.05, 0.95])
    word = "increase" if mean >= 0 else "decrease"
    if p >= 0.95:
        call = "Very likely better than business-as-usual"
    elif p >= 0.75:
        call = "Probably better than business-as-usual"
    elif p > 0.25:
        call = "Inconclusive: the data cannot reliably say whether this helps or hurts"
    elif p > 0.05:
        call = "Probably worse than business-as-usual"
    else:
        call = "Very likely worse than business-as-usual"
    return (f"{call}. Expected profit {word}: {_signed(mean)} over {result.horizon} weeks "
            f"(90% interval {_signed(lo)} to {_signed(hi)}); P(profit improves) = {p:.0%}.")


def format_answer(question: str, result: ScenarioResult, model: DemandModel, notes=None,
                  n_sims: int | None = None) -> str:
    t = result.table()
    sc = result.scenario
    lines = [
        f"Question : {question}",
        f"Simulated: {sc.describe()}  |  {result.horizon}-week horizon"
        + (f"  |  {n_sims:,} Monte Carlo runs" if n_sims else ""),
        "",
        f"{'':<10}{'Baseline':>14}{'Scenario':>14}{'Change':>14}{'90% interval of change':>30}{'P(up)':>8}",
    ]
    for m, label in (("profit", "Profit"), ("revenue", "Revenue"), ("units", "Units")):
        r = t.loc[m]
        lines.append(
            f"{label:<10}{_n(r.baseline):>14}{_n(r.scenario):>14}{_signed(r.delta):>14}"
            f"{'[' + _signed(r.delta_p5) + ', ' + _signed(r.delta_p95) + ']':>30}{r.prob_up:>8.0%}")
    lines += ["", "Verdict  : " + verdict(result), ""]

    e, se = model.price_elasticity, model.coef_se("log_price")
    b, bse = model.marketing_elasticity, model.coef_se("log_marketing")
    naive_e = float(model.naive_beta[6])
    ev = (f"Evidence  : price elasticity {e:.2f} (95% CI {e - 1.96 * se:.2f} to {e + 1.96 * se:.2f}); "
          f"marketing elasticity {b:.2f} (95% CI {b - 1.96 * bse:.2f} to {b + 1.96 * bse:.2f}).")
    lines.append(ev)
    if model.method == "iv":
        lines.append(f"            Naive regression would say {naive_e:.2f} (price endogeneity bias); "
                     f"first-stage F = {model.first_stage_f:.0f}"
                     + ("" if model.first_stage_f >= 10 else "  ** weak instrument: treat price results with caution **"))
    else:
        lines.append("            ** Using naive OLS: price effects are likely biased towards 'less sensitive'. **")
    d = result.delta("profit")
    if d.std() < 1e-9 * max(1.0, abs(d.mean())):
        lines.append("Note      : This change only moves costs (no modelled effect on demand), so the "
                     "result is exact rather than uncertain.")
    for note in notes or []:
        lines.append("Note      : " + note)
    return "\n".join(lines)
