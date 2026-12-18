"""End-to-end demo: answers the four headline questions, runs sensitivity + validation, writes outputs/."""
from pathlib import Path

from whatif import WhatIfEngine
from whatif.plots import plot_elasticity, plot_scenarios, plot_tornado
from whatif.report import format_answer
from whatif.validate import calibration_study, summarise

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

QUESTIONS = [
    ("Prices +10%", "What if product prices increase by 10%?"),
    ("Marketing spend \u00d72", "What if marketing spending doubles?"),
    ("Employee costs +10%", "What if employee costs increase by 10%?"),
    ("Demand \u221220%", "What if demand decreases by 20%?"),
]

engine = WhatIfEngine.demo(n_sims=10_000, seed=0)
md = ["# AI Decision Simulator - What-If Engine: demo output\n",
      "Synthetic business history: 208 weeks. All answers cover the next 52 weeks.\n",
      "## Fitted causal demand model\n", "```", engine.model.summary().round(3).to_string(), "```\n",
      "## What-if questions\n"]

labelled = []
for label, q in QUESTIONS:
    parsed, res = engine.ask(q)
    text = format_answer(parsed.text, res, engine.model, parsed.notes, engine.n_sims)
    print(text, "\n" + "-" * 90)
    md += ["```", text, "```\n"]
    labelled.append((label, res))

tor = engine.tornado(0.10)
glob = engine.global_sensitivity()
md += ["## Local sensitivity (tornado)\n", "```", tor.round(0).to_string(index=False), "```\n",
       "## Global sensitivity (variance-based)\n", "```", glob.round(4).to_string(index=False),
       f"interaction share: {glob.attrs['interaction_share']:.3f}", "```\n"]

print("Running calibration study (200 simulated business histories)...")
scen, coef = calibration_study(n_seeds=200, n_sims=2000)
s, c = summarise(scen, coef)
md += ["## Validation against known ground truth (200 simulated histories)\n", "```",
       s.round(3).to_string(index=False), "", c.round(3).to_string(index=False), "```\n"]
print(s.round(3).to_string(index=False)); print(c.round(3).to_string(index=False))

plot_scenarios(labelled, str(OUT / "scenarios.png"), engine.n_sims)
plot_tornado(tor, str(OUT / "tornado.png"))
plot_elasticity(coef, -1.6, str(OUT / "elasticity_iv_vs_ols.png"))
(OUT / "demo_report.md").write_text("\n".join(md))
print("\nWrote", sorted(p.name for p in OUT.iterdir()))
