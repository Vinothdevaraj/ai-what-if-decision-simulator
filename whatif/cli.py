"""Command-line interface:  python -m whatif "What if prices increase by 10%?" """
from __future__ import annotations

import argparse
import sys

from .engine import WhatIfEngine
from .parser import ParseError


def _print_sensitivity(engine: WhatIfEngine) -> None:
    print("\nLOCAL SENSITIVITY (change in expected annual profit for +/-10% on each lever)")
    t = engine.tornado(0.10)
    for _, r in t.iterrows():
        print(f"  {r.label:<20} -10%: {r.minus:>+12,.0f}   +10%: {r.plus:>+12,.0f}")
    print("\nGLOBAL SENSITIVITY (share of profit variance explained, levers + model uncertainty)")
    g = engine.global_sensitivity()
    for _, r in g.iterrows():
        print(f"  {r.factor:<36} S1 = {r.first_order_share:>5.1%}   rank corr = {r.spearman:+.2f}")
    print(f"  {'Interactions between factors':<36} S1 = {g.attrs['interaction_share']:>5.1%}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="whatif", description="AI Decision Simulator - What-If Engine")
    ap.add_argument("question", nargs="*", help="e.g. 'What if marketing spending doubles?'")
    ap.add_argument("--data", help="CSV with columns: units, price, unit_cost, marketing, payroll "
                                   "(weekly, one row per week; optional 'date'). Omit to use built-in demo data.")
    ap.add_argument("--method", choices=["iv", "ols"], default="iv", help="demand estimator (default: iv)")
    ap.add_argument("--horizon", type=int, default=52, help="planning horizon in weeks (default 52)")
    ap.add_argument("--sims", type=int, default=10_000, help="Monte Carlo runs (default 10000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sensitivity", action="store_true", help="also print tornado + global sensitivity")
    ap.add_argument("--model-summary", action="store_true", help="print fitted demand-model coefficients")
    args = ap.parse_args(argv)

    kw = dict(method=args.method, horizon=args.horizon, n_sims=args.sims, seed=args.seed)
    engine = WhatIfEngine.from_csv(args.data, **kw) if args.data else WhatIfEngine.demo(**kw)
    if not args.data:
        print("(no --data given: using built-in synthetic demo data, 208 weeks)\n")

    if args.model_summary:
        print(engine.model.summary().round(3).to_string(), "\n")

    questions = [" ".join(args.question)] if args.question else []
    if not questions and sys.stdin.isatty():
        print("Ask a what-if question (blank line to quit).")
        while True:
            try:
                q = input("what-if> ").strip()
            except EOFError:
                break
            if not q:
                break
            try:
                print("\n" + engine.answer(q) + "\n")
            except ParseError as exc:
                print(f"  {exc}\n")
    for q in questions:
        try:
            print(engine.answer(q))
        except ParseError as exc:
            print(exc)
            return 2
    if args.sensitivity:
        _print_sensitivity(engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
