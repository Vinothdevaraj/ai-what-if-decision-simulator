"""CLI for assumption-based Walmart M5 scenarios.

Example:
python -m whatif.walmart_cli --data data/walmart_m5_weekly.csv --price-change 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .walmart import WalmartScenarioEngine


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="walmart-whatif",
        description="Assumption-based what-if scenarios for aggregated Walmart M5 weekly data",
    )
    parser.add_argument("--data", required=True, help="Path to walmart_m5_weekly.csv")
    parser.add_argument("--price-change", type=float, required=True, help="Price change in percent, e.g. 10 or -5")
    parser.add_argument("--elasticity", type=float, default=-1.5, help="Assumed price elasticity (default -1.5)")
    parser.add_argument("--elasticity-sd", type=float, default=0.25, help="Assumed elasticity SD (default 0.25)")
    parser.add_argument("--horizon", type=int, default=52, help="Projection horizon in weeks")
    parser.add_argument("--sims", type=int, default=10000, help="Monte Carlo runs")
    parser.add_argument("--lookback", type=int, default=52, help="Historical weeks used for resampling")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/walmart", help="Output directory")
    args = parser.parse_args(argv)

    engine = WalmartScenarioEngine.from_csv(args.data)
    result = engine.run(
        price_change_pct=args.price_change,
        elasticity=args.elasticity,
        elasticity_sd=args.elasticity_sd,
        horizon=args.horizon,
        n_sims=args.sims,
        seed=args.seed,
        lookback=args.lookback,
    )
    sensitivity = engine.sensitivity(
        args.price_change, horizon=args.horizon, lookback=args.lookback
    )

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "walmart_scenario_report.txt"
    summary_path = out / "walmart_scenario_summary.csv"
    sensitivity_path = out / "walmart_elasticity_sensitivity.csv"
    chart_path = out / "walmart_scenario_chart.png"

    report_path.write_text(result.report(), encoding="utf-8")
    result.summary().to_csv(summary_path)
    sensitivity.to_csv(sensitivity_path, index=False)

    
    # Professional business scenario chart
    s = result.summary()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#F7F8FA")

    metrics = [
        ("units", "Projected Units", "Units"),
        ("revenue", "Projected Revenue", "Revenue"),
    ]

    for ax, (metric, title, ylabel) in zip(axes, metrics):
        baseline = s.loc[metric, "baseline_mean"]
        scenario = s.loc[metric, "scenario_mean"]
        change_pct = s.loc[metric, "change_pct"]
        low = s.loc[metric, "change_p5"]
        high = s.loc[metric, "change_p95"]

        values = [baseline, scenario]
        bars = ax.bar(
            ["Baseline", "Scenario"],
            values,
            color=["#94A3B8", "#2563EB"],
            width=0.55,
            edgecolor="white",
            linewidth=1.2
        )

        ax.set_title(title, fontsize=15, fontweight="bold", pad=18)
        ax.set_ylabel(f"{ylabel} over {args.horizon} weeks")
        ax.set_facecolor("#F7F8FA")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)

        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, pos: f"{x / 1_000_000:.1f}M")
        )

        # Values above bars
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value / 1_000_000:.2f}M",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=11,
                fontweight="bold"
            )

        # Scenario change and actual interval of change
        interval_text = (
            f"Change: {change_pct:+.1f}%\n"
            f"90% change interval:\n"
            f"[{low / 1_000_000:+.2f}M, {high / 1_000_000:+.2f}M]"
        )

        ax.text(
            0.5, 0.96,
            interval_text,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="white",
                edgecolor="#CBD5E1"
            )
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Walmart M5 | Price Scenario: {args.price_change:+.1f}%\n"
        f"Assumed elasticity: {args.elasticity:.2f} | "
        f"Horizon: {args.horizon} weeks | "
        f"Simulations: {args.sims:,}",
        fontsize=16,
        fontweight="bold",
        y=1.04
    )

    fig.text(
        0.5, 0.01,
        "Assumption-based scenario analysis — not a causal forecast.",
        ha="center",
        fontsize=10,
        color="#475569"
    )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


    print(result.report())
    print("\nELASTICITY SENSITIVITY")
    print(sensitivity.round(2).to_string(index=False))
    print(f"\nSaved files to: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
