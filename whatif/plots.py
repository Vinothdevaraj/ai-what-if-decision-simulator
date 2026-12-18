"""Static charts (PNG). Colours follow the validated default palette: slot 1 blue, slot 2 orange."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.facecolor": "white", "figure.facecolor": "white",
})


def _k(v: float) -> str:
    return f"{v / 1000:+,.0f}k"


def _style(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _titles(fig, title: str, subtitle: str):
    fig.text(0.02, 0.965, title, fontsize=13, fontweight="bold", ha="left", va="top", color=INK)
    fig.text(0.02, 0.905, subtitle, fontsize=9.5, ha="left", va="top", color=INK2)


def plot_scenarios(labelled_results, path: str, n_sims: int | None = None) -> None:
    """Expected change in profit with a 90% interval, one row per what-if."""
    rows = []
    for label, res in labelled_results:
        d = res.delta("profit")
        rows.append((label, d.mean(), *np.quantile(d, [0.05, 0.95])))
    rows.sort(key=lambda r: r[1])                       # biggest loss at the bottom
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    fig.subplots_adjust(left=0.26, right=0.93, top=0.76, bottom=0.17)
    y = np.arange(len(rows))
    for i, (label, m, lo, hi) in enumerate(rows):
        exact = (hi - lo) < 1e-6 * max(1.0, abs(m))
        if not exact:
            ax.hlines(i, lo, hi, color=BLUE, linewidth=3, alpha=0.55, zorder=2)
        ax.plot(m, i, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=3)
        txt = _k(m) + ("  (exact)" if exact else "")
        ax.text(max(hi, m) + 8000, i, txt, va="center", ha="left", fontsize=9.5, color=INK)
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(min(r[2] for r in rows) - 30000, max(r[3] for r in rows) + 75000)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:+,.0f}k" if v else "0")
    ax.set_xlabel("Change in 52-week profit vs. business-as-usual")
    _style(ax)
    _titles(fig, "What each decision does to annual profit",
            "Dot = expected change, bar = 90% interval" + (f" ({n_sims:,} Monte Carlo runs)" if n_sims else ""))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_tornado(tornado_df, path: str, swing: float = 0.10) -> None:
    df = tornado_df.sort_values("swing", ascending=True)      # largest on top
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    fig.subplots_adjust(left=0.22, right=0.93, top=0.76, bottom=0.17)
    y = np.arange(len(df))
    h = 0.34
    ax.barh(y + h / 2 + 0.01, df["plus"], height=h, color=BLUE, label=f"+{swing:.0%}", zorder=2)
    ax.barh(y - h / 2 - 0.01, df["minus"], height=h, color=ORANGE, label=f"\u2212{swing:.0%}", zorder=2)
    span = max(df["plus"].abs().max(), df["minus"].abs().max())
    for i, (p, m) in enumerate(zip(df["plus"], df["minus"])):
        ax.text(p + (0.02 * span if p >= 0 else -0.02 * span), i + h / 2 + 0.01, _k(p), va="center",
                ha="left" if p >= 0 else "right", fontsize=8.5, color=INK)
        ax.text(m + (0.02 * span if m >= 0 else -0.02 * span), i - h / 2 - 0.01, _k(m), va="center",
                ha="left" if m >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    ax.set_yticks(y, df["label"])
    ax.set_xlim(-1.3 * span, 1.3 * span)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:+,.0f}k" if v else "0")
    ax.set_xlabel("Change in expected 52-week profit")
    ax.legend(title="Lever moves by", loc="lower right", frameon=False, fontsize=9, title_fontsize=9)
    _style(ax)
    _titles(fig, "Which lever moves profit most?",
            f"Change in expected annual profit when each lever moves \u00b1{swing:.0%}, all else equal")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_elasticity(coef_df, true_value: float, path: str) -> None:
    """Why causal inference matters: sampling distribution of the price-elasticity estimate."""
    iv = coef_df.loc[coef_df.method == "iv", "elasticity"].to_numpy()
    ols = coef_df.loc[coef_df.method == "ols", "elasticity"].to_numpy()
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.17)
    bins = np.linspace(min(iv.min(), ols.min()) - 0.02, max(iv.max(), ols.max()) + 0.02, 34)
    ax.hist(ols, bins=bins, color=ORANGE, label=f"Naive regression (average {ols.mean():.2f})", zorder=2,
            edgecolor="white", linewidth=1)
    ax.hist(iv, bins=bins, color=BLUE, label=f"Causal / instrumental variables (average {iv.mean():.2f})",
            zorder=2, edgecolor="white", linewidth=1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)            # headroom so the legend clears the bars
    ax.axvline(true_value, color=INK, linewidth=1.4, linestyle=(0, (4, 3)), zorder=3)
    ax.text(true_value, ax.get_ylim()[1] * 1.02, f"true value {true_value:.1f}", ha="center", va="bottom",
            fontsize=9, color=INK)
    ax.set_xlabel("Estimated price elasticity (one estimate per simulated business history)")
    ax.set_ylabel("Number of histories")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    _style(ax, "y")
    _titles(fig, "Naive regression gets price sensitivity wrong",
            "Managers raise prices when demand is hot, so a plain fit sees customers as less price-sensitive than they are")
    fig.savefig(path, dpi=160)
    plt.close(fig)
