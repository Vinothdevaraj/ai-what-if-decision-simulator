from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from whatif.forecast import WalmartForecaster

st.set_page_config(
    page_title="Walmart Retail Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
      [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(18,39,68,.92), rgba(15,27,47,.92));
        border: 1px solid rgba(90,150,210,.25);
        padding: 16px 18px; border-radius: 14px;
      }
      [data-testid="stMetricLabel"] {color: #AFC4DA;}
      [data-testid="stMetricValue"] {color: #F5F9FF;}
      .hero {
        padding: 22px 26px; border-radius: 18px; margin-bottom: 18px;
        background: linear-gradient(110deg,#071B33 0%,#0D3158 58%,#075B85 100%);
        border: 1px solid #1C5C88;
      }
      .hero h1 {color:#F4F8FF; margin:0; font-size:2rem;}
      .hero p {color:#B9D8F2; margin:.35rem 0 0 0;}
      .section-note {color:#91A5BA; font-size:.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

COLORS = {
    "blue": "#38BDF8",
    "cyan": "#22D3EE",
    "green": "#34D399",
    "orange": "#F59E0B",
    "purple": "#A78BFA",
    "red": "#FB7185",
    "text": "#DCE8F5",
    "muted": "#8FA6BD",
    "grid": "rgba(145,166,189,.16)",
}

def polish(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=18, r=18, t=48, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Arial, sans-serif", color=COLORS["text"], size=12),
        title=dict(font=dict(size=16, color="#F1F6FC"), x=0.02, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="#10243A", font_color="#F5F9FF"),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["grid"], zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=COLORS["grid"], zeroline=False)
    return fig

# ---------- Data loading ----------
@st.cache_data
def load_data(file_bytes=None):
    if file_bytes is not None:
        from io import BytesIO
        data = pd.read_csv(BytesIO(file_bytes))
    else:
        project_dir = Path(__file__).resolve().parent

        candidates = [
            project_dir / "data" / "walmart_m5_weekly.csv",
            project_dir / "walmart_m5_weekly.csv",
        ]     
        source = next((p for p in candidates if p.exists()), None)
        if source is None:
           return None
        data = pd.read_csv(source)

    required = {"week_start", "week_end", "units", "revenue", "price"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    data["week_start"] = pd.to_datetime(data["week_start"], errors="coerce")
    data["week_end"] = pd.to_datetime(data["week_end"], errors="coerce")
    for col in ["units", "revenue", "price"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["week_start", "week_end", "units", "revenue", "price"])

    # Keep only complete seven-day observations. The source CSV's final row
    # covers only 23-24 Apr 2016, so including it would distort weekly trends.
    week_length = (data["week_end"] - data["week_start"]).dt.days
    data = data.loc[week_length == 6].copy()

    data = data.sort_values("week_start").drop_duplicates("week_start")
    data["year"] = data["week_start"].dt.year
    data["month"] = data["week_start"].dt.to_period("M").astype(str)
    data["quarter"] = data["week_start"].dt.to_period("Q").astype(str)
    return data.reset_index(drop=True)

st.sidebar.title("📊 Dashboard Controls")
st.sidebar.caption("Walmart M5 weekly retail analytics")
uploaded = st.sidebar.file_uploader("Use another weekly CSV", type=["csv"])
try:
    df = load_data(uploaded.getvalue() if uploaded else None)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if df is None or df.empty:
    st.warning(
        "Dataset not found. Place `walmart_m5_weekly.csv` inside the project's "
        "`data/` folder, or upload the CSV using the sidebar."
    )
    st.stop()

min_date, max_date = df["week_start"].min().date(), df["week_start"].max().date()
date_range = st.sidebar.date_input(
    "Historical date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date
view = df[df["week_start"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))].copy()
if view.empty:
    st.warning("No observations in the selected date range.")
    st.stop()

st.markdown(
    """
    <div class="hero">
      <h1>Walmart Retail Intelligence</h1>
      <p>AI What-If Decision Simulator · Historical performance · Scenario analysis · Risk ranges</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    f"Historical window: {view.week_start.min():%d %b %Y} – "
    f"{view.week_start.max():%d %b %Y} · {len(view):,} complete weekly observations"
)

# ---------- KPI row ----------
total_units = view["units"].sum()
total_revenue = view["revenue"].sum()
avg_price = view["price"].mean()
avg_weekly_revenue = view["revenue"].mean()
peak_idx = view["revenue"].idxmax()
peak_week = view.loc[peak_idx, "week_start"].strftime("%d %b %Y")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total units sold", f"{total_units/1e6:,.2f}M")
k2.metric("Total revenue", f"${total_revenue/1e6:,.2f}M")
k3.metric("Average selling price", f"${avg_price:,.2f}")
k4.metric("Average weekly revenue", f"${avg_weekly_revenue:,.0f}")
st.caption(f"Highest-revenue week in selected period: {peak_week}")

# ---------- Historical performance ----------
st.subheader("01 · Historical performance")
left, right = st.columns(2)
with left:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=view["week_start"], y=view["revenue"], name="Revenue",
        mode="lines", line=dict(color=COLORS["blue"], width=2.5),
        fill="tozeroy", fillcolor="rgba(56,189,248,.10)",
        hovertemplate="%{x|%d %b %Y}<br>Revenue: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(title="Weekly revenue trend", yaxis_title="Revenue ($)")
    st.plotly_chart(polish(fig), width="stretch")
with right:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=view["week_start"], y=view["units"], name="Units sold",
        mode="lines", line=dict(color=COLORS["green"], width=2.5),
        fill="tozeroy", fillcolor="rgba(52,211,153,.09)",
        hovertemplate="%{x|%d %b %Y}<br>Units: %{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(title="Weekly units sold", yaxis_title="Units")
    st.plotly_chart(polish(fig), width="stretch")

# ---------- Price and demand ----------
st.subheader("02 · Price and demand relationship")
left, right = st.columns([1.35, 1])
with left:
    fig = px.scatter(
        view, x="price", y="units", color="year",
        color_continuous_scale="Tealgrn", opacity=.78,
        hover_data={"week_start": True, "revenue": ":,.0f", "year": True},
        labels={"price": "Average price ($)", "units": "Units sold", "year": "Year"},
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=.5, color="#DCE8F5")))
    fig.update_layout(title="Weekly price vs. units sold")
    st.plotly_chart(polish(fig), width="stretch")
with right:
    monthly = view.groupby("month", as_index=False).agg(
        avg_price=("price", "mean"), units=("units", "sum")
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month"], y=monthly["avg_price"], name="Average price",
        marker_color=COLORS["purple"],
        hovertemplate="%{x}<br>Average price: $%{y:.2f}<extra></extra>",
    ))
    fig.update_layout(title="Monthly average price", yaxis_title="Price ($)")
    fig.update_xaxes(tickangle=-45, nticks=8)
    st.plotly_chart(polish(fig), width="stretch")

# ---------- Annual summary ----------
st.subheader("03 · Year-over-year business performance")
annual = view.groupby("year", as_index=False).agg(
    revenue=("revenue", "sum"),
    units=("units", "sum"),
    avg_price=("price", "mean"),
)
left, right = st.columns(2)
with left:
    fig = px.bar(
        annual, x="year", y="revenue", text_auto=".3s",
        color="revenue", color_continuous_scale="Blues",
        labels={"year": "Year", "revenue": "Revenue ($)"},
    )
    fig.update_layout(title="Annual revenue", coloraxis_showscale=False)
    st.plotly_chart(polish(fig), width="stretch")
with right:
    fig = px.bar(
        annual, x="year", y="units", text_auto=".3s",
        color="units", color_continuous_scale="Teal",
        labels={"year": "Year", "units": "Units sold"},
    )
    fig.update_layout(title="Annual units sold", coloraxis_showscale=False)
    st.plotly_chart(polish(fig), width="stretch")

with st.expander("View annual summary table"):
    display = annual.copy()
    display["revenue"] = display["revenue"].map(lambda x: f"${x:,.0f}")
    display["units"] = display["units"].map(lambda x: f"{x:,.0f}")
    display["avg_price"] = display["avg_price"].map(lambda x: f"${x:.2f}")
    st.dataframe(display, width="stretch", hide_index=True)

# ---------- What-if scenario ----------
st.subheader("04 · What-if price scenario")
st.markdown(
    '<p class="section-note">Scenario outputs are assumption-based simulations, '
    'not a causal estimate of Walmart price response.</p>',
    unsafe_allow_html=True,
)
c1, c2, c3 = st.columns(3)
with c1:
    price_change = st.slider("Price change (%)", -30, 30, 10, 1)
with c2:
    elasticity = st.slider("Assumed price elasticity", -2.5, -0.5, -1.5, .1)
with c3:
    horizon = st.slider("Forecast horizon (weeks)", 4, 52, 52, 4)

simulations = st.sidebar.slider("Monte Carlo simulations", 1000, 20000, 10000, 1000)
elasticity_sd = st.sidebar.slider("Elasticity uncertainty (SD)", 0.0, 0.75, 0.25, 0.05)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=999999, value=42)
rng = np.random.default_rng(int(seed))
price_multiplier = 1 + price_change / 100

# Resample observed weeks to represent a possible future horizon.
sample_idx = rng.integers(0, len(view), size=(simulations, horizon))
sample_units = view["units"].to_numpy()[sample_idx]
sample_revenue = view["revenue"].to_numpy()[sample_idx]
sample_price = view["price"].to_numpy()[sample_idx]
baseline_units = sample_units.sum(axis=1)
baseline_revenue = sample_revenue.sum(axis=1)
elasticity_draws = rng.normal(elasticity, elasticity_sd, size=(simulations, 1))
scenario_units = (sample_units * np.power(price_multiplier, elasticity_draws)).sum(axis=1)
scenario_revenue = (
    sample_units * np.power(price_multiplier, elasticity_draws)
    * sample_price * price_multiplier
).sum(axis=1)
unit_delta = scenario_units - baseline_units
revenue_delta = scenario_revenue - baseline_revenue

base_u = float(baseline_units.mean())
base_r = float(baseline_revenue.mean())
scenario_u = float(scenario_units.mean())
scenario_r = float(scenario_revenue.mean())
unit_pct = (scenario_u / base_u - 1) * 100 if base_u else 0
revenue_pct = (scenario_r / base_r - 1) * 100 if base_r else 0
u_ci = np.percentile(unit_delta, [5, 95])
r_ci = np.percentile(revenue_delta, [5, 95])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Projected units", f"{scenario_u:,.0f}", f"{unit_pct:+.1f}%")
m2.metric("Projected revenue", f"${scenario_r:,.0f}", f"{revenue_pct:+.1f}%")
m3.metric("Baseline units", f"{base_u:,.0f}")
m4.metric("Baseline revenue", f"${base_r:,.0f}")

left, right = st.columns(2)
with left:
    comp = pd.DataFrame({
        "Measure": ["Units sold", "Revenue ($M)"],
        "Baseline": [base_u, base_r / 1e6],
        "Scenario": [scenario_u, scenario_r / 1e6],
    })
    fig = go.Figure()
    fig.add_trace(go.Bar(x=comp["Measure"], y=comp["Baseline"], name="Baseline",
                         marker_color="#64748B"))
    fig.add_trace(go.Bar(x=comp["Measure"], y=comp["Scenario"], name="Scenario",
                         marker_color=COLORS["blue"]))
    fig.update_layout(title="Baseline vs. scenario", barmode="group")
    st.plotly_chart(polish(fig), width="stretch")
with right:
    dist = pd.DataFrame({
        "Revenue change ($)": revenue_delta,
        "Units change": unit_delta,
    })
    fig = px.histogram(
        dist, x="Revenue change ($)", nbins=45,
        color_discrete_sequence=[COLORS["purple"]],
        title="Simulated revenue impact distribution",
    )
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["orange"])
    fig.update_layout(yaxis_title="Simulation count")
    st.plotly_chart(polish(fig), width="stretch")

st.markdown("**90% simulation interval for change vs. baseline**")
ci1, ci2 = st.columns(2)
ci1.info(f"Units: {u_ci[0]:+,.0f} to {u_ci[1]:+,.0f}")
ci2.info(f"Revenue: ${r_ci[0]:+,.0f} to ${r_ci[1]:+,.0f}")

with st.expander("Assumptions, methodology and limitations"):
    st.markdown(
        f"""
        - Historical weekly observations are resampled with replacement to create
          {horizon}-week scenario paths.
        - Price change: **{price_change:+d}%**.
        - Price elasticity is user-specified: **{elasticity:.2f}**.
        - Elasticity uncertainty is represented by a normal draw with SD
          **{elasticity_sd:.2f}** for each simulation.
        - Demand is adjusted using the constant-elasticity relationship
          `units × (1 + price_change) ^ elasticity`.
        - Revenue is calculated from adjusted units and adjusted price.
        - Intervals are simulation percentiles, not guaranteed confidence bounds.
        - This analysis does not establish causal price elasticity. Other factors,
          seasonality, promotions, inventory and product mix may affect outcomes.
        """
    )
# ---------- Weekly sales forecasting ----------
st.divider()
st.subheader("05 · Weekly Sales Forecast")

st.markdown(
    '<p class="section-note">Weekly sales projections using a '
    'trend-seasonal forecasting method.</p>',
    unsafe_allow_html=True,
)

forecast_horizon = st.slider(
    "Forecast horizon (weeks)",
    min_value=4,
    max_value=52,
    value=12,
    step=4,
    key="forecast_horizon",
)

try:
    forecaster = WalmartForecaster(df)
    forecast_results = forecaster.forecast(forecast_horizon)

    units_forecast = forecast_results["units"].copy()
    evaluation = forecaster.evaluate(test_size=26)

    units_metrics = forecaster.metrics(
        evaluation["units"]["actual"],
        evaluation["units"]["trend_seasonal"],
    )

    revenue_metrics = forecaster.metrics(
        evaluation["revenue"]["actual"],
        evaluation["revenue"]["trend_seasonal"],
    )

    revenue_forecast = forecast_results["revenue"].copy()

    total_units = units_forecast["prediction"].sum()
    total_revenue = revenue_forecast["prediction"].sum()

    forecast_end = units_forecast["week_start"].iloc[-1]
    st.markdown("### Forecast Model Evaluation")
    st.caption("26-week chronological walk-forward evaluation")

    eval1, eval2, eval3 = st.columns(3)

    eval1.metric("Units MAE", f"{units_metrics['MAE']:,.0f}")
    eval2.metric("Units RMSE", f"{units_metrics['RMSE']:,.0f}")
    eval3.metric("Units MAPE", f"{units_metrics['MAPE']:.2f}%")

    rev1, rev2, rev3 = st.columns(3)

    rev1.metric("Revenue MAE", f"${revenue_metrics['MAE']:,.0f}")
    rev2.metric("Revenue RMSE", f"${revenue_metrics['RMSE']:,.0f}")
    rev3.metric("Revenue MAPE", f"{revenue_metrics['MAPE']:.2f}%")

    fc1, fc2, fc3 = st.columns(3)

    fc1.metric("Forecast units", f"{total_units:,.0f}")
    fc2.metric("Forecast revenue", f"${total_revenue:,.0f}")
    fc3.metric("Forecast horizon", f"{forecast_horizon} weeks")


    forecast_chart = pd.DataFrame({
        "week_start": pd.concat(
            [df["week_start"], units_forecast["week_start"]],
            ignore_index=True,
        ),
        "units": pd.concat(
            [df["units"], units_forecast["prediction"]],
            ignore_index=True,
        ),
        "type": (
            ["Historical"] * len(df)
            + ["Forecast"] * len(units_forecast)
        ),
    })

    fig = px.line(
        forecast_chart,
        x="week_start",
        y="units",
        color="type",
        color_discrete_map={
            "Historical": COLORS["blue"],
            "Forecast": COLORS["orange"],
        },
        title="Historical vs. forecasted weekly units",
    )

    fig.update_layout(yaxis_title="Units sold")
    st.plotly_chart(polish(fig), width="stretch")

    with st.expander("View weekly forecast data"):
        forecast_table = pd.DataFrame({
            "Week": units_forecast["week_start"],
            "Predicted units": units_forecast["prediction"],
            "Predicted revenue": revenue_forecast["prediction"],
        })

        st.dataframe(
            forecast_table,
            width="stretch",
            hide_index=True,
        )

except Exception as exc:
    st.error(f"Forecast could not be generated: {exc}")

st.divider()
st.caption(
    "AI What-If Decision Simulator · Walmart M5 weekly aggregate data · "
    "Use scenario results as decision-support illustrations, not operational forecasts."
)
