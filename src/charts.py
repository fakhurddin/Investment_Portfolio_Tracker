"""Plotly charts in the app's dark style: few lines, soft grids, clear colours, no chart titles
(each chart sits in a card that already has a title and a one-line explanation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.portfolio_engine import (
    compute_cumulative_returns,
    compute_drawdown_series,
    compute_monthly_returns,
)
from src.theme import AMBER, BG, BLUE, BORDER, FONT, GREEN, GREY, MUTED, PALETTE, RED, SURFACE, TEXT

GRID = "rgba(237, 232, 227, 0.07)"
REFERENCE_LINE = "rgba(237, 232, 227, 0.28)"
HEIGHT = 340


def category_colors(values) -> dict[str, str]:
    """The same category always gets the same colour in every chart."""
    names = sorted({str(v) for v in values})
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}


def _style(fig: go.Figure, height: int = HEIGHT, hovermode: str = "x unified",
           y_suffix: str = "", x_suffix: str = "", y_prefix: str = "") -> go.Figure:
    """Transparent background, soft grid, no axis titles (cards explain the chart), legend on top."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=12),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(family=FONT, color=TEXT, size=13)),
        margin=dict(l=4, r=12, t=32, b=4),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="",
                    bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=12), itemsizing="constant"),
        xaxis=dict(showgrid=False, zeroline=False, showline=False, ticksuffix=x_suffix, ticks=""),
        yaxis=dict(gridcolor=GRID, zeroline=False, showline=False, ticksuffix=y_suffix, tickprefix=y_prefix,
                   ticks="", nticks=6),
    )
    return fig


def _empty(height: int = HEIGHT) -> go.Figure:
    return _style(go.Figure(), height=height, hovermode="closest")


def _line(series: pd.Series, name: str, color: str, hover: str, benchmark: bool = False, **extra) -> go.Scatter:
    return go.Scatter(
        x=series.index, y=series.values, mode="lines", name=name,
        line=dict(color=color, width=1.6 if benchmark else 2.6, dash="dot" if benchmark else None, shape="spline",
                  smoothing=0.4),
        hovertemplate=f"{hover}<extra>{name}</extra>", **extra)


def plot_cumulative_performance(portfolio_returns: pd.Series, benchmark_returns: pd.Series,
                                benchmark_label: str) -> go.Figure:
    """Total % return of the portfolio and the benchmark since the start of the period."""
    fig = go.Figure()
    if not benchmark_returns.empty:
        fig.add_trace(_line(compute_cumulative_returns(benchmark_returns) * 100.0, benchmark_label, GREY,
                            "%{y:+.1f}%", benchmark=True))
    if not portfolio_returns.empty:
        fig.add_trace(_line(compute_cumulative_returns(portfolio_returns) * 100.0, "Your portfolio", BLUE, "%{y:+.1f}%"))
    fig.add_hline(y=0.0, line_dash="dot", line_color=REFERENCE_LINE, line_width=1)
    fig = _style(fig, height=380, y_suffix="%")
    fig.update_layout(legend_traceorder="reversed")   # "Your portfolio" first, drawn on top
    return fig


def plot_monthly_returns(portfolio_returns: pd.Series) -> go.Figure:
    """Return in each month: green bars gained, red bars lost (last 24 months)."""
    monthly = compute_monthly_returns(portfolio_returns).tail(24)
    if monthly.empty:
        return _empty()
    vals = monthly.values * 100.0
    labels = monthly.index.strftime("%b<br>%y" if len(monthly) > 12 else "%b<br>%Y")
    fig = go.Figure(go.Bar(
        x=labels, y=vals, marker=dict(color=[GREEN if v >= 0 else RED for v in vals], cornerradius=5),
        hovertemplate="%{y:+.1f}%<extra></extra>", showlegend=False))
    fig.add_hline(y=0.0, line_color=REFERENCE_LINE, line_width=1)
    fig = _style(fig, y_suffix="%", hovermode="x")
    fig.update_layout(bargap=0.35)
    return fig


def plot_drawdown_chart(portfolio_returns: pd.Series, benchmark_returns: pd.Series,
                        benchmark_label: str) -> go.Figure:
    """How far below its previous high the portfolio (and benchmark) was on each day."""
    fig = go.Figure()
    if not benchmark_returns.empty:
        fig.add_trace(_line(compute_drawdown_series(benchmark_returns) * 100.0, benchmark_label, GREY,
                            "%{y:.1f}%", benchmark=True))
    if not portfolio_returns.empty:
        fig.add_trace(_line(compute_drawdown_series(portfolio_returns) * 100.0, "Your portfolio", RED, "%{y:.1f}%",
                            fill="tozeroy", fillcolor="rgba(248, 113, 113, 0.12)"))
    fig = _style(fig, y_suffix="%")
    fig.update_layout(legend_traceorder="reversed")
    return fig


def plot_rolling_volatility(rolling_port_vol: pd.Series, rolling_bench_vol: pd.Series,
                            benchmark_label: str) -> go.Figure:
    """Rolling yearly volatility: how bumpy the ride has been recently."""
    fig = go.Figure()
    if not rolling_bench_vol.empty:
        fig.add_trace(_line(rolling_bench_vol * 100.0, benchmark_label, GREY, "%{y:.1f}%", benchmark=True))
    if not rolling_port_vol.empty:
        fig.add_trace(_line(rolling_port_vol * 100.0, "Your portfolio", AMBER, "%{y:.1f}%"))
    fig = _style(fig, y_suffix="%")
    fig.update_layout(legend_traceorder="reversed")
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Each pair shown once (lower triangle): green = moves independently, red = moves together."""
    if corr_matrix.empty:
        return _empty()
    z = corr_matrix.to_numpy(dtype=float).copy()
    z[np.triu_indices_from(z)] = np.nan            # hide the diagonal and the mirrored half
    rows, cols = list(corr_matrix.index[1:]), list(corr_matrix.columns[:-1])
    z = z[1:, :-1]
    fig = go.Figure(go.Heatmap(
        z=z, x=cols, y=rows, zmin=-1.0, zmax=1.0, showscale=False, xgap=4, ygap=4,
        colorscale=[[0.0, "#0E7490"], [0.5, GREEN], [0.75, AMBER], [1.0, RED]],
        text=[[f"{v:.2f}" if not np.isnan(v) else "" for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(size=13, color=BG), hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>"))
    fig = _style(fig, hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="bottom")
    return fig


def _label_positions(x: pd.Series, y: pd.Series) -> list[str]:
    """Label above each bubble, or beside it when another bubble sits close above."""
    x_span = (x.max() - x.min()) or 1.0
    y_span = (y.max() - y.min()) or 1.0
    positions = []
    for i in range(len(x)):
        crowded = any(
            j != i and abs(x.iloc[j] - x.iloc[i]) / x_span < 0.08 and 0 <= (y.iloc[j] - y.iloc[i]) / y_span < 0.12
            for j in range(len(x)))
        side = "middle right" if x.iloc[i] >= x.median() else "middle left"
        positions.append(side if crowded else "top center")
    return positions


def plot_risk_return_scatter(asset_rr_df: pd.DataFrame) -> go.Figure:
    """Each holding: yearly return (up) against volatility (right); bubble size is its weight."""
    if asset_rr_df.empty:
        return _empty()
    df = asset_rr_df.assign(volatility_pct=asset_rr_df["volatility"] * 100.0,
                            cagr_pct=asset_rr_df["cagr"] * 100.0, weight_pct=asset_rr_df["weight"] * 100.0)
    df["label_pos"] = _label_positions(df["volatility_pct"], df["cagr_pct"])
    fig = px.scatter(df, x="volatility_pct", y="cagr_pct", size="weight_pct", color="asset_class", text="ticker",
                     size_max=38, color_discrete_map=category_colors(df["asset_class"]),
                     custom_data=["ticker", "sector", "weight_pct", "sharpe"])
    for trace in fig.data:   # one trace per asset class; match each point to its label position
        trace.textposition = df.loc[df["asset_class"] == trace.name, "label_pos"].tolist()
    fig.update_traces(
        cliponaxis=False, textfont=dict(color=TEXT, size=12),
        marker=dict(opacity=0.9, line=dict(color=BG, width=1.5)),
        hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>Return %{y:+.1f}% a year<br>"
                       "Volatility %{x:.1f}%<br>Weight %{customdata[2]:.1f}%<extra></extra>"))
    fig.add_hline(y=0.0, line_dash="dot", line_color=REFERENCE_LINE, line_width=1)
    fig = _style(fig, hovermode="closest", x_suffix="%", y_suffix="%")
    fig.update_xaxes(title=dict(text="More swing →", font=dict(size=12, color=MUTED)))
    fig.update_yaxes(title=dict(text="More return →", font=dict(size=12, color=MUTED)))
    return fig


def plot_allocation_donut(holdings_summary: pd.DataFrame, group_col: str) -> go.Figure:
    """Share of value by asset class, sector or ticker, with the total in the middle."""
    if holdings_summary.empty or group_col not in holdings_summary.columns:
        return _empty(320)
    grouped = (holdings_summary.groupby(group_col, as_index=False)["market_value"].sum()
               .sort_values("market_value", ascending=False))
    colors = category_colors(holdings_summary[group_col])
    total = float(grouped["market_value"].sum())
    names = [str(v) for v in grouped[group_col]]
    fig = go.Figure(go.Pie(
        labels=[f"{n}  {v / total:.0%}" for n, v in zip(names, grouped["market_value"])],   # legend shows the share
        values=grouped["market_value"], hole=0.64, sort=False, direction="clockwise", textinfo="none",
        marker=dict(colors=[colors[n] for n in names], line=dict(color=SURFACE, width=3)),
        hovertemplate="<b>%{label}</b><br>$%{value:,.0f}<extra></extra>"))
    fig.add_annotation(text=f"<b>${total / 1000:,.1f}k</b><br><span style='font-size:12px;color:{MUTED}'>total</span>",
                       showarrow=False, font=dict(size=20, color=TEXT, family=FONT))
    fig = _style(fig, height=320, hovermode="closest")
    fig.update_layout(legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.0),
                      margin=dict(l=4, r=4, t=4, b=4))
    return fig


def plot_allocation_treemap(holdings_summary: pd.DataFrame) -> go.Figure:
    """Each box is a holding, sized by value (same colour as in the ticker donut), grouped by asset class."""
    if holdings_summary.empty:
        return _empty(380)
    colors = category_colors(holdings_summary["ticker"])
    by_class = holdings_summary.groupby("asset_class")["market_value"].sum()
    ids = [f"class::{c}" for c in by_class.index] + list(holdings_summary["ticker"])
    fig = go.Figure(go.Treemap(
        ids=ids,
        labels=list(by_class.index) + list(holdings_summary["ticker"]),
        parents=[""] * len(by_class) + [f"class::{c}" for c in holdings_summary["asset_class"]],
        values=list(by_class.values) + list(holdings_summary["market_value"]),
        branchvalues="total", sort=True,
        marker=dict(colors=[SURFACE] * len(by_class) + [colors[t] for t in holdings_summary["ticker"]],
                    line=dict(color=SURFACE, width=3), cornerradius=10, pad=dict(t=26, l=4, r=4, b=4)),
        texttemplate="<b>%{label}</b><br>%{percentRoot:.0%}", textposition="middle center",
        insidetextfont=dict(size=15),
        textfont=dict(family=FONT, size=15, color=[TEXT] * len(by_class) + [BG] * len(holdings_summary)),
        pathbar=dict(visible=False), root_color="rgba(0,0,0,0)",
        hovertemplate="<b>%{label}</b><br>$%{value:,.0f} · %{percentRoot:.1%} of the portfolio<extra></extra>"))
    fig = _style(fig, height=380, hovermode="closest")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig
