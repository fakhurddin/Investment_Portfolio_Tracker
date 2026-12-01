"""Plotly charts in the app's dark style. Titles live in the app's cards, so charts carry none."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.portfolio_engine import (
    compute_cumulative_returns,
    compute_drawdown_series,
    compute_monthly_returns,
    compute_wealth_index,
)
from src.theme import BG, BLUE, BORDER, FONT, GREEN, GREY, MUTED, PALETTE, RED, SURFACE, TEXT

GRID = "rgba(237, 232, 227, 0.08)"
REFERENCE_LINE = "rgba(237, 232, 227, 0.25)"
HEIGHT = 360
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def category_colors(values) -> dict[str, str]:
    """The same category always gets the same colour in every chart."""
    names = sorted({str(v) for v in values})
    return {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}


def _style(fig: go.Figure, height: int = HEIGHT, x_title: str = "", y_title: str = "",
           hovermode: str = "x unified", y_suffix: str = "", x_suffix: str = "") -> go.Figure:
    """Transparent background, soft grid, Inter font, legend on top."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=12),
        hovermode=hovermode,
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(family=FONT, color=TEXT)),
        margin=dict(l=8, r=8, t=36, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED, size=12)),
        xaxis=dict(title=x_title, gridcolor=GRID, zerolinecolor=GRID, ticksuffix=x_suffix),
        yaxis=dict(title=y_title, gridcolor=GRID, zerolinecolor=GRID, ticksuffix=y_suffix),
    )
    return fig


def _empty(height: int = HEIGHT) -> go.Figure:
    return _style(go.Figure(), height=height, hovermode="closest")


def _line(series: pd.Series, name: str, color: str, hover: str, benchmark: bool = False, **extra) -> go.Scatter:
    return go.Scatter(
        x=series.index, y=series.values, mode="lines", name=name,
        line=dict(color=color, width=1.8 if benchmark else 2.4, dash="dash" if benchmark else None),
        hovertemplate=f"{name}: {hover}<extra></extra>", **extra)


def plot_cumulative_performance(portfolio_returns: pd.Series, benchmark_returns: pd.Series,
                                benchmark_label: str, mode: str = "Base 100") -> go.Figure:
    """Growth of the portfolio vs the benchmark, as an index from 100 or as % return."""
    base_100 = mode == "Base 100"

    def transform(r: pd.Series) -> pd.Series:
        return compute_wealth_index(r, base=100.0) if base_100 else compute_cumulative_returns(r) * 100.0

    hover = "%{y:.1f}" if base_100 else "%{y:+.2f}%"
    fig = go.Figure()
    if not portfolio_returns.empty:
        fig.add_trace(_line(transform(portfolio_returns), "Portfolio", BLUE, hover))
    if not benchmark_returns.empty:
        fig.add_trace(_line(transform(benchmark_returns), benchmark_label, GREY, hover, benchmark=True))
    fig.add_hline(y=100.0 if base_100 else 0.0, line_dash="dot", line_color=REFERENCE_LINE, line_width=1)
    return _style(fig, height=400, y_title="Value of 100 invested" if base_100 else "Return",
                  y_suffix="" if base_100 else "%")


def plot_monthly_returns(portfolio_returns: pd.Series) -> go.Figure:
    """Monthly returns as bars, or as a year-by-month grid when there are more than 15 months."""
    monthly = compute_monthly_returns(portfolio_returns)
    if monthly.empty:
        return _empty()

    if len(monthly) > 15:
        df = monthly.to_frame("ret")
        df["Year"] = df.index.year.astype(str)
        df["Month"] = [MONTHS[m - 1] for m in df.index.month]
        pivot = df.pivot(index="Year", columns="Month", values="ret")
        pivot = pivot[[m for m in MONTHS if m in pivot.columns]] * 100.0
        fig = go.Figure(go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index, zmid=0.0,
            colorscale=[[0.0, RED], [0.5, SURFACE], [1.0, GREEN]],
            text=[[f"{v:+.1f}%" if pd.notna(v) else "" for v in row] for row in pivot.values],
            texttemplate="%{text}", textfont=dict(size=11, color=TEXT),
            hovertemplate="%{x} %{y}: %{z:+.2f}%<extra></extra>",
            colorbar=dict(ticksuffix="%", outlinewidth=0)))
        return _style(fig, hovermode="closest")

    vals = monthly.values * 100.0
    fig = go.Figure(go.Bar(
        x=monthly.index.strftime("%b %Y"), y=vals, marker_color=[GREEN if v >= 0 else RED for v in vals],
        marker_cornerradius=6, text=[f"{v:+.1f}%" for v in vals], textposition="outside",
        textfont=dict(color=MUTED), cliponaxis=False, hovertemplate="%{x}: %{y:+.2f}%<extra></extra>",
        showlegend=False))
    fig.add_hline(y=0.0, line_color=REFERENCE_LINE, line_width=1)
    return _style(fig, y_title="Return", y_suffix="%", hovermode="closest")


def plot_drawdown_chart(portfolio_returns: pd.Series, benchmark_returns: pd.Series,
                        benchmark_label: str) -> go.Figure:
    """How far below its previous high the portfolio (and benchmark) was on each day."""
    fig = go.Figure()
    if not portfolio_returns.empty:
        fig.add_trace(_line(compute_drawdown_series(portfolio_returns) * 100.0, "Portfolio", RED, "%{y:.2f}%",
                            fill="tozeroy", fillcolor="rgba(248, 113, 113, 0.18)"))
    if not benchmark_returns.empty:
        fig.add_trace(_line(compute_drawdown_series(benchmark_returns) * 100.0, benchmark_label, GREY,
                            "%{y:.2f}%", benchmark=True))
    return _style(fig, y_title="Below previous high", y_suffix="%")


def plot_rolling_volatility(rolling_port_vol: pd.Series, rolling_bench_vol: pd.Series,
                            benchmark_label: str) -> go.Figure:
    """Rolling annualised volatility: how bumpy the ride has been recently."""
    fig = go.Figure()
    if not rolling_port_vol.empty:
        fig.add_trace(_line(rolling_port_vol * 100.0, "Portfolio", BLUE, "%{y:.1f}%"))
    if not rolling_bench_vol.empty:
        fig.add_trace(_line(rolling_bench_vol * 100.0, benchmark_label, GREY, "%{y:.1f}%", benchmark=True))
    return _style(fig, y_title="Volatility (yearly)", y_suffix="%")


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """How closely each pair of holdings moves together (-1 to 1)."""
    if corr_matrix.empty:
        return _empty()
    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values, x=corr_matrix.columns, y=corr_matrix.index, zmin=-1.0, zmax=1.0, zmid=0.0,
        colorscale=[[0.0, GREEN], [0.5, SURFACE], [1.0, RED]],
        text=[[f"{v:.2f}" for v in row] for row in corr_matrix.values], texttemplate="%{text}",
        textfont=dict(size=11, color=TEXT), hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(outlinewidth=0), xgap=2, ygap=2))
    fig = _style(fig, hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def plot_risk_return_scatter(asset_rr_df: pd.DataFrame) -> go.Figure:
    """Each holding's yearly return against its volatility; bubble size is its weight."""
    if asset_rr_df.empty:
        return _empty()
    df = asset_rr_df.assign(volatility_pct=asset_rr_df["volatility"] * 100.0,
                            cagr_pct=asset_rr_df["cagr"] * 100.0, weight_pct=asset_rr_df["weight"] * 100.0)
    fig = px.scatter(df, x="volatility_pct", y="cagr_pct", size="weight_pct", color="asset_class", text="ticker",
                     size_max=40, color_discrete_map=category_colors(df["asset_class"]), labels={"asset_class": ""},
                     custom_data=["ticker", "sector", "weight_pct", "sharpe"])
    fig.update_traces(
        textposition="top center", cliponaxis=False, textfont=dict(color=TEXT, size=11),
        marker=dict(line=dict(color=BG, width=1)),
        hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>Weight %{customdata[2]:.1f}%<br>"
                       "Return %{y:+.1f}% a year<br>Volatility %{x:.1f}%<br>Sharpe %{customdata[3]:.2f}<extra></extra>"))
    fig.add_hline(y=0.0, line_dash="dot", line_color=REFERENCE_LINE, line_width=1)
    return _style(fig, x_title="Volatility (yearly)", y_title="Return (yearly)", hovermode="closest",
                  x_suffix="%", y_suffix="%")


def plot_allocation_donut(holdings_summary: pd.DataFrame, group_col: str) -> go.Figure:
    """Share of value by asset class, sector or ticker."""
    if holdings_summary.empty or group_col not in holdings_summary.columns:
        return _empty(340)
    grouped = (holdings_summary.groupby(group_col, as_index=False)["market_value"].sum()
               .sort_values("market_value", ascending=False))
    colors = category_colors(holdings_summary[group_col])
    fig = go.Figure(go.Pie(
        labels=grouped[group_col], values=grouped["market_value"], hole=0.58, sort=False,
        marker=dict(colors=[colors[str(v)] for v in grouped[group_col]], line=dict(color=BG, width=2)),
        textinfo="percent",
        textfont=dict(color=BG, size=12), hovertemplate="<b>%{label}</b><br>$%{value:,.0f} · %{percent}<extra></extra>"))
    fig = _style(fig, height=340, hovermode="closest")
    fig.update_layout(legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02),
                      margin=dict(l=8, r=8, t=8, b=8))
    return fig


def plot_allocation_sunburst(holdings_summary: pd.DataFrame) -> go.Figure:
    """Asset class -> sector -> ticker, sized by value."""
    if holdings_summary.empty:
        return _empty(420)
    fig = px.sunburst(holdings_summary, path=["asset_class", "sector", "ticker"], values="market_value",
                      color="asset_class", color_discrete_map=category_colors(holdings_summary["asset_class"]))
    fig.update_traces(textinfo="label+percent entry", insidetextorientation="radial",
                      marker=dict(line=dict(color=BG, width=1.5)),
                      hovertemplate="<b>%{label}</b><br>$%{value:,.0f} · %{percentRoot:.1%} of the portfolio<extra></extra>")
    fig = _style(fig, height=420, hovermode="closest")
    fig.update_layout(margin=dict(l=4, r=4, t=4, b=4))
    return fig
