"""Reusable dark-theme Plotly visualizations for the Investment Portfolio Tracker."""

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

TEXT_COLOR = "#EDE8E3"
MUTED_TEXT = "#A8A29E"
GRID_COLOR = "rgba(237, 232, 227, 0.10)"
ACCENT_BLUE = "#60A5FA"
BENCHMARK_COLOR = "#A8A29E"
POSITIVE_GREEN = "#34D399"
NEGATIVE_RED = "#F87171"

PALETTE = [
    "#60A5FA",
    "#34D399",
    "#FBBF24",
    "#A78BFA",
    "#FB7185",
    "#2DD4BF",
    "#F97316",
    "#818CF8",
    "#E879F9",
    "#38BDF8",
]


def _apply_dark_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    yaxis_title: str = "",
    xaxis_title: str = "",
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply consistent transparent dark-mode styling matching config.toml."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=TEXT_COLOR),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR, size=12),
        hovermode=hovermode,
        margin=dict(l=16, r=16, t=68, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_COLOR, size=11),
        ),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            showline=False,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            showline=False,
        ),
    )
    return fig


def plot_cumulative_performance(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    benchmark_label: str,
    mode: str = "Base 100",
) -> go.Figure:
    """Plot cumulative portfolio performance vs. benchmark (Base 100 or % Return)."""
    fig = go.Figure()
    is_base_100 = mode == "Base 100"

    if not portfolio_returns.empty:
        p_series = (
            compute_wealth_index(portfolio_returns, base=100.0)
            if is_base_100
            else compute_cumulative_returns(portfolio_returns) * 100.0
        )
        fig.add_trace(
            go.Scatter(
                x=p_series.index,
                y=p_series.values,
                mode="lines",
                name="Portfolio",
                line=dict(color=ACCENT_BLUE, width=2.6),
                hovertemplate=(
                    "Portfolio: %{y:.2f}<extra></extra>"
                    if is_base_100
                    else "Portfolio: %{y:+.2f}%<extra></extra>"
                ),
            )
        )

    if not benchmark_returns.empty:
        b_series = (
            compute_wealth_index(benchmark_returns, base=100.0)
            if is_base_100
            else compute_cumulative_returns(benchmark_returns) * 100.0
        )
        fig.add_trace(
            go.Scatter(
                x=b_series.index,
                y=b_series.values,
                mode="lines",
                name=benchmark_label,
                line=dict(color=BENCHMARK_COLOR, width=2.0, dash="dash"),
                hovertemplate=(
                    f"{benchmark_label}: %{{y:.2f}}<extra></extra>"
                    if is_base_100
                    else f"{benchmark_label}: %{{y:+.2f}}%<extra></extra>"
                ),
            )
        )

    ref_y = 100.0 if is_base_100 else 0.0
    fig.add_hline(y=ref_y, line_dash="dot", line_color="rgba(237,232,227,0.25)", line_width=1)

    yaxis_title = "Indexed Value (Base = 100)" if is_base_100 else "Cumulative Return (%)"
    fig = _apply_dark_layout(
        fig,
        title=f"Cumulative Performance ({mode})",
        height=400,
        yaxis_title=yaxis_title,
    )
    if not is_base_100:
        fig.update_yaxes(ticksuffix="%")
    return fig


def plot_monthly_returns(portfolio_returns: pd.Series) -> go.Figure:
    """Plot monthly compounded return bars or a calendar heatmap for multi-year views."""
    monthly = compute_monthly_returns(portfolio_returns)
    fig = go.Figure()
    if monthly.empty:
        return _apply_dark_layout(fig, title="Monthly Returns", height=340)

    if len(monthly) > 15:
        df = monthly.to_frame("ret")
        df["Year"] = df.index.year.astype(str)
        df["MonthNum"] = df.index.month
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        df["Month"] = df["MonthNum"].apply(lambda m: month_names[m - 1])
        pivot = df.pivot(index="Year", columns="Month", values="ret")
        ordered_cols = [m for m in month_names if m in pivot.columns]
        pivot = pivot[ordered_cols] * 100.0

        fig = go.Figure(
            data=go.Heatmap(
                z=pivot.values,
                x=pivot.columns,
                y=pivot.index,
                colorscale=[
                    [0.0, "#991B1B"],
                    [0.5, "#26201D"],
                    [1.0, "#059669"],
                ],
                zmid=0.0,
                text=[[f"{v:+.1f}%" if pd.notna(v) else "" for v in row] for row in pivot.values],
                texttemplate="%{text}",
                textfont=dict(size=11, color=TEXT_COLOR),
                hovertemplate="Year %{y}, %{x}: %{z:+.2f}%<extra></extra>",
                colorbar=dict(title="Return %", ticksuffix="%"),
            )
        )
        return _apply_dark_layout(fig, title="Monthly Return Calendar Heatmap (%)", height=340, hovermode="closest")

    labels = monthly.index.strftime("%b %Y")
    vals = monthly.values * 100.0
    colors = [POSITIVE_GREEN if v >= 0 else NEGATIVE_RED for v in vals]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in vals],
            textposition="outside",
            hovertemplate="%{x}: %{y:+.2f}%<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_hline(y=0.0, line_color="rgba(237,232,227,0.3)", line_width=1)
    fig = _apply_dark_layout(fig, title="Monthly Compounded Returns (%)", height=350, yaxis_title="Return (%)")
    fig.update_yaxes(ticksuffix="%")
    return fig


def plot_drawdown_chart(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    benchmark_label: str,
) -> go.Figure:
    """Plot underwater peak-to-trough drawdown curve for Portfolio vs. Benchmark."""
    fig = go.Figure()

    if not portfolio_returns.empty:
        p_dd = compute_drawdown_series(portfolio_returns) * 100.0
        fig.add_trace(
            go.Scatter(
                x=p_dd.index,
                y=p_dd.values,
                mode="lines",
                name="Portfolio",
                fill="tozeroy",
                fillcolor="rgba(248, 113, 113, 0.22)",
                line=dict(color=NEGATIVE_RED, width=2.2),
                hovertemplate="Portfolio DD: %{y:.2f}%<extra></extra>",
            )
        )

    if not benchmark_returns.empty:
        b_dd = compute_drawdown_series(benchmark_returns) * 100.0
        fig.add_trace(
            go.Scatter(
                x=b_dd.index,
                y=b_dd.values,
                mode="lines",
                name=benchmark_label,
                line=dict(color=BENCHMARK_COLOR, width=1.8, dash="dash"),
                hovertemplate=f"{benchmark_label} DD: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig = _apply_dark_layout(fig, title="Underwater Drawdown Over Time", height=360, yaxis_title="Drawdown (%)")
    fig.update_yaxes(ticksuffix="%")
    return fig


def plot_rolling_volatility(
    rolling_port_vol: pd.Series,
    rolling_bench_vol: pd.Series,
    benchmark_label: str,
    window: int = 30,
) -> go.Figure:
    """Plot rolling annualized volatility comparison."""
    fig = go.Figure()

    if not rolling_port_vol.empty:
        fig.add_trace(
            go.Scatter(
                x=rolling_port_vol.index,
                y=rolling_port_vol.values * 100.0,
                mode="lines",
                name="Portfolio",
                line=dict(color=ACCENT_BLUE, width=2.2),
                hovertemplate="Portfolio Vol: %{y:.2f}%<extra></extra>",
            )
        )

    if not rolling_bench_vol.empty:
        fig.add_trace(
            go.Scatter(
                x=rolling_bench_vol.index,
                y=rolling_bench_vol.values * 100.0,
                mode="lines",
                name=benchmark_label,
                line=dict(color=BENCHMARK_COLOR, width=1.8, dash="dash"),
                hovertemplate=f"{benchmark_label} Vol: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig = _apply_dark_layout(
        fig,
        title=f"Rolling {window}-Day Annualized Volatility",
        height=360,
        yaxis_title="Annualized Volatility (%)",
    )
    fig.update_yaxes(ticksuffix="%")
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Plot annotated pairwise asset return correlation matrix."""
    fig = go.Figure()
    if corr_matrix.empty:
        return _apply_dark_layout(fig, title="Asset Correlation Matrix", height=380, hovermode="closest")

    fig.add_trace(
        go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            colorscale="RdBu_r",
            text=[[f"{v:.2f}" for v in row] for row in corr_matrix.values],
            texttemplate="%{text}",
            textfont=dict(size=11),
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
            colorbar=dict(title="Corr"),
        )
    )
    fig = _apply_dark_layout(fig, title="Asset Return Correlation Matrix", height=390, hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_risk_return_scatter(asset_rr_df: pd.DataFrame) -> go.Figure:
    """Plot Risk (Volatility) vs. Return (CAGR) bubble chart sized by Portfolio Weight."""
    if asset_rr_df.empty:
        return _apply_dark_layout(go.Figure(), title="Risk vs. Return by Asset", height=390, hovermode="closest")

    df = asset_rr_df.copy()
    df["volatility_pct"] = df["volatility"] * 100.0
    df["cagr_pct"] = df["cagr"] * 100.0
    df["weight_pct"] = df["weight"] * 100.0

    fig = px.scatter(
        df,
        x="volatility_pct",
        y="cagr_pct",
        size="weight_pct",
        color="asset_class",
        text="ticker",
        size_max=42,
        color_discrete_sequence=PALETTE,
        labels={"asset_class": "Asset Class"},
        custom_data=["ticker", "sector", "weight_pct", "sharpe"],
    )
    fig.update_traces(
        textposition="top center",
        cliponaxis=False,
        textfont=dict(color=TEXT_COLOR, size=11),
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
            "Weight: %{customdata[2]:.1f}%<br>"
            "Ann. Return: %{y:+.2f}%<br>"
            "Ann. Vol: %{x:.2f}%<br>"
            "Sharpe: %{customdata[3]:.2f}<extra></extra>"
        ),
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="rgba(237,232,227,0.25)", line_width=1)
    fig = _apply_dark_layout(
        fig,
        title="Risk vs. Return (Size = Weight)",
        height=390,
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Annualized Return / CAGR (%)",
        hovermode="closest",
    )
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")
    return fig


def plot_allocation_donut(
    holdings_summary: pd.DataFrame,
    group_col: str,
    title: str,
) -> go.Figure:
    """Plot a clean donut allocation chart grouped by Asset Class, Sector, or Ticker."""
    if holdings_summary.empty or group_col not in holdings_summary.columns:
        return _apply_dark_layout(go.Figure(), title=title, height=340, hovermode="closest")

    grouped = (
        holdings_summary.groupby(group_col, as_index=False)["market_value"]
        .sum()
        .sort_values("market_value", ascending=False)
    )
    fig = go.Figure(
        data=go.Pie(
            labels=grouped[group_col],
            values=grouped["market_value"],
            hole=0.52,
            marker=dict(colors=PALETTE, line=dict(color="#1C1917", width=1.5)),
            textinfo="label+percent",
            textfont=dict(color=TEXT_COLOR, size=11),
            hovertemplate="<b>%{label}</b><br>Value: $%{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig = _apply_dark_layout(fig, title=title, height=350, hovermode="closest")
    fig.update_layout(showlegend=False, margin=dict(l=12, r=12, t=46, b=12))
    return fig


def plot_allocation_sunburst(holdings_summary: pd.DataFrame) -> go.Figure:
    """Plot hierarchical Sunburst: Asset Class -> Sector -> Ticker."""
    if holdings_summary.empty:
        return _apply_dark_layout(go.Figure(), title="Portfolio Hierarchy", height=420, hovermode="closest")

    fig = px.sunburst(
        holdings_summary,
        path=["asset_class", "sector", "ticker"],
        values="market_value",
        color="asset_class",
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(
        textinfo="label+percent entry",
        hovertemplate="<b>%{label}</b><br>Value: $%{value:,.2f}<br>Portfolio Share: %{percentRoot:.1%}<extra></extra>",
        insidetextorientation="radial",
    )
    fig = _apply_dark_layout(fig, title="Allocation Hierarchy", height=420, hovermode="closest")
    fig.update_layout(margin=dict(l=8, r=8, t=52, b=8))
    return fig
