"""
Percentile comparison visuals: interactive plotly bar chart + mplsoccer
PyPizza radar, both in the poeticscales dark palette.
"""

import plotly.graph_objects as go
from mplsoccer import PyPizza
from data_loader import pretty

BG = "#0e1117"
ACCENT = "#27B1A4"
ACCENT2 = "#FBC806"
TEXT = "#E8E8E8"
GRID = "#2a2f3a"


def percentile_color(pct):
    if pct >= 80:
        return "#27B1A4"
    if pct >= 50:
        return "#7DA6FF"
    if pct >= 20:
        return "#FBC806"
    return "#FF6B6B"


def percentile_bar_chart(player_row, metric_cols, pool_size, pool_label):
    labels, values, colors, hover = [], [], [], []
    for col in metric_cols:
        pct_col = f"{col}_pct"
        if pct_col not in player_row or col not in player_row:
            continue
        pct = float(player_row[pct_col])
        raw = player_row[col]
        labels.append(pretty(col))
        values.append(pct)
        colors.append(percentile_color(pct))
        hover.append(f"{pretty(col)}<br>Value: {raw:.2f}<br>Percentile: {pct:.0f}")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(color=colors, line=dict(color=BG, width=1)),
        hovertext=hover, hoverinfo="text",
        text=[f"{v:.0f}" for v in values], textposition="outside",
        textfont=dict(color=TEXT, size=11),
    ))
    fig.add_vline(x=50, line_dash="dash", line_color=GRID)
    fig.update_layout(
        plot_bgcolor=BG, paper_bgcolor=BG,
        font=dict(color=TEXT, family="Arial"),
        xaxis=dict(range=[0, 105], title=f"Percentile vs {pool_label} (n={pool_size})",
                  gridcolor=GRID, color=TEXT),
        yaxis=dict(autorange="reversed", color=TEXT),
        margin=dict(l=10, r=40, t=10, b=40),
        height=max(320, 34 * len(labels)),
        showlegend=False,
    )
    return fig


def pizza_chart(player_row, metric_cols, player_name, team_name, pool_label):
    params = [pretty(c) for c in metric_cols]
    values = [round(float(player_row.get(f"{c}_pct", 50))) for c in metric_cols]

    slice_colors = [percentile_color(v) for v in values]
    text_colors = ["#0e1117"] * len(values)

    baker = PyPizza(
        params=params,
        background_color=BG,
        straight_line_color=GRID,
        straight_line_lw=1,
        last_circle_lw=1.5,
        last_circle_color=GRID,
        other_circle_lw=0,
        inner_circle_size=11,
    )
    fig, ax = baker.make_pizza(
        values,
        figsize=(8.5, 9.5),
        color_blank_space="same",
        slice_colors=slice_colors,
        value_colors=text_colors,
        value_bck_colors=slice_colors,
        blank_alpha=0.35,
        kwargs_slices=dict(edgecolor=BG, zorder=2, linewidth=1),
        kwargs_params=dict(color=TEXT, fontsize=10, va="center"),
        kwargs_values=dict(
            color="#0e1117", fontsize=10, zorder=3,
            bbox=dict(edgecolor=BG, facecolor="cyan", boxstyle="round,pad=0.2", lw=1),
        ),
    )
    fig.text(0.5, 0.975, f"{player_name}", size=18, ha="center", color=TEXT, weight="bold")
    fig.text(0.5, 0.945, f"{team_name} · Percentile Rank vs {pool_label}",
             size=11, ha="center", color="#9aa0ab")
    fig.set_facecolor(BG)
    return fig
