
"""
Football pitch maps for single-player and two-player comparison.

Built with mplsoccer and the derived event schema produced by
event_data.prepare_events.

Supports:
- Standalone player maps
- Two-player maps on shared Matplotlib axes
- Dark football analytics visual theme
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mplsoccer import Pitch, VerticalPitch
import event_data as ed


# ============================================================
# THEME
# ============================================================

BG = "#0B0F14"
PITCH_BG = "#101820"
LINE = "#52616F"

ACCENT_GOOD = "#2EC4B6"       # Teal
ACCENT_BAD = "#FFC857"        # Amber
ACCENT_RECEIVE = "#72A7FF"    # Blue
ACCENT_SHOT_GOAL = "#FF5C70"  # Coral
ACCENT_PURPLE = "#B69CFF"
ACCENT_GREEN = "#8BD450"

TEXT = "#F1F5F9"
MUTED_TEXT = "#A8B3C2"

GRID = "#263341"


# ============================================================
# BASE PITCH
# ============================================================


def _base_pitch(vertical=False, half=False, ax=None):
    """
    Create a styled pitch.

    If ax is supplied, draw on the existing axis.
    Otherwise create a new standalone figure.
    """

    pitch_class = VerticalPitch if vertical else Pitch

    pitch = pitch_class(
        pitch_type="opta",
        pitch_color=PITCH_BG,
        line_color=LINE,
        line_zorder=2,
        half=half,
    )

    if ax is None:
        fig, ax = pitch.draw(
            figsize=(8, 6) if not vertical else (6.5, 8.5)
        )
    else:
        # Existing Matplotlib axis: draw directly onto it.
        fig = ax.figure
        pitch.draw(ax=ax)

    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PITCH_BG)

    return pitch, fig, ax


def _style_title(ax, title):
    """Apply consistent map title styling."""

    ax.set_title(
        title,
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )


def _style_subtitle(ax, text, vertical=False):
    """Add a small descriptive annotation below the pitch."""

    if vertical:
        x, y = 50, 102
    else:
        x, y = 50, -4

    ax.text(
        x,
        y,
        text,
        color=MUTED_TEXT,
        fontsize=8.5,
        ha="center",
        va="center",
        zorder=10,
    )


def _style_legend(ax, loc="upper left"):
    """Apply the dark-theme legend styling."""

    legend = ax.legend(
        loc=loc,
        facecolor=BG,
        labelcolor=TEXT,
        edgecolor=LINE,
        framealpha=0.95,
        fontsize=8,
    )

    if legend is not None:
        legend.get_frame().set_linewidth(0.8)


# ============================================================
# DATA HELPERS
# ============================================================

def _successful_mask(df):
    if "outcomeType" not in df.columns:
        return pd.Series(False, index=df.index)

    return (
        df["outcomeType"]
        .astype(str)
        .str.casefold()
        .eq("successful")
    )


def _truthy_mask(series):
    """Interpret boolean, numeric and common string flags safely."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    return (
        series.astype(str)
        .str.strip()
        .str.casefold()
        .isin({"1", "true", "yes", "y", "t"})
    )


def _shot_mask(events):
    if "is_shot" in events.columns:
        return _truthy_mask(events["is_shot"])

    return events["type"].isin(ed.SHOT_TYPES)


def _valid_xy(df, x_col, y_col):
    if x_col not in df.columns or y_col not in df.columns:
        return df.iloc[0:0].copy()

    out = df.copy()

    out[x_col] = pd.to_numeric(out[x_col], errors="coerce")
    out[y_col] = pd.to_numeric(out[y_col], errors="coerce")

    return out.dropna(subset=[x_col, y_col])


# ============================================================
# PASS MAP
# ============================================================

def pass_map(events, player_name, title=None, ax=None):
    """KDE heatmap of where this player initiates passes."""

    df = ed.passes_made(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        pitch.kdeplot(
            df.x,
            df.y,
            ax=ax,
            fill=True,
            levels=100,
            cmap="magma",
            alpha=0.82,
            thresh=0.05,
            zorder=1,
        )

        subtitle = f"{len(df)} passes made"

    else:
        subtitle = "No passes made data for this player"

    _style_title(
        ax,
        title or f"{player_name} — Passes Made Heatmap",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# PASSES RECEIVED MAP
# ============================================================

def passes_received_map(events, player_name, title=None, ax=None):
    """Arrows into this player, from wherever the passer played it."""

    df = ed.passes_received(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        pitch.arrows(
            df.x,
            df.y,
            df.endX,
            df.endY,
            ax=ax,
            color=ACCENT_RECEIVE,
            width=1.7,
            headwidth=4,
            headlength=4,
            alpha=0.85,
            zorder=3,
        )

        top_passer = df["playerName"].value_counts().idxmax()

        subtitle = (
            f"{len(df)} passes received · "
            f"most from {top_passer}"
        )

    else:
        subtitle = "No passes received data for this player"

    _style_title(
        ax,
        title or f"{player_name} — Passes Received",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# PASSES RECEIVED HEATMAP
# ============================================================

def passes_received_heatmap(events, player_name, title=None, ax=None):
    """Density of where this player tends to receive the ball."""

    df = ed.passes_received(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        bs = pitch.bin_statistic(
            df.endX,
            df.endY,
            statistic="count",
            bins=(6, 5),
        )

        pitch.heatmap(
            bs,
            ax=ax,
            cmap="mako",
            edgecolors=GRID,
            linewidth=0.4,
        )

        subtitle = f"{len(df)} passes received"

    else:
        subtitle = "No passes received data for this player"

    _style_title(
        ax,
        title or f"{player_name} — Passes Received Heatmap",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# SHOT MAP
# ============================================================

def shot_map(events, player_name, title=None, ax=None):
    """Shot map with goals highlighted separately."""

    df = ed.shots(events, player_name)

    pitch, fig, ax = _base_pitch(
        vertical=True,
        half=True,
        ax=ax,
    )

    if len(df):
        on = df[df["type"].isin(ed.ON_TARGET_SHOT_TYPES)]
        off = df[~df["type"].isin(ed.ON_TARGET_SHOT_TYPES)]
        goals = df[df["type"] == "Goal"]

        if len(off):
            pitch.scatter(
                off.x,
                off.y,
                ax=ax,
                s=150,
                color="none",
                edgecolors=ACCENT_BAD,
                linewidth=1.7,
                alpha=0.9,
                label="Off target",
                zorder=3,
            )

        if len(on):
            pitch.scatter(
                on.x,
                on.y,
                ax=ax,
                s=190,
                color=ACCENT_SHOT_GOAL,
                edgecolors="white",
                linewidth=1.0,
                alpha=0.95,
                label="On target",
                zorder=4,
            )

        if len(goals):
            pitch.scatter(
                goals.x,
                goals.y,
                ax=ax,
                s=300,
                marker="*",
                color=ACCENT_BAD,
                edgecolors="white",
                linewidth=1.0,
                zorder=5,
                label="Goals",
            )

        subtitle = (
            f"{len(df)} shots · "
            f"{len(on)} on target · "
            f"{len(goals)} goals"
        )

        _style_legend(ax)

    else:
        subtitle = "No shot events for this player"

    _style_title(
        ax,
        title or f"{player_name} — Shot Map",
    )

    _style_subtitle(ax, subtitle, vertical=True)

    return fig


# ============================================================
# TOUCH HEATMAP
# ============================================================

def touch_heatmap(events, player_name, title=None, ax=None):
    """Density of the player's touches and actions."""

    df = ed.touches(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        bs = pitch.bin_statistic(
            df.x,
            df.y,
            statistic="count",
            bins=(6, 5),
        )

        pitch.heatmap(
            bs,
            ax=ax,
            cmap="viridis",
            edgecolors=GRID,
            linewidth=0.4,
        )

        subtitle = f"{len(df)} total touches / actions"

    else:
        subtitle = "No events for this player"

    _style_title(
        ax,
        title or f"{player_name} — Touch Heatmap",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# DEFENSIVE ACTIONS
# ============================================================

def defensive_actions_map(events, player_name, title=None, ax=None):
    """Show tackles, interceptions, recoveries and other defensive events."""

    df = ed.defensive_actions(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    colors = {
        "Tackle": ACCENT_GOOD,
        "Interception": ACCENT_BAD,
        "BallRecovery": ACCENT_RECEIVE,
        "Clearance": ACCENT_SHOT_GOAL,
        "Aerial": ACCENT_PURPLE,
        "Challenge": "#FFB86C",
    }

    if len(df):
        for etype, sub in df.groupby("type"):
            pitch.scatter(
                sub.x,
                sub.y,
                ax=ax,
                s=90,
                color=colors.get(etype, TEXT),
                edgecolors=BG,
                linewidth=0.7,
                alpha=0.9,
                label=etype,
                zorder=4,
            )

        _style_legend(ax)

        subtitle = f"{len(df)} defensive actions"

    else:
        subtitle = "No defensive events for this player"

    _style_title(
        ax,
        title or f"{player_name} — Defensive Actions",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# CARRY MAP
# ============================================================

def carry_map(events, player_name, title=None, ax=None):
    """Show progressive and non-progressive carries."""

    df = ed.carries(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        prog = df[df["progressive_carry"]]
        other = df[~df["progressive_carry"]]

        if len(other):
            pitch.lines(
                other.x,
                other.y,
                other.carry_endX,
                other.carry_endY,
                ax=ax,
                color=LINE,
                lw=1.6,
                alpha=0.55,
                comet=True,
                zorder=2,
            )

        if len(prog):
            pitch.lines(
                prog.x,
                prog.y,
                prog.carry_endX,
                prog.carry_endY,
                ax=ax,
                color=ACCENT_GOOD,
                lw=2.5,
                alpha=0.95,
                comet=True,
                zorder=3,
            )

        subtitle = (
            f"{len(df)} carries · "
            f"{len(prog)} progressive"
        )

    else:
        subtitle = "No carry events for this player"

    _style_title(
        ax,
        title or f"{player_name} — Carries",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# TURNOVERS
# ============================================================

def turnovers_map(events, player_name, title=None, ax=None):
    """Show high turnovers and dispossessions."""

    df = ed.high_turnovers(events, player_name)

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        pitch.scatter(
            df.x,
            df.y,
            ax=ax,
            s=115,
            color=ACCENT_SHOT_GOAL,
            marker="X",
            edgecolors="white",
            linewidth=0.5,
            alpha=0.9,
            zorder=4,
        )

        subtitle = f"{len(df)} high turnovers / dispossessions"

    else:
        subtitle = "No turnover events for this player"

    _style_title(
        ax,
        title or f"{player_name} — High Turnovers",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# EXPECTED THREAT GRID
# ============================================================

def _build_xt_grid(events, n_x=16, n_y=12, iterations=10):
    """
    Fit a simple empirical xT grid from shots and successful moves.

    Coordinates are assumed to be normalized so attacks progress toward +x,
    matching the existing progressive-carry definition in event_data.py.
    """

    cols = {"x", "y", "endX", "endY", "type"}

    if not cols.issubset(events.columns):
        return np.zeros((n_x, n_y), dtype=float)

    shots = _valid_xy(
        events.loc[_shot_mask(events)],
        "x",
        "y",
    )

    shot_x = shots["x"].to_numpy(dtype=float)
    shot_y = shots["y"].to_numpy(dtype=float)

    passes = events[
        (events["type"] == "Pass")
        & _successful_mask(events)
    ]

    passes = _valid_xy(passes, "x", "y")
    passes = _valid_xy(passes, "endX", "endY")

    if "is_carry" in events.columns:
        carries = events[_truthy_mask(events["is_carry"])].copy()
    else:
        carries = events.iloc[0:0].copy()

    if {"carry_endX", "carry_endY"}.issubset(carries.columns):
        carries["endX"] = carries["carry_endX"]
        carries["endY"] = carries["carry_endY"]

        carries = _valid_xy(carries, "x", "y")
        carries = _valid_xy(carries, "endX", "endY")

    else:
        carries = carries.iloc[0:0].copy()

    moves = pd.concat(
        [passes, carries],
        ignore_index=True,
    )

    if not len(shots) and not len(moves):
        return np.zeros((n_x, n_y), dtype=float)

    def zone_index(values, n_bins):
        values = np.asarray(values, dtype=float)

        return np.clip(
            (values / 100.0 * n_bins).astype(int),
            0,
            n_bins - 1,
        )

    sx = zone_index(shot_x, n_x) if len(shots) else np.array([], dtype=int)
    sy = zone_index(shot_y, n_y) if len(shots) else np.array([], dtype=int)

    mx = zone_index(moves["x"], n_x) if len(moves) else np.array([], dtype=int)
    my = zone_index(moves["y"], n_y) if len(moves) else np.array([], dtype=int)

    ex = zone_index(moves["endX"], n_x) if len(moves) else np.array([], dtype=int)
    ey = zone_index(moves["endY"], n_y) if len(moves) else np.array([], dtype=int)

    shot_counts = np.zeros((n_x, n_y), dtype=float)
    goal_counts = np.zeros((n_x, n_y), dtype=float)
    move_counts = np.zeros((n_x, n_y), dtype=float)

    if len(shots):
        np.add.at(shot_counts, (sx, sy), 1)

        goal_mask = shots["type"].eq("Goal").to_numpy()

        np.add.at(
            goal_counts,
            (sx[goal_mask], sy[goal_mask]),
            1,
        )

    if len(moves):
        np.add.at(move_counts, (mx, my), 1)

    total_actions = shot_counts + move_counts

    shot_prob = np.divide(
        shot_counts,
        total_actions,
        out=np.zeros_like(shot_counts),
        where=total_actions > 0,
    )

    goal_prob = np.divide(
        goal_counts,
        shot_counts,
        out=np.zeros_like(goal_counts),
        where=shot_counts > 0,
    )

    move_prob = np.divide(
        move_counts,
        total_actions,
        out=np.zeros_like(total_actions),
        where=total_actions > 0,
    )

    xt = np.zeros((n_x, n_y), dtype=float)

    for _ in range(iterations):
        destination_value_sum = np.zeros_like(xt)

        if len(moves):
            np.add.at(
                destination_value_sum,
                (mx, my),
                xt[ex, ey],
            )

        mean_destination_value = np.divide(
            destination_value_sum,
            move_counts,
            out=np.zeros_like(xt),
            where=move_counts > 0,
        )

        xt = (
            shot_prob * goal_prob
            + move_prob * mean_destination_value
        )

    return xt


# ============================================================
# EXPECTED THREAT MAP
# ============================================================

def expected_threat_map(
    events,
    player_name,
    title=None,
    n_x=16,
    n_y=12,
    ax=None,
):
    """Show the player's summed xT added by successful passes and carries."""

    xt_grid = _build_xt_grid(
        events,
        n_x=n_x,
        n_y=n_y,
    )

    passes = ed.passes_made(events, player_name)

    passes = passes[_successful_mask(passes)].copy()
    passes = _valid_xy(passes, "x", "y")
    passes = _valid_xy(passes, "endX", "endY")

    if "is_carry" in events.columns:
        carries = events[
            _truthy_mask(events["is_carry"])
            & events["playerName"].eq(player_name)
        ].copy()

    else:
        carries = events.iloc[0:0].copy()

    if {"carry_endX", "carry_endY"}.issubset(carries.columns):
        carries["endX"] = carries["carry_endX"]
        carries["endY"] = carries["carry_endY"]

        carries = _valid_xy(carries, "x", "y")
        carries = _valid_xy(carries, "endX", "endY")

    else:
        carries = carries.iloc[0:0].copy()

    actions = pd.concat(
        [passes, carries],
        ignore_index=True,
    )

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(actions):

        def zone(values, n_bins):
            return np.clip(
                (
                    np.asarray(values, dtype=float)
                    / 100
                    * n_bins
                ).astype(int),
                0,
                n_bins - 1,
            )

        start_x = zone(actions["x"], n_x)
        start_y = zone(actions["y"], n_y)

        end_x = zone(actions["endX"], n_x)
        end_y = zone(actions["endY"], n_y)

        deltas = (
            xt_grid[end_x, end_y]
            - xt_grid[start_x, start_y]
        )

        stats = pitch.bin_statistic(
            actions["x"],
            actions["y"],
            values=deltas,
            statistic="sum",
            bins=(n_x, n_y),
        )

        max_abs = (
            float(np.nanmax(np.abs(stats["statistic"])))
            if np.isfinite(stats["statistic"]).any()
            else 0.0
        )

        if max_abs > 0:
            pitch.heatmap(
                stats,
                ax=ax,
                cmap="RdYlGn",
                vmin=-max_abs,
                vmax=max_abs,
                edgecolors=GRID,
                linewidth=0.15,
            )

        total_xt = float(np.nansum(deltas))

        subtitle = (
            f"{len(passes)} successful passes · "
            f"{len(carries)} carries · "
            f"net xT {total_xt:+.3f}"
        )

    else:
        subtitle = "No successful passes or derived carries available"

    _style_title(
        ax,
        title or f"{player_name} — Expected Threat (xT)",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# SHOT-CREATING ACTIONS
# ============================================================

def shot_creating_actions_map(events, player_name, title=None, ax=None):
    """
    Map events explicitly flagged as key passes / shot assists.

    This uses source flags rather than guessing the preceding event
    from row order.
    """

    player_events = events[
        events["playerName"] == player_name
    ].copy()

    flags = pd.Series(
        False,
        index=player_events.index,
    )

    flag_columns = [
        c for c in (
            "keyPass",
            "Assisted_Shots",
            "assisted_shots",
        )
        if c in player_events.columns
    ]

    for col in flag_columns:
        flags |= _truthy_mask(player_events[col])

    if "assist" in player_events.columns:
        flags |= _truthy_mask(player_events["assist"])

    df = player_events.loc[flags].copy()

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        pass_actions = df[df["type"] == "Pass"]
        other_actions = df[df["type"] != "Pass"]

        if len(pass_actions):
            pitch.arrows(
                pass_actions.x,
                pass_actions.y,
                pass_actions.endX,
                pass_actions.endY,
                ax=ax,
                color=ACCENT_GOOD,
                width=1.8,
                headwidth=4,
                headlength=4,
                alpha=0.95,
                zorder=3,
            )

        if len(other_actions):
            pitch.scatter(
                other_actions.x,
                other_actions.y,
                ax=ax,
                s=120,
                color=ACCENT_RECEIVE,
                edgecolors="white",
                linewidth=0.8,
                alpha=0.9,
                zorder=4,
            )

        subtitle = (
            f"{len(df)} flagged shot-creating actions · "
            f"{len(pass_actions)} passes"
        )

    else:
        subtitle = (
            "No shot-creation flags found"
            if flag_columns or "assist" in player_events.columns
            else "No keyPass / Assisted_Shots fields in event data"
        )

    _style_title(
        ax,
        title or f"{player_name} — Shot-Creating Actions",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# PASS DESTINATION MAP
# ============================================================

def pass_destination_map(events, player_name, title=None, ax=None):
    """KDE of successful pass destinations; failed endpoints are marked."""

    df = ed.passes_made(events, player_name)

    successful = _valid_xy(
        df[_successful_mask(df)],
        "endX",
        "endY",
    )

    unsuccessful = _valid_xy(
        df[~_successful_mask(df)],
        "endX",
        "endY",
    )

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(successful):
        unique_points = successful[
            ["endX", "endY"]
        ].drop_duplicates()

        if len(successful) >= 3 and len(unique_points) >= 2:
            pitch.kdeplot(
                successful.endX,
                successful.endY,
                ax=ax,
                fill=True,
                levels=100,
                cmap="magma",
                alpha=0.8,
                thresh=0.05,
                zorder=1,
            )

        else:
            pitch.scatter(
                successful.endX,
                successful.endY,
                ax=ax,
                s=65,
                color=ACCENT_GOOD,
                edgecolors="white",
                linewidth=0.5,
                alpha=0.85,
                label="Completed destination",
                zorder=3,
            )

    if len(unsuccessful):
        pitch.scatter(
            unsuccessful.endX,
            unsuccessful.endY,
            ax=ax,
            s=65,
            color=ACCENT_BAD,
            marker="x",
            linewidth=1.5,
            alpha=0.9,
            label="Unsuccessful intended destination",
            zorder=4,
        )

    if len(successful) or len(unsuccessful):
        _style_legend(ax)

        subtitle = (
            f"{len(df)} passes · "
            f"{len(successful)} completed · "
            f"{len(unsuccessful)} unsuccessful"
        )

    else:
        subtitle = "No pass destinations available"

    _style_title(
        ax,
        title or f"{player_name} — Pass Destination Map",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# PASSING ZONE DISTRIBUTION
# ============================================================

def passing_zone_distribution(
    events,
    player_name,
    title=None,
    bins=(6, 5),
    ax=None,
):
    """Pass volume by origin zone, with completion percentage per zone."""

    df = ed.passes_made(events, player_name)

    df = _valid_xy(df, "x", "y")

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(df):
        success = (
            _successful_mask(df)
            .astype(float)
            .to_numpy()
        )

        count_stats = pitch.bin_statistic(
            df.x,
            df.y,
            statistic="count",
            bins=bins,
        )

        rate_stats = pitch.bin_statistic(
            df.x,
            df.y,
            values=success,
            statistic="mean",
            bins=bins,
        )

        pitch.heatmap(
            count_stats,
            ax=ax,
            cmap="viridis",
            edgecolors=LINE,
            linewidth=0.5,
        )

        counts = np.asarray(count_stats["statistic"])
        rates = np.asarray(rate_stats["statistic"])

        cx = np.asarray(count_stats["cx"])
        cy = np.asarray(count_stats["cy"])

        for iy in range(counts.shape[0]):
            for ix in range(counts.shape[1]):

                if counts[iy, ix] > 0:
                    rate_text = (
                        f"{rates[iy, ix] * 100:.0f}%"
                        if np.isfinite(rates[iy, ix])
                        else "—"
                    )

                    ax.text(
                        cx[iy, ix],
                        cy[iy, ix],
                        f"{int(counts[iy, ix])}\n{rate_text}",
                        color="white",
                        fontsize=7,
                        ha="center",
                        va="center",
                        fontweight="bold",
                        zorder=4,
                    )

        completion = success.mean() * 100

        subtitle = (
            f"{len(df)} passes · "
            f"{completion:.1f}% overall completion · "
            "labels: count / completion"
        )

    else:
        subtitle = "No passes available for this player"

    _style_title(
        ax,
        title or f"{player_name} — Passing Zone Distribution",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# INDIVIDUAL PASSING NETWORK
# ============================================================

def individual_passing_network(
    events,
    player_name,
    title=None,
    max_recipients=10,
    ax=None,
):
    """
    Show this player's successful passing links to teammates.

    The selected player is the hub; teammate nodes are placed at the
    average endpoint of passes received from this player.
    """

    passes = ed.passes_made(
        events,
        player_name,
    ).copy()

    passes = passes[_successful_mask(passes)]

    if "pass_recipient" in passes.columns:
        passes = passes[
            passes["pass_recipient"].notna()
        ].copy()

    else:
        passes = passes.iloc[0:0].copy()

    pitch, fig, ax = _base_pitch(ax=ax)

    if len(passes):
        grouped = (
            passes.groupby("pass_recipient")
            .agg(
                pass_count=("pass_recipient", "size"),
                target_x=("endX", "mean"),
                target_y=("endY", "mean"),
            )
            .sort_values(
                "pass_count",
                ascending=False,
            )
            .head(max_recipients)
        )

        origin_x = float(
            pd.to_numeric(
                passes["x"],
                errors="coerce",
            ).mean()
        )

        origin_y = float(
            pd.to_numeric(
                passes["y"],
                errors="coerce",
            ).mean()
        )

        max_count = max(
            int(grouped["pass_count"].max()),
            1,
        )

        for recipient, row in grouped.iterrows():
            count = int(row["pass_count"])

            ax.plot(
                [origin_x, row["target_x"]],
                [origin_y, row["target_y"]],
                color=ACCENT_RECEIVE,
                linewidth=1.0 + 3.5 * count / max_count,
                alpha=0.35 + 0.5 * count / max_count,
                zorder=2,
            )

            mid_x = (
                origin_x + row["target_x"]
            ) / 2

            mid_y = (
                origin_y + row["target_y"]
            ) / 2

            ax.text(
                mid_x,
                mid_y,
                str(count),
                color=TEXT,
                fontsize=8,
                ha="center",
                va="center",
                zorder=5,
            )

        pitch.scatter(
            [origin_x],
            [origin_y],
            ax=ax,
            s=420,
            color=ACCENT_GOOD,
            edgecolors="white",
            linewidth=1.2,
            zorder=6,
        )

        ax.text(
            origin_x,
            origin_y + 4,
            player_name,
            color=TEXT,
            fontsize=8,
            ha="center",
            va="bottom",
            zorder=7,
        )

        pitch.scatter(
            grouped.target_x,
            grouped.target_y,
            ax=ax,
            s=100 + grouped.pass_count.to_numpy() * 18,
            color=ACCENT_RECEIVE,
            edgecolors="white",
            linewidth=0.9,
            zorder=5,
        )

        for recipient, row in grouped.iterrows():
            ax.text(
                row["target_x"],
                row["target_y"] + 3,
                str(recipient),
                color=TEXT,
                fontsize=7,
                ha="center",
                va="bottom",
                zorder=7,
            )

        subtitle = (
            f"{len(passes)} completed passes with identified recipients · "
            f"{len(grouped)} teammates shown"
        )

    else:
        subtitle = "No successful passes with identified recipients"

    _style_title(
        ax,
        title or f"{player_name} — Individual Passing Network",
    )

    _style_subtitle(ax, subtitle)

    return fig


# ============================================================
# TWO-PLAYER COMPARISON PITCH MAP
# ============================================================

def comparison_pitch_map(
    plot_fn,
    events,
    player_a,
    player_b,
    map_name,
):
    """
    Render two players' versions of the same map in one figure.

    Both maps share one Matplotlib figure, so they can be displayed,
    expanded and exported together.
    """

    is_shot_map = map_name == "Shot Map"

    if is_shot_map:
        figsize = (13, 9)
    else:
        figsize = (16, 6.5)

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=figsize,
        squeeze=False,
    )

    axes = axes[0]

    fig.patch.set_facecolor(BG)

    plot_fn(
        events,
        player_a,
        title=f"{player_a} — {map_name}",
        ax=axes[0],
    )

    plot_fn(
        events,
        player_b,
        title=f"{player_b} — {map_name}",
        ax=axes[1],
    )

    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        top=0.91,
        bottom=0.07,
        wspace=0.12,
    )

    return fig
