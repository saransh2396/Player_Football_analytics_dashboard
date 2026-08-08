"""
mplsoccer pitch maps for a single player, styled to match the
poeticscales dark theme, built on top of the derived event schema
produced by `src.event_data.prepare_events`.
"""

from mplsoccer import Pitch, VerticalPitch
import event_data as ed

BG = "#0e1117"
LINE = "#3a3f4b"
ACCENT_GOOD = "#27B1A4"
ACCENT_BAD = "#FBC806"
ACCENT_RECEIVE = "#7DA6FF"
ACCENT_SHOT_GOAL = "#FF4B4B"
TEXT = "#E8E8E8"


def _base_pitch(vertical=False, half=False):
    cls = VerticalPitch if vertical else Pitch
    pitch = cls(
        pitch_type="opta",
        pitch_color=BG,
        line_color=LINE,
        line_zorder=2,
        half=half,
    )
    fig, ax = pitch.draw(figsize=(8, 6) if not vertical else (6.5, 8.5))
    fig.set_facecolor(BG)
    ax.set_facecolor(BG)
    return pitch, fig, ax


def pass_map(events, player_name, title=None):
    df = ed.passes_made(events, player_name)
    pitch, fig, ax = _base_pitch()
    if len(df):
        succ = df[df["outcomeType"] == "Successful"]
        unsucc = df[df["outcomeType"] != "Successful"]
        if len(succ):
            pitch.arrows(succ.x, succ.y, succ.endX, succ.endY, ax=ax,
                         color=ACCENT_GOOD, width=1.6, headwidth=4, headlength=4, alpha=0.85)
        if len(unsucc):
            pitch.arrows(unsucc.x, unsucc.y, unsucc.endX, unsucc.endY, ax=ax,
                         color=ACCENT_BAD, width=1.2, headwidth=3, headlength=3, alpha=0.55)
        comp_pct = round(len(succ) / len(df) * 100, 1) if len(df) else 0
        subtitle = f"{len(df)} passes attempted · {comp_pct}% completed"
    else:
        subtitle = "No pass events for this player"
    ax.set_title(title or f"{player_name} — Pass Map", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def passes_received_map(events, player_name, title=None):
    """Arrows into this player, from wherever the passer played it."""
    df = ed.passes_received(events, player_name)
    pitch, fig, ax = _base_pitch()
    if len(df):
        pitch.arrows(df.x, df.y, df.endX, df.endY, ax=ax,
                     color=ACCENT_RECEIVE, width=1.6, headwidth=4, headlength=4, alpha=0.8)
        top_passer = df["playerName"].value_counts().idxmax()
        subtitle = f"{len(df)} passes received · most from {top_passer}"
    else:
        subtitle = "No passes received data for this player"
    ax.set_title(title or f"{player_name} — Passes Received", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def passes_received_heatmap(events, player_name, title=None):
    """Density of WHERE this player tends to receive the ball."""
    df = ed.passes_received(events, player_name)
    pitch, fig, ax = _base_pitch()
    if len(df):
        bs = pitch.bin_statistic(df.endX, df.endY, statistic="count", bins=(6, 5))
        pitch.heatmap(bs, ax=ax, cmap="mako")
        subtitle = f"{len(df)} passes received"
    else:
        subtitle = "No passes received data for this player"
    ax.set_title(title or f"{player_name} — Passes Received Heatmap", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def shot_map(events, player_name, title=None):
    df = ed.shots(events, player_name)
    pitch, fig, ax = _base_pitch(vertical=True, half=True)
    if len(df):
        on = df[df["type"].isin(ed.ON_TARGET_SHOT_TYPES)]
        off = df[~df["type"].isin(ed.ON_TARGET_SHOT_TYPES)]
        goals = df[df["type"] == "Goal"]
        if len(off):
            pitch.scatter(off.x, off.y, ax=ax, s=180, color="none",
                          edgecolors=ACCENT_BAD, linewidth=1.5, alpha=0.8)
        if len(on):
            pitch.scatter(on.x, on.y, ax=ax, s=220, color=ACCENT_SHOT_GOAL,
                          edgecolors="white", linewidth=1.2, alpha=0.9)
        subtitle = f"{len(df)} shots · {len(on)} on target · {len(goals)} goals"
    else:
        subtitle = "No shot events for this player"
    ax.set_title(title or f"{player_name} — Shot Map", color=TEXT, fontsize=15, pad=12)
    ax.text(50, 102, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def touch_heatmap(events, player_name, title=None):
    df = ed.touches(events, player_name)
    pitch, fig, ax = _base_pitch()
    if len(df):
        bs = pitch.bin_statistic(df.x, df.y, statistic="count", bins=(6, 5))
        pitch.heatmap(bs, ax=ax, cmap="mako")
        subtitle = f"{len(df)} total touches / actions"
    else:
        subtitle = "No events for this player"
    ax.set_title(title or f"{player_name} — Touch Heatmap", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def defensive_actions_map(events, player_name, title=None):
    df = ed.defensive_actions(events, player_name)
    pitch, fig, ax = _base_pitch()
    colors = {
        "Tackle": "#27B1A4", "Interception": "#FBC806", "BallRecovery": "#7DA6FF",
        "Clearance": "#FF8FAE", "Aerial": "#C792EA", "Challenge": "#FFB86C",
    }
    if len(df):
        for etype, sub in df.groupby("type"):
            pitch.scatter(sub.x, sub.y, ax=ax, s=90, color=colors.get(etype, "white"),
                         edgecolors=BG, linewidth=0.6, alpha=0.85, label=etype)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), facecolor=BG,
                  labelcolor=TEXT, edgecolor=LINE, fontsize=8)
        subtitle = f"{len(df)} defensive actions"
    else:
        subtitle = "No defensive events for this player"
    ax.set_title(title or f"{player_name} — Defensive Actions", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def carry_map(events, player_name, title=None):
    df = ed.carries(events, player_name)
    pitch, fig, ax = _base_pitch()
    if len(df):
        prog = df[df["progressive_carry"]]
        other = df[~df["progressive_carry"]]
        if len(other):
            pitch.lines(other.x, other.y, other.carry_endX, other.carry_endY, ax=ax,
                       color=LINE, lw=1.5, alpha=0.5, comet=True)
        if len(prog):
            pitch.lines(prog.x, prog.y, prog.carry_endX, prog.carry_endY, ax=ax,
                       color=ACCENT_GOOD, lw=2.5, alpha=0.9, comet=True)
        subtitle = f"{len(df)} carries · {len(prog)} progressive"
    else:
        subtitle = "No carry events for this player"
    ax.set_title(title or f"{player_name} — Carries", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig


def turnovers_map(events, player_name, title=None):
    df = ed.high_turnovers(events, player_name)
    pitch, fig, ax = _base_pitch()
    if len(df):
        pitch.scatter(df.x, df.y, ax=ax, s=110, color=ACCENT_SHOT_GOAL,
                     marker="x", linewidth=2.2, alpha=0.9)
        subtitle = f"{len(df)} high turnovers / dispossessions"
    else:
        subtitle = "No turnover events for this player"
    ax.set_title(title or f"{player_name} — High Turnovers", color=TEXT, fontsize=15, pad=12)
    ax.text(50, -4, subtitle, color=TEXT, fontsize=10, ha="center")
    return fig
