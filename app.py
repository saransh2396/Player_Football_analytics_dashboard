import streamlit as st
import pandas as pd

from data_loader import (
    load_player_data, get_comparison_pool, compute_percentiles,
    METRIC_GROUPS, all_metric_cols, pretty,
)
from event_data import load_event_data, generate_sample_events, REQUIRED_COLS
from pitch_maps import (
    pass_map, passes_received_map, passes_received_heatmap, shot_map, touch_heatmap,
    defensive_actions_map, carry_map, turnovers_map,
)
from percentile_viz import percentile_bar_chart, pizza_chart

st.set_page_config(page_title="football_gyaanvigyaan | Player Profiles", layout="wide", page_icon="⚽")

# ---------------------------------------------------------------- styling ---
st.markdown("""
<style>
.stApp { background-color: #0e1117; }
[data-testid="stMetricValue"] { color: #27B1A4; }
h1, h2, h3 { color: #E8E8E8; }
</style>
""", unsafe_allow_html=True)

st.title("football_gyaanvigyaan — Player Profile Explorer")
st.caption("Pitch maps + percentile-based metric comparison, built on top of the Scoresway data pipeline.")

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.header("Data")
    metrics_file = st.file_uploader("Player metrics CSV (Players_data_*.csv)", type=["csv"])
    default_path = "data/Players_data_FIFA_World_Cup.csv"

    if metrics_file is not None:
        df = load_player_data(metrics_file)
    else:
        df = load_player_data(default_path)
        st.caption("Using bundled sample: FIFA World Cup player data.")

    st.divider()
    event_file = st.file_uploader(
        "Event-level CSV/parquet (Events_{league} schema, optional)", type=["csv", "parquet"]
    )

    @st.cache_data(show_spinner="Processing event data (deriving carries, passes received)...")
    def _cached_load_events(file_bytes, file_name):
        import io
        buf = io.BytesIO(file_bytes)
        buf.name = file_name
        return load_event_data(buf)

    if event_file is not None:
        try:
            events_source = _cached_load_events(event_file.getvalue(), event_file.name)
            using_real_events = True
        except ValueError as e:
            st.error(str(e))
            events_source = None
            using_real_events = False
    else:
        events_source = None
        using_real_events = False
        st.caption(
            "No event file uploaded — pitch maps below use synthetic events "
            "scaled to each player's real stats, as a placeholder. Upload an "
            "`Events_{league}.parquet`-format file (type, team, outcomeType, x, y, "
            "playerName, endX, endY, ...) to see real pitch maps."
        )

    st.divider()
    st.header("Player")
    teams = sorted(df["Team"].dropna().unique().tolist())
    team_filter = st.selectbox("Team", ["All teams"] + teams)
    pool_df = df if team_filter == "All teams" else df[df["Team"] == team_filter]

    min_minutes_player = st.slider("Min minutes (player list)", 0, int(df["Minutes"].max()), 90, step=10)
    eligible = pool_df[pool_df["Minutes"] >= min_minutes_player].sort_values("Player")
    player_options = eligible["Player"].tolist()
    if not player_options:
        st.warning("No players match this filter — lower the minutes threshold.")
        st.stop()
    player_name = st.selectbox("Select player", player_options)

    st.divider()
    st.header("Comparison pool")
    pool_choice = st.radio("Benchmark against", ["All players", "Same team", "Custom teams"])
    custom_teams = None
    if pool_choice == "Custom teams":
        custom_teams = st.multiselect("Teams to include", teams)
    min_minutes_pool = st.slider("Min minutes (comparison pool)", 0, int(df["Minutes"].max()), 180, step=10)

# ---------------------------------------------------------------- pool ---
player_row_raw = df[df["Player"] == player_name].iloc[0]
team_name = player_row_raw["Team"]

if pool_choice == "Same team":
    pool = get_comparison_pool(df, "Same team", team_list=[team_name], min_minutes=min_minutes_pool)
    pool_label = f"{team_name} teammates"
elif pool_choice == "Custom teams" and custom_teams:
    pool = get_comparison_pool(df, "Custom teams", team_list=custom_teams, min_minutes=min_minutes_pool)
    pool_label = "selected teams"
else:
    pool = get_comparison_pool(df, "All players", min_minutes=min_minutes_pool)
    pool_label = "all players"

metric_cols = all_metric_cols()
pool_pct = compute_percentiles(pool, metric_cols)

if player_name not in pool_pct["Player"].values:
    # ensure the selected player is included even if below pool minutes threshold
    extra = compute_percentiles(pd.concat([pool, df[df["Player"] == player_name]]).drop_duplicates(subset=["Player", "Team"]), metric_cols)
    pool_pct = extra

player_row = pool_pct[pool_pct["Player"] == player_name].iloc[0]

# ---------------------------------------------------------------- header ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Player", player_name)
c2.metric("Team", team_name)
c3.metric("Minutes", f"{int(player_row_raw['Minutes'])}")
c4.metric("Goals", f"{int(player_row_raw['Goal_succ'])}")
c5.metric("SCA / GCA", f"{player_row_raw['SCA']:.0f} / {player_row_raw['GCA']:.0f}")

st.divider()

tab_overview, tab_compare, tab_pitch = st.tabs(["📊 Percentile Profile", "⚖️ Compare 2 Players", "🟩 Pitch Maps"])

# =========================================================== TAB: OVERVIEW
with tab_overview:
    left, right = st.columns([1, 1.1])

    with left:
        st.subheader("Percentile Pizza")
        group_choice = st.selectbox("Metric group", list(METRIC_GROUPS.keys()) + ["All metrics"], key="pizza_group")
        cols_for_pizza = all_metric_cols() if group_choice == "All metrics" else METRIC_GROUPS[group_choice]
        cols_for_pizza = [c for c in cols_for_pizza if c in player_row.index][:12]
        fig = pizza_chart(player_row, cols_for_pizza, player_name, team_name, pool_label)
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("Percentile Bars by Category")
        for group_name, cols in METRIC_GROUPS.items():
            cols_present = [c for c in cols if c in player_row.index]
            if not cols_present:
                continue
            with st.expander(group_name, expanded=(group_name == "Attacking")):
                fig = percentile_bar_chart(player_row, cols_present, len(pool_pct), pool_label)
                st.plotly_chart(fig, use_container_width=True)

# =========================================================== TAB: COMPARE
with tab_compare:
    st.subheader("Head-to-head percentile comparison")
    colA, colB = st.columns(2)
    with colA:
        player_a = st.selectbox("Player A", player_options, index=player_options.index(player_name) if player_name in player_options else 0, key="cmp_a")
    with colB:
        default_b_idx = 1 if len(player_options) > 1 else 0
        player_b = st.selectbox("Player B", player_options, index=default_b_idx, key="cmp_b")

    group_choice_cmp = st.selectbox("Metric group", list(METRIC_GROUPS.keys()) + ["All metrics"], key="cmp_group")
    cmp_cols = all_metric_cols() if group_choice_cmp == "All metrics" else METRIC_GROUPS[group_choice_cmp]
    cmp_cols = [c for c in cmp_cols if c in pool_pct.columns]

    row_a = pool_pct[pool_pct["Player"] == player_a]
    row_b = pool_pct[pool_pct["Player"] == player_b]
    if row_a.empty or row_b.empty:
        st.warning("One of the selected players falls outside the current comparison pool's minutes threshold. Adjust the sidebar filters.")
    else:
        row_a, row_b = row_a.iloc[0], row_b.iloc[0]
        import plotly.graph_objects as go
        labels = [pretty(c) for c in cmp_cols]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=labels, x=[-float(row_a[f"{c}_pct"]) for c in cmp_cols], orientation="h",
            name=player_a, marker_color="#27B1A4",
            hovertext=[f"{player_a}: {row_a[c]:.2f} ({row_a[f'{c}_pct']:.0f} pct)" for c in cmp_cols],
            hoverinfo="text",
        ))
        fig.add_trace(go.Bar(
            y=labels, x=[float(row_b[f"{c}_pct"]) for c in cmp_cols], orientation="h",
            name=player_b, marker_color="#FBC806",
            hovertext=[f"{player_b}: {row_b[c]:.2f} ({row_b[f'{c}_pct']:.0f} pct)" for c in cmp_cols],
            hoverinfo="text",
        ))
        fig.update_layout(
            barmode="relative", plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font=dict(color="#E8E8E8"),
            xaxis=dict(title=f"◀ {player_a}       Percentile (vs {pool_label})       {player_b} ▶",
                      range=[-100, 100], gridcolor="#2a2f3a", zeroline=True, zerolinecolor="#3a3f4b"),
            height=max(360, 34 * len(labels)),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.3),
            margin=dict(l=10, r=10, t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

# =========================================================== TAB: PITCH MAPS
with tab_pitch:
    st.subheader(f"{player_name} — Pitch Maps")
    if not using_real_events:
        st.info(
            "Showing **synthetic sample events** scaled to this player's real counting "
            "stats (passes, tackles, shots, carries, turnovers) — not real event locations. "
            "Upload an event-level CSV/parquet in the sidebar (matching "
            f"`{', '.join(REQUIRED_COLS)}`, i.e. the `Events_{{league}}.parquet` schema) "
            "to see real pitch maps.",
            icon="ℹ️",
        )
        events = generate_sample_events(player_row_raw)
    else:
        events = events_source
        if not (events["playerName"] == player_name).any():
            st.warning("No matching events found for this player in the uploaded file — check the `playerName` values match exactly.")

    map_choice = st.multiselect(
        "Maps to show",
        ["Pass Map", "Passes Received", "Passes Received Heatmap", "Shot Map",
         "Touch Heatmap", "Defensive Actions", "Carries", "Turnovers"],
        default=["Pass Map", "Passes Received", "Shot Map", "Touch Heatmap", "Defensive Actions"],
    )

    cols = st.columns(2)
    plot_fns = {
        "Pass Map": pass_map,
        "Passes Received": passes_received_map,
        "Passes Received Heatmap": passes_received_heatmap,
        "Shot Map": shot_map,
        "Touch Heatmap": touch_heatmap,
        "Defensive Actions": defensive_actions_map,
        "Carries": carry_map,
        "Turnovers": turnovers_map,
    }
    for i, name in enumerate(map_choice):
        with cols[i % 2]:
            fig = plot_fns[name](events, player_name)
            st.pyplot(fig, use_container_width=True)

st.divider()
st.caption("football_gyaanvigyaan · Data via Opta event pipeline · Built with mplsoccer, Plotly & Streamlit")

