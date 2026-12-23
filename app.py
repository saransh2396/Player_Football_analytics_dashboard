
import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from data_loader import (
    load_player_data,
    get_comparison_pool,
    compute_percentiles,
    METRIC_GROUPS,
    all_metric_cols,
    pretty,
    PRETTY_NAMES,
)

from event_data import (
    load_event_data,
    generate_sample_events,
    REQUIRED_COLS,
)

from advanced_metrics import (
    build_advanced_player_metrics,
    ADVANCED_METRIC_GROUPS,
    PRETTY_ADVANCED_NAMES,
)

from pitch_maps import (
    pass_map,
    passes_received_heatmap,
    shot_map,
    touch_heatmap,
    defensive_actions_map,
    carry_map,
    turnovers_map,
    expected_threat_map,
    shot_creating_actions_map,
    pass_destination_map,
    passing_zone_distribution,
    individual_passing_network,
    comparison_pitch_map,
)

from percentile_viz import (
    percentile_bar_chart,
    pizza_chart,
)


# ============================================================
# PATHS AND THEME
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "football_gyaanvigyaan.png"

BG = "#0B0F14"
PITCH_BG = "#101820"
TEXT = "#F1F5F9"
MUTED_TEXT = "#A8B3C2"

TEAL = "#2EC4B6"
AMBER = "#FFC857"
BLUE = "#72A7FF"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="football_gyaanvigyaan | Player Profiles",
    layout="wide",
    page_icon="⚽",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0F14;
    }

    [data-testid="stMetricValue"] {
        color: #2EC4B6;
    }

    h1, h2, h3 {
        color: #F1F5F9;
    }

    [data-testid="stMetricLabel"] {
        color: #A8B3C2;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #263341;
        border-radius: 8px;
    }

    div.stDownloadButton > button {
        border: 1px solid #52616F;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CHART CONFIGURATION
# ============================================================

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "football_gyaanvigyaan_chart",
        "height": 900,
        "width": 1600,
        "scale": 2,
    },
}


# ============================================================
# DOWNLOAD HELPERS
# ============================================================

def figure_to_png(fig):
    """
    Convert a Matplotlib figure to PNG.

    This function is called lazily by Streamlit's download button,
    rather than exporting the figure on every app rerun.
    """

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=220,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )

    buffer.seek(0)

    return buffer.getvalue()


def render_matplotlib_chart(
    fig,
    download_name,
    key,
    height=None,
):
    """
    Render a Matplotlib figure with a separate PNG download button.
    """

    st.pyplot(
        fig,
        use_container_width=True,
        clear_figure=False,
    )

    st.download_button(
        label="⬇ Download plot as PNG",
        data=lambda: figure_to_png(fig),
        file_name=download_name,
        mime="image/png",
        key=f"download_{key}",
        on_click="ignore",
    )


def render_plotly_chart(fig, key=None):
    """Render Plotly chart with fullscreen and PNG export controls."""

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=PLOTLY_CONFIG,
        key=key,
    )


# ============================================================
# HEADER
# ============================================================

col_logo, col_title = st.columns([0.8, 8])

with col_logo:
    if LOGO_PATH.exists():
        st.image(
            str(LOGO_PATH),
            width=85,
        )

with col_title:
    st.title(
        "football_gyaanvigyaan — Player Profile Explorer"
    )

    st.caption(
        "Pitch maps + percentile-based metric comparison, "
        "built on top of the Scoresway data pipeline."
    )


# ============================================================
# SIDEBAR: DATA UPLOAD
# ============================================================

with st.sidebar:

    st.header("Data")

    # --------------------------------------------------------
    # PLAYER METRICS UPLOAD
    # --------------------------------------------------------

    metrics_file = st.file_uploader(
        "Player metrics CSV (Players_data_*.csv)",
        type=["csv"],
        key="player_metrics_uploader",
    )

    if metrics_file is not None:

        try:
            df = load_player_data(metrics_file)

            if df.empty:
                st.error(
                    "The uploaded player metrics file is empty."
                )
                st.stop()

        except Exception as e:
            st.error(
                f"Error loading player metrics: {e}"
            )
            st.stop()

    else:
        st.caption(
            "Upload player metrics CSV to get started."
        )
        st.stop()

    st.divider()

    # --------------------------------------------------------
    # EVENT-LEVEL DATA UPLOAD
    # --------------------------------------------------------

    event_file = st.file_uploader(
        "Event-level CSV/parquet (Events_{league} schema, optional)",
        type=["csv", "parquet"],
        key="event_data_uploader",
    )

    @st.cache_data(
        show_spinner=(
            "Processing event data "
            "(deriving carries, passes received)..."
        )
    )
    def _cached_load_events(file_bytes, file_name):

        buf = io.BytesIO(file_bytes)
        buf.name = file_name

        return load_event_data(buf)

    if event_file is not None:

        try:
            events_source = _cached_load_events(
                event_file.getvalue(),
                event_file.name,
            )

            using_real_events = True

        except Exception as e:

            st.error(
                f"Error loading event data: {e}"
            )

            events_source = None
            using_real_events = False

    else:

        events_source = None
        using_real_events = False

        st.caption(
            "No event file uploaded. Pitch maps will use synthetic "
            "events scaled to each player's real counting stats. "
            "Upload an event-level CSV/parquet file to see "
            "real pitch maps."
        )

    # --------------------------------------------------------
    # ADVANCED EVENT METRICS
    # --------------------------------------------------------

    # Synthetic events are used only for map previews.
    # They are never used to calculate advanced player ratings.

    active_metric_groups = dict(METRIC_GROUPS)

    if using_real_events:

        @st.cache_data(
            show_spinner=(
                "Calculating advanced event-based player metrics..."
            )
        )
        def _cached_advanced_metrics(events_df, players_df):

            return build_advanced_player_metrics(
                events_df,
                players_df,
            )

        advanced_df = _cached_advanced_metrics(
            events_source,
            df[["Player", "Team", "Minutes"]].copy(),
        )

        df = df.merge(
            advanced_df,
            on=["Player", "Team"],
            how="left",
            validate="one_to_one",
        )

        active_metric_groups.update(
            ADVANCED_METRIC_GROUPS
        )

        PRETTY_NAMES.update(
            PRETTY_ADVANCED_NAMES
        )

    st.divider()

    # --------------------------------------------------------
    # PLAYER SELECTION
    # --------------------------------------------------------

    st.header("Player")

    teams = sorted(
        df["Team"].dropna().unique().tolist()
    )

    team_filter = st.selectbox(
        "Team",
        ["All teams"] + teams,
    )

    pool_df = (
        df
        if team_filter == "All teams"
        else df[df["Team"] == team_filter]
    )

    max_minutes = max(
        0,
        int(df["Minutes"].max()),
    )

    min_minutes_player = st.slider(
        "Min minutes (player list)",
        min_value=0,
        max_value=max_minutes,
        value=min(90, max_minutes),
        step=10,
    )

    eligible = (
        pool_df[
            pool_df["Minutes"] >= min_minutes_player
        ]
        .sort_values("Player")
    )

    player_options = eligible["Player"].tolist()

    if not player_options:
        st.warning(
            "No players match this filter. "
            "Lower the minutes threshold."
        )
        st.stop()

    player_name = st.selectbox(
        "Select player",
        player_options,
    )

    st.divider()

    # --------------------------------------------------------
    # COMPARISON POOL
    # --------------------------------------------------------

    st.header("Comparison pool")

    pool_choice = st.radio(
        "Benchmark against",
        [
            "All players",
            "Same team",
            "Custom teams",
        ],
    )

    custom_teams = None

    if pool_choice == "Custom teams":

        custom_teams = st.multiselect(
            "Teams to include",
            teams,
        )

    min_minutes_pool = st.slider(
        "Min minutes (comparison pool)",
        min_value=0,
        max_value=max_minutes,
        value=min(180, max_minutes),
        step=10,
    )


# ============================================================
# PLAYER AND COMPARISON DATA
# ============================================================

player_row_raw = df[
    df["Player"] == player_name
].iloc[0]

team_name = player_row_raw["Team"]


if pool_choice == "Same team":

    pool = get_comparison_pool(
        df,
        "Same team",
        team_list=[team_name],
        min_minutes=min_minutes_pool,
    )

    pool_label = f"{team_name} teammates"


elif pool_choice == "Custom teams" and custom_teams:

    pool = get_comparison_pool(
        df,
        "Custom teams",
        team_list=custom_teams,
        min_minutes=min_minutes_pool,
    )

    pool_label = "selected teams"


else:

    pool = get_comparison_pool(
        df,
        "All players",
        min_minutes=min_minutes_pool,
    )

    pool_label = "all players"


# ============================================================
# PERCENTILE CALCULATIONS
# ============================================================

metric_cols = all_metric_cols()

if using_real_events:

    advanced_metric_cols = [
        metric
        for group_metrics in ADVANCED_METRIC_GROUPS.values()
        for metric in group_metrics
    ]

    metric_cols.extend(
        metric
        for metric in advanced_metric_cols
        if metric not in metric_cols
    )


pool_pct = compute_percentiles(
    pool,
    metric_cols,
)

selected_player = df[
    df["Player"].eq(player_name)
].iloc[0]

selected_team = selected_player["Team"]

selected_in_pool = (
    pool_pct["Player"].eq(player_name)
    & pool_pct["Team"].eq(selected_team)
).any()


if not selected_in_pool:

    player_key_row = df[
        df["Player"].eq(player_name)
        & df["Team"].eq(selected_team)
    ]

    extra_pool = pd.concat(
        [pool, player_key_row],
        ignore_index=True,
    )

    extra_pool = extra_pool.drop_duplicates(
        subset=["Player", "Team"]
    )

    pool_pct = compute_percentiles(
        extra_pool,
        metric_cols,
    )


player_row = pool_pct[
    pool_pct["Player"].eq(player_name)
    & pool_pct["Team"].eq(selected_team)
].iloc[0]


# ============================================================
# PLAYER HEADER METRICS
# ============================================================

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Player",
    player_name,
)

c2.metric(
    "Team",
    team_name,
)

c3.metric(
    "Minutes",
    f"{int(player_row_raw['Minutes'])}",
)

c4.metric(
    "Goals",
    f"{int(player_row_raw.get('Goal_succ', 0))}",
)

c5.metric(
    "SCA / GCA",
    f"{float(player_row_raw.get('SCA', 0) or 0):.0f} / "
    f"{float(player_row_raw.get('GCA', 0) or 0):.0f}",
)

st.divider()


# ============================================================
# MAIN TABS
# ============================================================

tab_overview, tab_compare, tab_pitch = st.tabs(
    [
        "📊 Percentile Profile",
        "⚖️ Compare 2 Players",
        "🟩 Pitch Maps",
    ]
)


# ============================================================
# TAB 1: PERCENTILE OVERVIEW
# ============================================================

with tab_overview:

    left, right = st.columns([1, 1.1])

    # --------------------------------------------------------
    # PIZZA CHART
    # --------------------------------------------------------

    with left:

        st.subheader("Percentile Pizza")

        group_choice = st.selectbox(
            "Metric group",
            list(active_metric_groups.keys()) + ["All metrics"],
            key="pizza_group",
        )

        cols_for_pizza = (
            metric_cols
            if group_choice == "All metrics"
            else active_metric_groups[group_choice]
        )

        cols_for_pizza = [
            c
            for c in cols_for_pizza
            if c in player_row.index
            and pd.notna(player_row.get(f"{c}_pct"))
        ][:12]

        fig = pizza_chart(
            player_row,
            cols_for_pizza,
            player_name,
            team_name,
            pool_label,
        )

        render_matplotlib_chart(
            fig,
            download_name=f"{player_name}_percentile_pizza.png",
            key="single_pizza",
        )

    # --------------------------------------------------------
    # PERCENTILE BAR CHARTS
    # --------------------------------------------------------

    with right:

        st.subheader("Percentile Bars by Category")

        for group_name, cols in active_metric_groups.items():

            cols_present = [
                c
                for c in cols
                if c in player_row.index
            ]

            if not cols_present:
                continue

            with st.expander(
                group_name,
                expanded=(group_name == "Attacking"),
            ):

                fig = percentile_bar_chart(
                    player_row,
                    cols_present,
                    len(pool_pct),
                    pool_label,
                )

                render_plotly_chart(
                    fig,
                    key=f"single_bar_{group_name}",
                )


# ============================================================
# TAB 2: PLAYER COMPARISON
# ============================================================

with tab_compare:

    st.subheader(
        "Head-to-head percentile comparison"
    )

    colA, colB = st.columns(2)

    with colA:

        player_a = st.selectbox(
            "Player A",
            player_options,
            index=(
                player_options.index(player_name)
                if player_name in player_options
                else 0
            ),
            key="cmp_a",
        )

    with colB:

        default_b_idx = (
            1 if len(player_options) > 1 else 0
        )

        player_b = st.selectbox(
            "Player B",
            player_options,
            index=default_b_idx,
            key="cmp_b",
        )

    group_choice_cmp = st.selectbox(
        "Metric group",
        list(active_metric_groups.keys()) + ["All metrics"],
        key="cmp_group",
    )

    cmp_cols = (
        metric_cols
        if group_choice_cmp == "All metrics"
        else active_metric_groups[group_choice_cmp]
    )

    cmp_cols = [
        c
        for c in cmp_cols
        if c in pool_pct.columns
        and f"{c}_pct" in pool_pct.columns
    ]

    row_a = pool_pct[
        pool_pct["Player"] == player_a
    ]

    row_b = pool_pct[
        pool_pct["Player"] == player_b
    ]

    if row_a.empty or row_b.empty:

        st.warning(
            "One of the selected players falls outside the current "
            "comparison pool's minutes threshold. "
            "Adjust the sidebar filters."
        )

    elif player_a == player_b:

        st.warning(
            "Please select two different players for comparison."
        )

    else:

        row_a = row_a.iloc[0]
        row_b = row_b.iloc[0]

        labels = [
            pretty(c)
            for c in cmp_cols
        ]

        fig = go.Figure()

        # ----------------------------------------------------
        # PLAYER A
        # ----------------------------------------------------

        fig.add_trace(
            go.Bar(
                y=labels,
                x=[
                    -float(row_a[f"{c}_pct"])
                    for c in cmp_cols
                ],
                orientation="h",
                name=player_a,
                marker_color=TEAL,
                text=[
                    f"{float(row_a[f'{c}_pct']):.0f}"
                    for c in cmp_cols
                ],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(
                    color="#FFFFFF",
                    size=11,
                ),
                cliponaxis=False,
                hovertext=[
                    f"{player_a}: {row_a[c]:.2f} "
                    f"({row_a[f'{c}_pct']:.0f} percentile)"
                    for c in cmp_cols
                ],
                hoverinfo="text",
            )
        )

        # ----------------------------------------------------
        # PLAYER B
        # ----------------------------------------------------

        fig.add_trace(
            go.Bar(
                y=labels,
                x=[
                    float(row_b[f"{c}_pct"])
                    for c in cmp_cols
                ],
                orientation="h",
                name=player_b,
                marker_color=AMBER,
                text=[
                    f"{float(row_b[f'{c}_pct']):.0f}"
                    for c in cmp_cols
                ],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(
                    color="#111111",
                    size=11,
                ),
                cliponaxis=False,
                hovertext=[
                    f"{player_b}: {row_b[c]:.2f} "
                    f"({row_b[f'{c}_pct']:.0f} percentile)"
                    for c in cmp_cols
                ],
                hoverinfo="text",
            )
        )

        fig.update_layout(
            barmode="relative",
            plot_bgcolor=BG,
            paper_bgcolor=BG,
            font=dict(
                color=TEXT,
                family="Arial",
            ),
            xaxis=dict(
                title=(
                    f"◀ {player_a} "
                    f"Percentile (vs {pool_label}) "
                    f"{player_b} ▶"
                ),
                range=[-100, 100],
                gridcolor="#263341",
                zeroline=True,
                zerolinecolor="#52616F",
            ),
            yaxis=dict(
                gridcolor="#263341",
            ),
            height=max(
                360,
                45 * len(labels),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                x=0.3,
            ),
            margin=dict(
                l=10,
                r=10,
                t=45,
                b=45,
            ),
        )

        render_plotly_chart(
            fig,
            key="comparison_percentile_bar",
        )

    # ========================================================
    # PITCH MAP COMPARISON
    # ========================================================

    st.divider()

    st.subheader(
        "Player Performance — Pitch Map Comparison"
    )

    st.caption(
        "Compare the on-pitch behaviour of two players "
        "using side-by-side event-level visualizations."
    )

    comparison_maps = [
        "Pass Map",
        "Passes Received Heatmap",
        "Shot Map",
        "Touch Heatmap",
        "Defensive Actions",
        "Carries",
        "Turnovers",
        "Expected Threat (xT)",
        "Shot-Creating Actions",
        "Pass Destination Map",
        "Passing Zone Distribution",
        "Individual Passing Network",
    ]

    comparison_plot_fns = {
        "Pass Map": pass_map,
        "Passes Received Heatmap": passes_received_heatmap,
        "Shot Map": shot_map,
        "Touch Heatmap": touch_heatmap,
        "Defensive Actions": defensive_actions_map,
        "Carries": carry_map,
        "Turnovers": turnovers_map,
        "Expected Threat (xT)": expected_threat_map,
        "Shot-Creating Actions": shot_creating_actions_map,
        "Pass Destination Map": pass_destination_map,
        "Passing Zone Distribution": passing_zone_distribution,
        "Individual Passing Network": individual_passing_network,
    }

    selected_comparison_maps = st.multiselect(
        "Select visualizations to compare",
        options=comparison_maps,
        default=["Pass Map", "Shot Map"],
        key="comparison_pitch_maps",
    )

    if selected_comparison_maps:

        # ----------------------------------------------------
        # PLAYER DATA
        # ----------------------------------------------------

        player_a_rows = df[
            df["Player"] == player_a
        ]

        player_b_rows = df[
            df["Player"] == player_b
        ]

        if player_a_rows.empty or player_b_rows.empty:

            st.warning(
                "Could not find the selected players in the "
                "player metrics dataset."
            )

        elif player_a == player_b:

            st.info(
                "Select two different players to compare "
                "their pitch maps."
            )

        else:

            player_a_raw = player_a_rows.iloc[0]
            player_b_raw = player_b_rows.iloc[0]

            # ------------------------------------------------
            # EVENT DATA
            # ------------------------------------------------

            if using_real_events:

                comparison_events = events_source

                available_players = set(
                    events_source["playerName"]
                    .dropna()
                    .unique()
                )

            else:

                events_a = generate_sample_events(
                    player_a_raw
                )

                events_b = generate_sample_events(
                    player_b_raw
                )

                comparison_events = pd.concat(
                    [events_a, events_b],
                    ignore_index=True,
                )

                available_players = set(
                    comparison_events["playerName"]
                    .dropna()
                    .unique()
                )

            # ------------------------------------------------
            # EVENT AVAILABILITY
            # ------------------------------------------------

            missing_players = [
                p
                for p in [player_a, player_b]
                if p not in available_players
            ]

            if missing_players:

                st.warning(
                    "No event data found for: "
                    + ", ".join(missing_players)
                )

            else:

                # ------------------------------------------------
                # COMBINED PITCH MAPS
                # ------------------------------------------------

                for map_name in selected_comparison_maps:

                    st.markdown(
                        f"#### {map_name}"
                    )

                    fig = comparison_pitch_map(
                        plot_fn=comparison_plot_fns[map_name],
                        events=comparison_events,
                        player_a=player_a,
                        player_b=player_b,
                        map_name=map_name,
                    )

                    render_matplotlib_chart(
                        fig,
                        download_name=(
                            f"{player_a}_vs_{player_b}_"
                            f"{map_name.lower().replace(' ', '_')}.png"
                        ),
                        key=(
                            f"comparison_"
                            f"{map_name.lower().replace(' ', '_')}"
                        ),
                    )

                    st.divider()

    else:

        st.info(
            "Select at least one visualization to compare the players."
        )


# ============================================================
# TAB 3: SINGLE PLAYER PITCH MAPS
# ============================================================

with tab_pitch:

    st.subheader(
        f"{player_name} — Pitch Maps"
    )

    # --------------------------------------------------------
    # EVENT DATA SELECTION
    # --------------------------------------------------------

    if not using_real_events:

        st.info(
            "Showing **synthetic sample events** scaled to this player's "
            "real counting stats (passes, tackles, shots, carries, turnovers). "
            "These are not real event locations. Upload an event-level "
            "CSV/parquet file matching the "
            f"`{', '.join(REQUIRED_COLS)}` schema to see real pitch maps.",
            icon="ℹ️",
        )

        events = generate_sample_events(
            player_row_raw
        )

    else:

        events = events_source

        if not (
            events["playerName"] == player_name
        ).any():

            st.warning(
                "No matching events found for this player in the uploaded "
                "file. Check that the `playerName` values match exactly."
            )

    # --------------------------------------------------------
    # PITCH MAP SELECTION
    # --------------------------------------------------------

    map_choice = st.multiselect(
        "Maps to show",
        [
            "Pass Map",
            "Passes Received Heatmap",
            "Shot Map",
            "Touch Heatmap",
            "Defensive Actions",
            "Carries",
            "Turnovers",
            "Expected Threat (xT)",
            "Shot-Creating Actions",
            "Pass Destination Map",
            "Passing Zone Distribution",
            "Individual Passing Network",
        ],
        default=[
            "Pass Map",
            "Passes Received Heatmap",
            "Shot Map",
            "Defensive Actions",
        ],
        key="single_player_pitch_maps",
    )

    # --------------------------------------------------------
    # MAP FUNCTION REGISTRY
    # --------------------------------------------------------

    plot_fns = {
        "Pass Map": pass_map,
        "Passes Received Heatmap": passes_received_heatmap,
        "Shot Map": shot_map,
        "Touch Heatmap": touch_heatmap,
        "Defensive Actions": defensive_actions_map,
        "Carries": carry_map,
        "Turnovers": turnovers_map,
        "Expected Threat (xT)": expected_threat_map,
        "Shot-Creating Actions": shot_creating_actions_map,
        "Pass Destination Map": pass_destination_map,
        "Passing Zone Distribution": passing_zone_distribution,
        "Individual Passing Network": individual_passing_network,
    }

    # --------------------------------------------------------
    # RENDER SELECTED MAPS
    # --------------------------------------------------------

    for i in range(0, len(map_choice), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            map_index = i + j

            if map_index >= len(map_choice):
                continue

            name = map_choice[map_index]

            with col:

                fig = plot_fns[name](
                    events,
                    player_name,
                )

                render_matplotlib_chart(
                    fig,
                    download_name=(
                        f"{player_name}_"
                        f"{name.lower().replace(' ', '_')}.png"
                    ),
                    key=(
                        f"single_"
                        f"{name.lower().replace(' ', '_')}"
                    ),
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "football_gyaanvigyaan · Data via Opta event pipeline · "
    "Built with mplsoccer, Plotly & Streamlit"
)
