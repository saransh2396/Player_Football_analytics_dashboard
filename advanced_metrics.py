
"""Advanced player metrics derived from real event-level football data.

Sequence involvement is attributed to every distinct attacking player who
participated in a reconstructed qualifying sequence.

Sequence boundaries are reconstructed from event-level start/end/outcome flags.
Repeated start flags within an active sequence do not create duplicate sequences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from pitch_maps import _build_xt_grid
except Exception:
    _build_xt_grid = None


# ---------------------------------------------------------
# METRIC CONFIGURATION
# ---------------------------------------------------------

ADVANCED_METRIC_GROUPS = {
    "Advanced Shooting & Passing": [
        "Shot_Accuracy_%",
        "Forward_Pass_%",
        "Average_Pass_Length",
        "TakeOn_to_Shot_Conversion_%",
    ],
    "Advanced Carrying": [
        "Carry_xT",
        "Carry_Distance_p90",
        "Average_Carry_Distance",
    ],
    "Pressing & Defensive Impact": [
        "Pressures_p90",
        "High_Pressures_p90",
        "Counterpress_Regains_p90",
        "Defensive_Actions_Leading_to_Counter_p90",
        "Possession_Losses_p90",
        "Sequence_Disruption_Contribution_p90",
    ],
    "Sequence Involvement": [
        "Buildup_Sequence_Involvement_p90",
        "Long_Passing_Sequence_Involvement_p90",
        "Shot_Ending_Sequence_Involvement_p90",
        "Goal_Ending_Sequence_Involvement_p90",
    ],
}


PRETTY_ADVANCED_NAMES = {
    "Shot_Accuracy_%": "Shot Accuracy %",
    "Forward_Pass_%": "Forward Pass %",
    "Average_Pass_Length": "Average Pass Length",
    "Carry_xT": "Carry xT",
    "TakeOn_to_Shot_Conversion_%": "Take-on to Shot Conversion %",
    "Carry_Distance_p90": "Carry Distance / 90",
    "Average_Carry_Distance": "Average Carry Distance",
    "Pressures_p90": "Pressures / 90",
    "High_Pressures_p90": "High Pressures / 90",
    "Counterpress_Regains_p90": "Counterpress Regains / 90",
    "Defensive_Actions_Leading_to_Counter_p90":
        "Defensive Actions Leading to Counter / 90",
    "Possession_Losses_p90": "Possession Losses / 90",
    "Buildup_Sequence_Involvement_p90":
        "Buildup Sequence Involvement / 90",
    "Long_Passing_Sequence_Involvement_p90":
        "Long Passing Sequence Involvement / 90",
    "Shot_Ending_Sequence_Involvement_p90":
        "Shot-ending Sequence Involvement / 90",
    "Goal_Ending_Sequence_Involvement_p90":
        "Goal-ending Sequence Involvement / 90",
    "Sequence_Disruption_Contribution_p90":
        "Sequence Disruption / 90",
}


ALIASES = {
    "pressure": [
        "Pressure_Event", "pressure_event", "is_pressure", "pressure"
    ],
    "high_pressure": [
        "Pressure_in_Opp_Final_Third", "High_Pressure", "high_pressure"
    ],
    "counterpress_regain": [
        "Loss_Recovered_5s_Opp_Half",
        "Counterpress_Regain",
        "counterpress_regain",
    ],
    "def_action_counter": [
        "Defensive_action_lead_to_counter",
        "Defensive_Action_Leading_to_Counter",
    ],
    "possession_loss": [
        "Possession_Loss", "possession_loss", "is_possession_loss"
    ],
    "regain": [
        "Regain_Event", "Press_Recovery", "regain_event"
    ],
    "sequence_start": [
        "Passing_Sequence_Start",
        "Buildup_Sequence_Start",
        "buildup_sequence_start",
    ],
    "sequence_disrupted": [
        "Passing_Sequence_Disrupted", "sequence_disrupted"
    ],
    "shot_sequence": [
        "Shot_ending_passing_sequence",
        "Shot_Ending_Passing_Sequence",
        "shot_ending_sequence",
    ],
    "goal_sequence": [
        "Goal_ending_passing_sequence",
        "Goal_Ending_Passing_Sequence",
        "goal_ending_sequence",
    ],
    "def_disruption": [
        "Passing_Sequence_Disrupted_by_def_actions",
        "Sequence_Disrupted_by_Defensive_Action",
    ],
    "long_sequence": [
        "Long_Passing_Sequence",
        "Long_Passing_Sequence_Flag",
        "long_passing_sequence",
    ],
}


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def _find_col(
    df: pd.DataFrame,
    aliases: list[str],
) -> str | None:

    lower = {str(c).lower(): c for c in df.columns}

    for name in aliases:
        if name.lower() in lower:
            return lower[name.lower()]

    return None


def _truthy(s: pd.Series) -> pd.Series:

    if s.dtype == bool:
        return s.fillna(False)

    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).ne(0)

    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "yes", "y", "successful"})
    )


def _flag_value(value) -> bool:

    if pd.isna(value):
        return False

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value != 0)

    return str(value).strip().lower() in {
        "1", "true", "yes", "y", "successful"
    }


def _p90(count: float, minutes: float) -> float:

    if pd.notna(minutes) and minutes > 0:
        return float(count / minutes * 90)

    return np.nan


# ---------------------------------------------------------
# PLAYER-LEVEL ADVANCED METRICS
# ---------------------------------------------------------

def _metric_row(
    events: pd.DataFrame,
    player: str,
    team: str,
    minutes: float,
    xt_grid,
) -> dict:

    p = events[
        (events["playerName"] == player)
        & (events["team"] == team)
    ].copy()

    passes = p[p["type"].eq("Pass")]

    if "is_shot" in p.columns:
        shot_mask = _truthy(p["is_shot"])
    else:
        shot_mask = p["type"].isin(
            ["Goal", "Miss", "Attempt Saved", "Post"]
        )

    shots = p[shot_mask]

    takeons = p[
        p["type"].isin(["TakeOn", "Dribble", "1v1"])
    ].copy()

    successful_takeons = takeons[
        takeons["outcomeType"]
        .astype(str)
        .str.lower()
        .eq("successful")
    ]

    carries = p[
        p.get(
            "is_carry",
            pd.Series(False, index=p.index)
        ).fillna(False)
    ].copy()

    # Shooting
    shot_on_target = shots[
        shots["type"].isin(["Goal", "Attempt Saved"])
    ].shape[0]

    shot_accuracy = (
        shot_on_target / len(shots) * 100
        if len(shots)
        else np.nan
    )

    # Passing
    if len(passes):

        forward = (
            pd.to_numeric(passes["endX"], errors="coerce")
            > pd.to_numeric(passes["x"], errors="coerce")
        )

        forward_pct = float(forward.mean() * 100)

        if "pass_length" in passes.columns:

            pass_len = pd.to_numeric(
                passes["pass_length"],
                errors="coerce",
            )

        else:

            pass_len = np.hypot(
                pd.to_numeric(passes["endX"], errors="coerce")
                - pd.to_numeric(passes["x"], errors="coerce"),

                pd.to_numeric(passes["endY"], errors="coerce")
                - pd.to_numeric(passes["y"], errors="coerce"),
            )

        avg_pass_length = (
            float(pass_len.mean())
            if pass_len.notna().any()
            else np.nan
        )

    else:
        forward_pct = np.nan
        avg_pass_length = np.nan

    # Carrying
    if len(carries):

        carries["_endX"] = pd.to_numeric(
            carries.get(
                "carry_endX",
                carries.get("next_x")
            ),
            errors="coerce",
        )

        carries["_endY"] = pd.to_numeric(
            carries.get(
                "carry_endY",
                carries.get("next_y")
            ),
            errors="coerce",
        )

        carry_dist = np.hypot(
            carries["_endX"]
            - pd.to_numeric(carries["x"], errors="coerce"),

            carries["_endY"]
            - pd.to_numeric(carries["y"], errors="coerce"),
        )

        avg_carry_dist = (
            float(carry_dist.mean())
            if carry_dist.notna().any()
            else np.nan
        )

        total_carry_dist = (
            float(carry_dist.sum())
            if carry_dist.notna().any()
            else np.nan
        )

        carry_xt = np.nan

        if (
            xt_grid is not None
            and carries[
                ["x", "y", "_endX", "_endY"]
            ].notna().all(axis=1).any()
        ):

            valid = (
                carries[["x", "y", "_endX", "_endY"]]
                .apply(pd.to_numeric, errors="coerce")
                .dropna()
            )

            nx, ny = xt_grid.shape

            zone = lambda v, n: np.clip(
                (np.asarray(v, dtype=float) / 100 * n).astype(int),
                0,
                n - 1,
            )

            carry_xt = float(
                np.sum(
                    xt_grid[
                        zone(valid["_endX"], nx),
                        zone(valid["_endY"], ny),
                    ]
                    -
                    xt_grid[
                        zone(valid["x"], nx),
                        zone(valid["y"], ny),
                    ]
                )
            )

    else:

        avg_carry_dist = np.nan
        total_carry_dist = 0.0
        carry_xt = 0.0 if xt_grid is not None else np.nan

    # Take-on to shot conversion:
    # Same player, same match/period, within 10 seconds.
    conversion = np.nan

    if len(successful_takeons):

        time_col = (
            "Total_seconds"
            if "Total_seconds" in p.columns
            else None
        )

        if time_col:

            key_cols = [
                c for c in ["game_id", "periodId"]
                if c in p.columns
            ]

            converted = 0

            for _, row in successful_takeons.iterrows():

                candidates = shots

                for kc in key_cols:
                    candidates = candidates[
                        candidates[kc] == row[kc]
                    ]

                dt = (
                    pd.to_numeric(
                        candidates[time_col],
                        errors="coerce",
                    )
                    -
                    pd.to_numeric(
                        row[time_col],
                        errors="coerce",
                    )
                )

                converted += int(
                    ((dt > 0) & (dt <= 10)).any()
                )

            conversion = (
                converted / len(successful_takeons) * 100
            )

    result = {
        "Player": player,
        "Team": team,
        "Shot_Accuracy_%": shot_accuracy,
        "Forward_Pass_%": forward_pct,
        "Average_Pass_Length": avg_pass_length,
        "Carry_xT": carry_xt,
        "TakeOn_to_Shot_Conversion_%": conversion,
        "Carry_Distance_p90": _p90(
            total_carry_dist,
            minutes,
        ),
        "Average_Carry_Distance": avg_carry_dist,
    }

    # Pressing and defensive metrics
    for key, metric in [
        ("pressure", "Pressures_p90"),
        ("high_pressure", "High_Pressures_p90"),
        ("counterpress_regain", "Counterpress_Regains_p90"),
        (
            "def_action_counter",
            "Defensive_Actions_Leading_to_Counter_p90",
        ),
        ("possession_loss", "Possession_Losses_p90"),
    ]:

        col = _find_col(p, ALIASES[key])

        result[metric] = (
            _p90(int(_truthy(p[col]).sum()), minutes)
            if col
            else np.nan
        )

    # Sequence metrics are populated using the complete event table.
    for metric in [
        "Buildup_Sequence_Involvement_p90",
        "Long_Passing_Sequence_Involvement_p90",
        "Shot_Ending_Sequence_Involvement_p90",
        "Goal_Ending_Sequence_Involvement_p90",
        "Sequence_Disruption_Contribution_p90",
    ]:
        result[metric] = np.nan

    return result


# ---------------------------------------------------------
# SEQUENCE RECONSTRUCTION
# ---------------------------------------------------------

def _reconstruct_flagged_sequences(
    events: pd.DataFrame,
    start_col: str,
    end_col: str | None = None,
    terminal_col: str | None = None,
) -> list[set[tuple[str, str]]]:
    """
    Reconstruct attacking sequences from event-level flags.

    Rules:
    1. A start flag opens a sequence.
    2. Repeated start flags for the same active team do not open new ones.
    3. An end flag on an opponent's event closes the attacking sequence.
    4. The opponent's event is not credited to attacking involvement.
    5. A same-team shot/goal terminal event closes and qualifies the sequence.
    6. Incomplete sequences are not counted.
    """

    if start_col not in events.columns:
        return []

    sort_cols = [
        c for c in [
            "game_id",
            "periodId",
            "Total_seconds",
            "minute",
            "second",
        ]
        if c in events.columns
    ]

    ordered = events.copy()

    if sort_cols:
        ordered = ordered.sort_values(
            sort_cols,
            kind="stable",
        )

    sequences = []

    active = False
    active_team = None
    active_match_period = None
    active_players = set()

    def finish(qualifies: bool = False):

        nonlocal active
        nonlocal active_team
        nonlocal active_players

        if qualifies and active and active_players:
            sequences.append(set(active_players))

        active = False
        active_team = None
        active_players = set()

    for _, row in ordered.iterrows():

        match_period = tuple(
            row[c]
            for c in ["game_id", "periodId"]
            if c in ordered.columns
        )

        team = row.get("team")
        player = row.get("playerName")

        starts = _flag_value(row.get(start_col, False))

        ends = (
            _flag_value(row.get(end_col, False))
            if end_col and end_col in ordered.columns
            else False
        )

        terminal = (
            _flag_value(row.get(terminal_col, False))
            if terminal_col and terminal_col in ordered.columns
            else False
        )

        # Match or period boundary.
        if active and match_period != active_match_period:
            finish(qualifies=False)

        # An end marker may be attached to the opponent's defensive event.
        # Close the attacking sequence before processing that opponent event.
        if active and ends and team != active_team:
            finish(qualifies=True)

        # Team change without a qualifying end marker.
        elif active and team != active_team:
            finish(qualifies=False)

        # Start a new sequence only when no sequence is currently active.
        if (
            not active
            and starts
            and pd.notna(team)
        ):

            active = True
            active_team = team
            active_match_period = match_period
            active_players = set()

        # Credit only players from the attacking team.
        if (
            active
            and team == active_team
            and pd.notna(player)
        ):
            active_players.add(
                (str(player), str(team))
            )

        # Shot/goal outcome on the attacking team's own event.
        if (
            active
            and team == active_team
            and terminal
        ):
            finish(qualifies=True)

        # End marker on the same team's event.
        elif (
            active
            and team == active_team
            and ends
        ):
            finish(qualifies=True)

    # Do not count unfinished sequences at dataset boundaries.
    finish(qualifies=False)

    return sequences


def _sequence_metric_values(
    events: pd.DataFrame,
    players: pd.DataFrame,
    minutes_map: dict,
    start_col: str,
    end_col: str | None = None,
    terminal_col: str | None = None,
) -> list[float] | None:
    """Calculate player involvement per 90 for one sequence definition."""

    # Missing required flags mean the metric is unavailable.
    if start_col not in events.columns:
        return None

    if end_col and end_col not in events.columns:
        return None

    if terminal_col and terminal_col not in events.columns:
        return None

    sequences = _reconstruct_flagged_sequences(
        events=events,
        start_col=start_col,
        end_col=end_col,
        terminal_col=terminal_col,
    )

    counts = {}

    for participants in sequences:

        for participant in participants:
            counts[participant] = (
                counts.get(participant, 0) + 1
            )

    # If the required flags exist but no qualifying sequences are found,
    # return zero rather than NaN.
    values = []

    for row in players.itertuples():

        key = (str(row.Player), str(row.Team))

        count = counts.get(key, 0)

        minutes = minutes_map.get(
            (row.Player, row.Team),
            np.nan,
        )

        values.append(
            _p90(float(count), minutes)
        )

    return values


# ---------------------------------------------------------
# PLAYER SEQUENCE INVOLVEMENT
# ---------------------------------------------------------

def _sequence_involvement(
    events: pd.DataFrame,
    players: pd.DataFrame,
    minutes_map: dict,
) -> pd.DataFrame:
    """Populate sequence involvement and defensive disruption metrics."""

    definitions = {
        "Buildup_Sequence_Involvement_p90": (
            "Buildup_play_sequence_start",
            "Buildup_play_sequence_end",
            None,
        ),

        "Long_Passing_Sequence_Involvement_p90": (
            "Ten_plus_pass_sequence_start",
            "Ten_plus_pass_sequence_end",
            None,
        ),

        "Shot_Ending_Sequence_Involvement_p90": (
            "Passing_Sequence_Start",
            None,
            "Shot_ending_passing_sequence",
        ),

        "Goal_Ending_Sequence_Involvement_p90": (
            "Passing_Sequence_Start",
            None,
            "Goal_ending_passing_sequence",
        ),
    }

    for metric, (
        start_col,
        end_col,
        terminal_col,
    ) in definitions.items():

        values = _sequence_metric_values(
            events=events,
            players=players,
            minutes_map=minutes_map,
            start_col=start_col,
            end_col=end_col,
            terminal_col=terminal_col,
        )

        if values is not None:
            players[metric] = values

    # Defensive disruption is attributed to the player performing
    # the defensive action carrying the disruption flag.
    disrupt_col = _find_col(
        events,
        ALIASES["def_disruption"],
    )

    if disrupt_col:

        disrupt = events[
            _truthy(events[disrupt_col])
        ].copy()

        disrupt = disrupt[
            disrupt["playerName"].notna()
            & disrupt["team"].notna()
        ]

        counts = disrupt.groupby(
            ["playerName", "team"]
        ).size()

        players["Sequence_Disruption_Contribution_p90"] = [
            _p90(
                float(
                    counts.get(
                        (row.Player, row.Team),
                        0,
                    )
                ),
                minutes_map.get(
                    (row.Player, row.Team),
                    np.nan,
                ),
            )
            for row in players.itertuples()
        ]

    return players


# ---------------------------------------------------------
# MAIN FUNCTION
# ---------------------------------------------------------

def build_advanced_player_metrics(
    events: pd.DataFrame,
    player_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return one advanced-metrics row per Player + Team.

    Call only with real event data.
    Missing optional flags produce NaN for dependent metrics.
    """

    if events is None or events.empty:

        columns = [
            "Player",
            "Team",
        ] + [
            c
            for group in ADVANCED_METRIC_GROUPS.values()
            for c in group
        ]

        return pd.DataFrame(columns=columns)

    xt_grid = (
        _build_xt_grid(events)
        if _build_xt_grid is not None
        else None
    )

    records = []
    minutes_map = {}

    unique_players = player_df[
        ["Player", "Team", "Minutes"]
    ].drop_duplicates(
        ["Player", "Team"]
    )

    for row in unique_players.itertuples(index=False):

        minutes = (
            float(row.Minutes)
            if pd.notna(row.Minutes)
            else np.nan
        )

        minutes_map[(row.Player, row.Team)] = minutes

        records.append(
            _metric_row(
                events,
                row.Player,
                row.Team,
                minutes,
                xt_grid,
            )
        )

    result = pd.DataFrame(records)

    result = _sequence_involvement(
        events,
        result,
        minutes_map,
    )

    return result
