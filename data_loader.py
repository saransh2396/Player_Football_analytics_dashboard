"""
Data loading + metric engineering for the player profile app.

Takes the raw output of the Scoresway notebook pipeline
(`Players_data_{comp}.csv`, i.e. `players_new_data_df`) and derives:
  - per-90 versions of all volume/count stats
  - success-rate (%) versions of attempt/success pairs
  - percentile ranks for every derived metric, computed within a
    chosen comparison pool (all players / same team / custom list)
"""

import numpy as np
import pandas as pd

# Attempt/success column pairs -> success rate metric name
RATE_PAIRS = {
    "Pass_att": ("Pass_succ", "Pass_completion_%"),
    "Interception_att": ("Interception_succ", "Interception_success_%"),
    "Clearance_att": ("Clearance_succ", "Clearance_success_%"),
    "Aerial_att": ("Aerial_succ", "Aerial_duel_win_%"),
    "BallRecovery_att": ("BallRecovery_succ", "BallRecovery_success_%"),
    "Tackle_att": ("Tackle_succ", "Tackle_success_%"),
    "TakeOn_att": ("TakeOn_succ", "TakeOn_success_%"),
    "Challenge_att": ("Challenge_succ", "Challenge_success_%"),
}

# Count columns that should be converted to per-90 rates for fair comparison
PER90_SOURCE_COLS = [
    "Pass_att", "Pass_succ", "Interception_succ", "Clearance_succ",
    "Aerial_succ", "BallRecovery_succ", "Tackle_succ", "TakeOn_att",
    "TakeOn_succ", "Goal_succ", "Challenge_succ", "Shot_Att", "SOT",
    "Passes in final 3rd", "PPA", "Prog_passes", "PrgR",
    "High_Turnovers", "Assisted_Shots", "Total_Carries",
    "Progressive_Carries", "SCA", "GCA",
]

# xT is usually reported as a total (not per90) but per90 view is useful too
EXTRA_PER90 = ["xT"]

# Metric groups used for radar / pizza charts and category filtering
METRIC_GROUPS = {
    "Attacking": [
        "Goal_succ_p90", "Shot_Att_p90", "SOT_p90", "xT_p90",
        "Assisted_Shots_p90", "SCA_p90", "GCA_p90",
    ],
    "Passing": [
        "Pass_att_p90", "Pass_completion_%", "Passes in final 3rd_p90",
        "PPA_p90", "Prog_passes_p90", "PrgR_p90",
    ],
    "Carrying / Dribbling": [
        "Total_Carries_p90", "Progressive_Carries_p90",
        "TakeOn_att_p90", "TakeOn_success_%",
    ],
    "Defending": [
        "Tackle_succ_p90", "Interception_succ_p90", "Clearance_succ_p90",
        "BallRecovery_succ_p90", "Aerial_duel_win_%", "Challenge_succ_p90",
    ],
    "Ball Security": [
        "High_Turnovers_p90", "SCA_per100Pass", "GCA_per100Pass", "GCA_per_SCA",
    ],
}

PRETTY_NAMES = {
    "Pass_att_p90": "Passes / 90",
    "Pass_succ_p90": "Completed Passes / 90",
    "Pass_completion_%": "Pass Completion %",
    "Interception_succ_p90": "Interceptions / 90",
    "Clearance_succ_p90": "Clearances / 90",
    "Aerial_succ_p90": "Aerial Wins / 90",
    "Aerial_duel_win_%": "Aerial Win %",
    "BallRecovery_succ_p90": "Ball Recoveries / 90",
    "Tackle_succ_p90": "Tackles / 90",
    "TakeOn_att_p90": "Take-Ons Attempted / 90",
    "TakeOn_success_%": "Take-On Success %",
    "Goal_succ_p90": "Goals / 90",
    "Challenge_succ_p90": "Challenges Won / 90",
    "Shot_Att_p90": "Shots / 90",
    "SOT_p90": "Shots on Target / 90",
    "xT_p90": "xT / 90",
    "Passes in final 3rd_p90": "Passes into Final 3rd / 90",
    "PPA_p90": "Passes into Box / 90",
    "Prog_passes_p90": "Progressive Passes / 90",
    "PrgR_p90": "Progressive Passes Received / 90",
    "High_Turnovers_p90": "High Turnovers / 90",
    "Assisted_Shots_p90": "Shot-Creating Passes / 90",
    "Total_Carries_p90": "Carries / 90",
    "Progressive_Carries_p90": "Progressive Carries / 90",
    "SCA_p90": "Shot-Creating Actions / 90",
    "GCA_p90": "Goal-Creating Actions / 90",
    "SCA_per100Pass": "SCA per 100 Passes",
    "GCA_per100Pass": "GCA per 100 Passes",
    "GCA_per_SCA": "GCA per SCA",
}


def pretty(col: str) -> str:
    return PRETTY_NAMES.get(col, col.replace("_", " "))


def load_player_data(file) -> pd.DataFrame:
    """Load the raw players_new_data_df export and engineer metrics."""
    df = pd.read_csv(file)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.drop_duplicates(subset=["Player", "Team"]).reset_index(drop=True)
    df["Minutes"] = df["Minutes"].fillna(0)

    # Guard against zero minutes when computing per-90 values
    safe_minutes = df["Minutes"].replace(0, np.nan)

    for col in PER90_SOURCE_COLS + EXTRA_PER90:
        if col in df.columns:
            df[f"{col}_p90"] = (df[col] / safe_minutes * 90).fillna(0).round(3)

    for att_col, (succ_col, rate_name) in RATE_PAIRS.items():
        if att_col in df.columns and succ_col in df.columns:
            df[rate_name] = np.where(
                df[att_col] > 0, (df[succ_col] / df[att_col] * 100).round(1), 0.0
            )

    return df


def get_comparison_pool(df: pd.DataFrame, pool: str, team_list=None, min_minutes: int = 0) -> pd.DataFrame:
    """Return the subset of players a given player should be benchmarked against."""
    pool_df = df[df["Minutes"] >= min_minutes]
    if pool == "Same team" and team_list:
        pool_df = pool_df[pool_df["Team"].isin(team_list)]
    elif pool == "Custom teams" and team_list:
        pool_df = pool_df[pool_df["Team"].isin(team_list)]
    return pool_df


LOWER_IS_BETTER = {"High_Turnovers_p90", "Possession_Losses_p90"}


def compute_percentiles(pool_df: pd.DataFrame, metric_cols: list) -> pd.DataFrame:
    """Add {metric}_pct percentile-rank columns (0-100) computed within pool_df."""
    out = pool_df.copy()
    for col in metric_cols:
        if col in out.columns and out[col].notna().sum() > 1:
            out[f"{col}_pct"] = out[col].rank(pct=True, ascending=col not in LOWER_IS_BETTER) * 100
        elif col in out.columns and out[col].notna().sum() == 1:
            out[f"{col}_pct"] = np.where(out[col].notna(), 100.0, np.nan)
        elif col in out.columns and out[col].notna().sum() == 0:
            out[f"{col}_pct"] = np.nan
        else:
            out[f"{col}_pct"] = 50.0
    return out


def all_metric_cols() -> list:
    cols = []
    for grp in METRIC_GROUPS.values():
        cols.extend(grp)
    # dedupe, keep order
    seen = set()
    uniq = []
    for c in cols:
        if c not in seen:
            uniq.append(c)
            seen.add(c)
    return uniq
