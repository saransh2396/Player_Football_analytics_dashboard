"""
Event-level data handling, tailored to the real event export schema:

    type, periodId, minute, second, team, outcomeType, x, y, playerName,
    keyPass, assist, game, game_id, endX, endY, pass_length, Goal_Mouth_Y,
    goal_mouth_z, is_shot, goal_mouth_x, Total_seconds, Assisted_Shots,
    ... (plus PPDA/Field Tilt/sequence flags used elsewhere in the pipeline)

This is the shape of `Events_{league}.parquet` (one row per on-ball event,
Opta 0-100 pitch coordinates). Any league/competition export in this same
format is a drop-in replacement -- nothing else in the app needs to change.

Two kinds of things are NOT present as raw columns and have to be derived,
same as in the Data_Preparation_Scoresway notebook:
  - carries / progressive carries (STEP 1-5 in the notebook: inferred from
    consecutive same-player events)
  - pass "recipient" (needed for passes-received maps): the next event in
    the same game, if it belongs to a teammate, tells us who received the
    ball and where (the passer's endX/endY).

`prepare_events()` runs both derivations once per uploaded file and is
shared by both the real-data path and the synthetic sample-data path, so
every pitch map function only ever has to deal with one, already-enriched
schema.
"""

import numpy as np
import pandas as pd

REQUIRED_COLS = ["type", "team", "outcomeType", "x", "y", "playerName", "endX", "endY"]

DEAD_BALL_EVENTS = ["Corner Awarded", "Foul throw-in", "Start delay", "End delay"]
NON_CARRY_EVENTS = ["Pass", "Goal", "Miss", "Attempt Saved", "Post"]
DEFENSIVE_TYPES = ["Tackle", "Interception", "BallRecovery", "Clearance", "Aerial", "Challenge"]
ON_TARGET_SHOT_TYPES = ["Goal", "Attempt Saved"]
SHOT_TYPES = ["Goal", "Miss", "Attempt Saved", "Post"]
PROG_THRESHOLD = 10


def load_event_data(file) -> pd.DataFrame:
    """Load a raw event export (csv or parquet) and validate its schema."""
    name = getattr(file, "name", str(file))
    if name.endswith(".parquet"):
        df = pd.read_parquet(file)
    else:
        df = pd.read_csv(file)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Event file is missing required columns: {missing}. "
            f"Expected the `Events_{{league}}.parquet` schema: {REQUIRED_COLS} "
            f"(plus optional game_id/periodId/Total_seconds/is_shot/high_turnovers)."
        )
    return prepare_events(df)


def prepare_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive carries, progressive carries, and pass-recipient info, following
    the same logic as the Data_Preparation_Scoresway notebook (STEP 0-5).
    """
    df = df.copy()

    if "game_id" not in df.columns:
        df["game_id"] = 0
    if "periodId" not in df.columns:
        df["periodId"] = 1
    if "Total_seconds" not in df.columns:
        df["Total_seconds"] = df.get("minute", 0).fillna(0) * 60 + df.get("second", 0).fillna(0)
    if "is_shot" not in df.columns:
        df["is_shot"] = df["type"].isin(SHOT_TYPES)
    if "high_turnovers" not in df.columns:
        df["high_turnovers"] = df["type"] == "Dispossessed"

    df = df.sort_values(["game_id", "periodId", "Total_seconds"]).reset_index(drop=True)

    # ---- STEP 1: next-event features, shifted within each game -----------
    next_cols = ["playerName", "team", "x", "y", "endX", "endY", "Total_seconds", "type"]
    shifted = df.groupby("game_id")[next_cols].shift(-1)
    df["next_player"] = shifted["playerName"]
    df["next_team"] = shifted["team"]
    df["next_x"] = shifted["x"]
    df["next_y"] = shifted["y"]
    df["next_time"] = shifted["Total_seconds"]
    df["next_type"] = shifted["type"]

    # ---- STEP 2: movement --------------------------------------------------
    df["dx"] = df["next_x"] - df["x"]
    df["dy"] = df["next_y"] - df["y"]
    df["distance"] = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2)
    df["time_diff"] = df["next_time"] - df["Total_seconds"]

    # ---- STEP 3: true dribbles ----------------------------------------------
    df["is_true_dribble"] = df["type"].isin(["TakeOn", "Good Skill"])

    # ---- STEP 4: inferred carries -------------------------------------------
    df["is_carry"] = (
        (df["playerName"] == df["next_player"])
        & (df["team"] == df["next_team"])
        & (~df["type"].isin(DEAD_BALL_EVENTS))
        & (~df["type"].isin(NON_CARRY_EVENTS))
        & (df["distance"] > 3)
        & (df["time_diff"] >= 0) & (df["time_diff"] <= 8)
    )
    df["carry_endX"] = np.where(df["is_carry"], df["next_x"], np.nan)
    df["carry_endY"] = np.where(df["is_carry"], df["next_y"], np.nan)

    # ---- STEP 5: progressive carries ----------------------------------------
    df["progressive_carry"] = df["is_carry"] & (df["dx"] > PROG_THRESHOLD)

    # ---- Pass recipient (for "passes received" maps) ------------------------
    # A completed pass whose very next event in the game belongs to a
    # teammate (a different player) is treated as received by that player,
    # at the pass's own endX/endY (where the ball arrived).
    df["pass_recipient"] = np.where(
        (df["type"] == "Pass")
        & (df["outcomeType"] == "Successful")
        & (df["team"] == df["next_team"])
        & (df["playerName"] != df["next_player"])
        & df["next_player"].notna(),
        df["next_player"],
        np.nan,
    )

    return df


# ------------------------------------------------------------------ getters
def passes_made(df, player):
    return df[(df["type"] == "Pass") & (df["playerName"] == player)]


def passes_received(df, player):
    return df[df["pass_recipient"] == player]


def shots(df, player):
    return df[df["is_shot"] & (df["playerName"] == player)]


def defensive_actions(df, player):
    return df[df["type"].isin(DEFENSIVE_TYPES) & (df["playerName"] == player)]


def carries(df, player):
    return df[df["is_carry"] & (df["playerName"] == player)]


def touches(df, player):
    return df[df["playerName"] == player]


def high_turnovers(df, player):
    return df[df["high_turnovers"] & (df["playerName"] == player)]


# --------------------------------------------------------------- synthetic
def generate_sample_events(player_row: pd.Series, seed: int = None) -> pd.DataFrame:
    """
    Build a small, schema-correct synthetic match timeline around one
    player -- used only when no real event file has been uploaded. The
    timeline is run through the same `prepare_events()` derivation as real
    data, so carries / progressive carries / passes-received all come out
    consistently rather than being faked separately.
    """
    rng = np.random.default_rng(seed or abs(hash(player_row.get("Player", "x"))) % (2**32))
    player = player_row.get("Player", "Unknown")
    team = player_row.get("Team", "Unknown")
    teammates = [f"Teammate {i}" for i in range(1, 6)]
    opponents = [f"Opponent {i}" for i in range(1, 6)]
    opp_team = "Opponents"

    rows = []
    t = [0.0]

    def emit(playerName, team_, etype, outcome, x, y, endX=None, endY=None, is_shot=False, high_turn=False):
        t[0] += rng.uniform(2, 6)
        rows.append({
            "type": etype, "team": team_, "outcomeType": outcome,
            "x": x, "y": y, "endX": endX if endX is not None else x, "endY": endY if endY is not None else y,
            "playerName": playerName, "game_id": 0, "periodId": 1, "Total_seconds": t[0],
            "is_shot": is_shot, "high_turnovers": high_turn,
        })

    pass_att = int(player_row.get("Pass_att", 0))
    pass_succ = int(player_row.get("Pass_succ", 0))
    for i in range(pass_att):
        ok = i < pass_succ
        x, y = rng.uniform(10, 85), rng.uniform(5, 95)
        ex, ey = np.clip(x + rng.uniform(5, 25), 0, 100), np.clip(y + rng.uniform(-20, 20), 0, 100)
        emit(player, team, "Pass", "Successful" if ok else "Unsuccessful", x, y, ex, ey)
        if ok:
            emit(rng.choice(teammates), team, "BallTouch", "Successful", ex, ey)
        else:
            emit(rng.choice(opponents), opp_team, "Interception", "Successful", ex, ey)

    carries_n = int(player_row.get("Total_Carries", 0))
    prog_n = int(player_row.get("Progressive_Carries", 0))
    for i in range(carries_n):
        x, y = rng.uniform(15, 75), rng.uniform(10, 90)
        dx = rng.uniform(11, 20) if i < prog_n else rng.uniform(3.5, 9)
        emit(player, team, "BallTouch", "Successful", x, y)
        emit(player, team, "BallTouch", "Successful", np.clip(x + dx, 0, 100), y)

    shots_n = int(player_row.get("Shot_Att", 0))
    sot_n = int(player_row.get("SOT", 0))
    for i in range(shots_n):
        x, y = rng.uniform(75, 97), rng.uniform(30, 70)
        etype = "Goal" if i == 0 and sot_n > 0 else ("Attempt Saved" if i < sot_n else "Miss")
        emit(player, team, etype, "Successful" if etype != "Miss" else "Unsuccessful", x, y, is_shot=True)

    for _ in range(int(player_row.get("Tackle_succ", 0))):
        emit(player, team, "Tackle", "Successful", rng.uniform(10, 80), rng.uniform(5, 95))
    for _ in range(int(player_row.get("Interception_succ", 0))):
        emit(player, team, "Interception", "Successful", rng.uniform(10, 75), rng.uniform(5, 95))
    for _ in range(int(player_row.get("BallRecovery_succ", 0))):
        emit(player, team, "BallRecovery", "Successful", rng.uniform(15, 80), rng.uniform(5, 95))
    for _ in range(int(player_row.get("Clearance_succ", 0))):
        emit(player, team, "Clearance", "Successful", rng.uniform(2, 30), rng.uniform(5, 95))
    for _ in range(int(player_row.get("Aerial_succ", 0))):
        emit(player, team, "Aerial", "Successful", rng.uniform(10, 90), rng.uniform(5, 95))
    for _ in range(int(player_row.get("High_Turnovers", 0))):
        emit(player, team, "Dispossessed", "Unsuccessful", rng.uniform(55, 95), rng.uniform(10, 90), high_turn=True)

    if not rows:
        empty = pd.DataFrame(columns=REQUIRED_COLS + ["game_id", "periodId", "Total_seconds", "is_shot", "high_turnovers"])
        return prepare_events(empty)

    raw = pd.DataFrame(rows)
    return prepare_events(raw)
