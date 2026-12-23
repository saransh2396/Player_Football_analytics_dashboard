# poeticscales — Player Profile Explorer

A standalone Streamlit app for player-level pitch maps and percentile-based
metric comparison, built on top of your Scoresway data pipeline output.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## What it does

**Percentile Profile tab**
- Pizza chart (mplsoccer `PyPizza`) and category-grouped percentile bar
  charts (Attacking / Passing / Carrying-Dribbling / Defending / Ball
  Security), computed from your real `Players_data_*.csv`.
- All counting stats are converted to **per-90** values before ranking, so
  players with different minutes are compared fairly.
- Choose the comparison pool from the sidebar: all players, same team, or a
  custom set of teams, plus a minutes threshold to exclude small samples.

**Compare 2 Players tab**
- Mirrored percentile bar chart, head-to-head, for any metric group.

**Pitch Maps tab**
- Pass map, **passes received map**, **passes received heatmap**, shot
  map, touch heatmap, defensive actions map, carry map, turnovers map —
  all mplsoccer, Opta pitch coordinates, poeticscales dark/teal theme.
- **Real event data**: upload a CSV/parquet matching the `Events_{league}`
  schema — `type, team, outcomeType, x, y, playerName, endX, endY` required,
  plus optional `game_id, periodId, Total_seconds/minute/second, is_shot,
  high_turnovers` used for extra accuracy. This is the exact format of
  `Events_La_Liga.parquet` / any other league export from your pipeline —
  any competition file in this shape is a drop-in replacement.
- Carries, progressive carries, and pass-recipients aren't raw columns in
  the event export — they're derived on upload the same way the
  Data_Preparation_Scoresway notebook does it (consecutive same-player
  events for carries; next-event-in-game for who received a pass). This
  runs once per uploaded file and is cached.
- **No event file yet?** The app auto-generates a small schema-correct
  synthetic match timeline scaled to that player's real counts (their real
  `Pass_att`, `Tackle_succ`, `Total_Carries`...), run through the exact
  same derivation logic as real data. Clearly labeled in the UI — swap in
  a real file any time, nothing else changes.

## Data

- `data/Players_data_La_Liga.csv` — bundled La Liga player-metrics dataset.
  Upload a different `Players_data_{comp}.csv` in the sidebar to switch competitions.
- Upload the matching `Events_La_Liga.parquet` (or CSV) in the sidebar to
  enable real pitch maps and the advanced event-derived metrics. The event file
  is not bundled, so no advanced event metrics are fabricated at startup.

## Project layout

```
app.py                     # Streamlit entrypoint
data_loader.py             # per-90 + rate metric engineering, percentile ranks
advanced_metrics.py        # advanced event-derived player metrics
event_data.py              # event CSV loader + synthetic event generator
pitch_maps.py               # mplsoccer pitch map functions
percentile_viz.py           # plotly bars + mplsoccer pizza chart
data/
  Players_data_FIFA_World_Cup.csv
requirements.txt
```

## Extending it

- **Add a metric**: add the raw column name to `PER90_SOURCE_COLS` or
  `RATE_PAIRS` in `data_loader.py`, add it to a group in `METRIC_GROUPS`,
  and (optionally) a friendly label in `PRETTY_NAMES`.
- **Add position filtering**: your current CSV has no `Position` column.
  If you add one in the notebook export, add a `position` selectbox in
  `app.py` next to the team filter and pass it into `get_comparison_pool`.
- **Add a new pitch map**: write a new function in `pitch_maps.py`
  following the existing pattern (filter `events` by `type`, draw on a
  `Pitch`/`VerticalPitch`), then add it to `plot_fns` in `app.py`.


## Advanced event-derived player metrics

When a **real event file** is uploaded, the app also calculates and benchmarks
these event-derived metrics. They are merged on `Player + Team`; synthetic
pitch-map events are never used for the advanced percentile profile.

| Metric | Calculation / interpretation |
|---|---|
| Shot accuracy % | Goals + Attempt Saved / all shot events × 100 |
| Forward pass % | Passes with `endX > x` / all pass attempts × 100 (assumes attacks progress toward +x) |
| Average pass length | Mean `pass_length`; falls back to Euclidean start/end coordinate distance |
| Carry xT | Sum of xT(end zone) − xT(start zone) for derived carries, using the app's empirical xT grid |
| Take-on to shot conversion % | Successful take-ons followed by the same player's shot within 10 seconds in the same match/period, divided by successful take-ons |
| Carry distance / 90 | Sum of inferred carry distances / minutes × 90 |
| Average carry distance | Mean inferred carry distance |
| Pressures / 90 | Count of `Pressure_Event`-style flags / minutes × 90 |
| High pressures / 90 | Count of opposition-final-third pressure flags / minutes × 90 |
| Counterpress regains / 90 | Count of 5-second opposition-half recovery flags / minutes × 90 |
| Defensive actions leading to counter / 90 | Count of the corresponding event flag / minutes × 90 |
| Possession losses / 90 | Count of the explicit possession-loss flag / minutes × 90 |
| Buildup / long / shot-ending / goal-ending sequence involvement / 90 | Unique qualifying sequences per 90. Every player with at least one event in a qualifying sequence receives credit. Requires a sequence/possession ID and the corresponding sequence flag. |
| Sequence disruption contribution / 90 | Count of defensive-action sequence-disruption flags / minutes × 90 |

Optional event flags are matched against common aliases in `advanced_metrics.py`.
If a required flag or sequence identifier is absent, the corresponding metric is
left blank (`NaN`) rather than incorrectly shown as zero. In particular, the
long-passing-sequence metric requires an explicit long-sequence flag; it is not
guessed from an arbitrary pass-count threshold. Check `ALIASES` in
`advanced_metrics.py` against your current Parquet column names if a metric is
blank unexpectedly.

Carry inference and pass-recipient inference are performed by `event_data.py`.
The next-event shift is isolated by both `game_id` and `periodId` to prevent
false carries/recipients across half-time. Percentiles for possession losses and
high turnovers are reversed so fewer losses score better.
