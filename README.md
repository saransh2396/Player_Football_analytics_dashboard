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

- `data/Players_data_FIFA_World_Cup.csv` — your uploaded sample, bundled as
  the default player-metrics dataset. Upload a different `Players_data_{comp}.csv`
  (or any file with the same columns) in the sidebar to switch competitions.
- `data/Events_La_Liga_sample.parquet` — a trimmed (15-game) sample in the
  real `Events_{league}` schema, bundled purely so you can see the pitch-map
  upload flow work end to end. **Its players don't overlap with the FIFA
  World Cup metrics file above**, so if you upload it you'll need to note
  player names won't match until you pair it with a matching `Players_data_*`
  export — upload your own matching metrics + events pair from the same
  competition for full functionality.

## Project layout

```
app.py                     # Streamlit entrypoint
src/
  data_loader.py           # per-90 + rate metric engineering, percentile ranks
  event_data.py             # event CSV loader + synthetic event generator
  pitch_maps.py              # mplsoccer pitch map functions
  percentile_viz.py          # plotly bars + mplsoccer pizza chart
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
