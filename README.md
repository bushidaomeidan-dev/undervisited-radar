# Undervisited Radar entry

Forecasts which under-25,000-visit Roblox games in a snapshot will reach
100,000 visits within 30 days, and writes a ranked list of at most 10 picks.

Method: per-game trajectory features (growth slopes, exponential projections
with persistence decay, favorites/session staying-power signals, platform
drift) scored by a small gradient-boosted tree ensemble trained on the
competition's 12 public practice snapshots. The pick-list length is chosen
by expected score under a week-kind posterior inferred from platform drift
(quiet / normal / viral / no-breakout weeks), so no-breakout weeks get an
empty list.

`main.py` (Python 3.13, standard library only) reads `/input/<id>.in` and
writes `/output/<id>.out`. Deterministic; runs in well under the 2 s cap.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty. MIT licensed.
