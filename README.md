# Undervisited Radar

Rank the small games most likely to break out next — before anyone is watching them.

Given a snapshot of 240–340 games (visits, favorites, average session length,
days since release, and 14 days of daily visits), this entry picks up to 10
currently undervisited games (`visits < 25,000`) predicted to cross 100,000
visits within the next 30 days. Scoring is DCG-like: correct picks earn more
at higher ranks, and in a week with no breakouts the only correct answer is an
empty list.

## Approach

- **Two rankers, blended by rank:** a gradient-boosted model and a ridge
  regression each rank the eligible games; the final order blends their ranks
  with a drift-conditioned GBM weight — 0.6 when the platform's overall drift
  is at or below −0.01 (quiet regime), 0.7 otherwise.
- **Signals that matter:** staying power shows up noisily in favorites share
  and session length; one-day spikes that fade and post-launch faders are the
  main false positives to suppress.
- **Drift-adaptive pick count:** the platform's overall drift (how established
  games' daily visits are moving) indicates the week type, and the entry
  adjusts how many picks it submits — 3 in quiet weeks, 5 in normal weeks,
  up to 10 in viral weeks — because over-picking is penalized when few games
  actually break out.
- **Deterministic, stdlib-only:** pure Python 3.13 standard library, no
  network, byte-identical output across runs, well inside the 2 s / 1 CPU /
  1 GB per-test budget.

## Verified results

- Official kit checker: **13/13 cases pass** (every case scores ≥ 0.4;
  per-case scores range from 0.4693 to 1.0000).
- Leave-one-out evaluation over held-out snapshots: **32/36 bar-points,
  mean DCG 0.6960** — the drift-conditioned blend beat the fixed 0.7 blend
  (31/36, 0.6765) and two rejected variants (depth-3 and added features,
  both 30/36).
- Submitted to the make.fun "Undervisited Radar" contest ($500 pool) as entry
  `01a24b7e-487a-70b7-9498-a02142fa35de`.
- Final result: **rank 1589 of 11069, score 70** (final round judged
  2026-12-06; the paid places were the top 15, so this entry finished
  outside the prize places).

## Layout

- `main.py` — the entry: reads `/input/<id>.in`, writes the ranked picks to
  `/output/<id>.out`. Model weights are embedded; the training script was
  kept out of the submitted tree to keep the entry small.
