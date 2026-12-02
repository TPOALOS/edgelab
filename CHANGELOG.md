# Changelog

## 1.1.0

- Fix: re-running with a different `--split` reset the trial count and the holdout looks; every split of the same file now counts.
- Fix: `--format json` printed `Infinity` (not valid JSON) for a strategy without turnover; it is now `null` with `breakeven_never: true`.
- A ledger line that is not a trial is reported with its line number instead of a traceback.
- Fix: values written as percentages (`0.1%`) were read a hundred times too large.
- Rows must run oldest to newest: a `date`/`datetime`/`timestamp`/`time` column (or `--date-col`) is checked, because a file sorted newest first silently made the oldest data the holdout.
- The holdout p-value now adjusts for skewness and fat tails (Probabilistic Sharpe Ratio), like the deflated Sharpe already did.
- "Check your data" warnings for constant returns, zero turnover in every row and 100%+ single-period returns; constant returns can never be SUPPORTED.
- `--extra-trials`, `--cost-bps` and `--periods-per-year` reject impossible values with a clear message.

## 1.0.0

First release.

- Package name `edgelab-quant` (the command is still `edgelab`).
- Packaging: SPDX licence metadata (`license = "MIT"`), which setuptools will require from February 2027.

- `run`: evaluates a strategy CSV on a chronological dev/holdout split and records it in an append-only JSON-lines trial ledger.
- Counts every distinct variant tried on the same data (plus `--extra-trials` for ones you did not record) and deflates the dev Sharpe for them.
- Tracks how many strategies have looked at the same holdout and tightens the holdout significance threshold accordingly.
- Cost stress: net Sharpe at an assumed cost, closed-form breakeven cost, and a 2x cost check.
- Buy-and-hold comparison on the holdout.
- `ledger`: lists recorded trials grouped by data file. Exit code 0/1 for SUPPORTED/NOT PROVEN so it works in CI.
