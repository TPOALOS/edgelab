"""Load a strategy CSV, split it, and decide whether the edge survives the checks."""
import csv
import datetime
import hashlib
import math
import time

from . import ledger, stats

MIN_SEGMENT = 20  # minimum observations in each of dev and holdout


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _column(rows, header, name, path):
    if name not in header:
        raise ValueError("%s: column %r not found (columns: %s)" % (path, name, ", ".join(header)))
    out = []
    for i, row in enumerate(rows, 2):
        raw = (row.get(name) or "").strip()
        percent = raw.endswith("%")
        try:
            v = float(raw[:-1] if percent else raw)
        except ValueError:
            raise ValueError("%s line %d: %r is not a number in column %r" % (path, i, row.get(name), name))
        if not math.isfinite(v):
            raise ValueError("%s line %d: non-finite value in column %r" % (path, i, name))
        out.append(v / 100.0 if percent else v)
    return out


DATE_COLUMNS = ("date", "datetime", "timestamp", "time")


def _parse_time(raw):
    s = (raw or "").strip()
    try:
        return float(s)
    except ValueError:
        pass
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    t = datetime.datetime.fromisoformat(s)
    if t.tzinfo is not None:
        t = t.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return (t - datetime.datetime(1970, 1, 1)).total_seconds()


def check_time_order(rows, header, path, date_col=None):
    """Make sure rows run oldest to newest, because the holdout is the last part of the file.

    With an explicit date_col every value must parse. Without one, a column called date, datetime, timestamp or time is
    checked when all of its values parse; otherwise the check is skipped. Returns the column checked, or None.
    """
    explicit = date_col is not None
    if not explicit:
        low = {h.strip().lower(): h for h in header}
        date_col = next((low[n] for n in DATE_COLUMNS if n in low), None)
        if date_col is None:
            return None
    elif date_col not in header:
        raise ValueError("%s: date column %r not found (columns: %s)" % (path, date_col, ", ".join(header)))
    times = []
    for i, row in enumerate(rows, 2):
        try:
            times.append(_parse_time(row.get(date_col)))
        except (ValueError, TypeError):
            if explicit:
                raise ValueError("%s line %d: %r in column %r is not a date or a number" % (path, i, row.get(date_col), date_col))
            return None
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            what = "repeats the date of" if times[i] == times[i - 1] else "is earlier than"
            raise ValueError("%s line %d %s line %d (column %r). Sort the file oldest first: the holdout must be the most "
                             "recent data." % (path, i + 2, what, i + 1, date_col))
    return date_col


def load(path, ret_col, turnover_col=None, bench_col=None, date_col=None):
    """Read returns (and optional turnover / benchmark) as float lists. Row order must be time order."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError("%s: no data rows" % path)
    check_time_order(rows, header, path, date_col)
    series = {"ret": _column(rows, header, ret_col, path)}
    if turnover_col:
        series["turnover"] = _column(rows, header, turnover_col, path)
        if any(v < 0 for v in series["turnover"]):
            raise ValueError("%s: turnover must be >= 0 (fraction of capital traded each period)" % path)
    if bench_col:
        series["bench"] = _column(rows, header, bench_col, path)
    return series


def net_returns(ret, turnover, cost_bps):
    if turnover is None:
        return list(ret)
    c = cost_bps / 1e4
    return [r - t * c for r, t in zip(ret, turnover)]


def split_index(n, split):
    if not 0.1 <= split <= 0.9:
        raise ValueError("--split must be between 0.1 and 0.9")
    k = int(n * split)
    if k < MIN_SEGMENT or n - k < MIN_SEGMENT:
        raise ValueError("need at least %d observations in both dev and holdout (got %d / %d)" % (MIN_SEGMENT, k, n - k))
    return k


def evaluate(series, *, name, data_sha, ret_col, turnover_col, bench_col, split, cost_bps, ppy,
             prior_entries, extra_trials=0):
    """Compute the report for one strategy. prior_entries: ledger entries (any data) before this run."""
    ret = series["ret"]
    turn = series.get("turnover")
    bench = series.get("bench")
    n = len(ret)
    k = split_index(n, split)

    net = net_returns(ret, turn, cost_bps)
    dev_net, hold_net = net[:k], net[k:]
    dev_gross, hold_gross = ret[:k], ret[k:]

    entry = {
        "name": name, "data_sha256": data_sha, "split": split, "ret_col": ret_col, "turnover_col": turnover_col,
        "n": n, "cost_bps": cost_bps, "ppy": ppy,
        "dev_pp_sharpe": stats.pp_sharpe(dev_net),
        "dev_sharpe_net": stats.sharpe(dev_net, ppy),
        "holdout_sharpe_net": stats.sharpe(hold_net, ppy),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # every split of the same file counts: moving the split is another try, and the holdouts overlap
    same_data = [e for e in prior_entries if e["data_sha256"] == data_sha]
    key = ledger.trial_key(entry)
    is_new = all(ledger.trial_key(e) != key for e in same_data)
    pool = same_data + ([entry] if is_new else [])
    tracked = len(pool)
    n_trials = tracked + max(0, extra_trials)
    looks = len({ledger.trial_key(e) for e in pool})

    dsr, sr0 = stats.deflated_sharpe(dev_net, [e["dev_pp_sharpe"] for e in pool], n_trials)
    p_hold = stats.one_sided_p(hold_net)
    alpha = 0.05 / max(looks, 1)

    mean_turn = stats.mean(turn) if turn is not None else None
    if turn is None:
        breakeven = None
    elif mean_turn <= 1e-15:
        breakeven = float("inf") if stats.mean(ret) > 0 else 0.0
    else:
        breakeven = max(0.0, stats.mean(ret) / mean_turn * 1e4)

    dev_s, hold_s = entry["dev_sharpe_net"], entry["holdout_sharpe_net"]
    checks = []

    checks.append(("Dev Sharpe survives the number of trials (deflated >= 95%)",
                   dsr >= 0.95, "DSR %.1f%% over %d trial(s), luck level Sharpe %.2f" % (
                       dsr * 100, n_trials, sr0 * math.sqrt(ppy))))
    checks.append(("Holdout is significant after %d look(s) at it" % looks,
                   hold_s > 0 and p_hold <= alpha, "one-sided p = %.4f, needs <= %.4f" % (p_hold, alpha)))
    if dev_s > 0:
        checks.append(("Holdout keeps >= 50% of the dev Sharpe",
                       hold_s >= 0.5 * dev_s, "holdout %.2f vs dev %.2f" % (hold_s, dev_s)))
    else:
        checks.append(("Holdout keeps >= 50% of the dev Sharpe", False, "dev Sharpe is not positive (%.2f)" % dev_s))
    if bench is not None:
        bh = stats.sharpe(bench[k:], ppy)
        checks.append(("Holdout beats buy-and-hold", hold_s > bh, "strategy %.2f vs benchmark %.2f" % (hold_s, bh)))
    else:
        bh = None
        checks.append(("Holdout beats buy-and-hold", None, "no benchmark column given"))
    if breakeven is None:
        checks.append(("Edge survives 2x the assumed cost", None, "no turnover column given, costs not tested"))
    else:
        ok = breakeven >= 2 * cost_bps
        be = "never (no turnover)" if math.isinf(breakeven) else "%.1f bps" % breakeven
        checks.append(("Edge survives 2x the assumed cost", ok, "breakeven cost %s vs assumed %.1f bps" % (be, cost_bps)))

    warnings = []
    constant = False
    for label, seg in (("dev", dev_gross), ("holdout", hold_gross)):
        if stats.stdev(seg) < 1e-15:
            constant = True
            warnings.append("every %s return is %g: is --ret-col the right column? A Sharpe ratio is meaningless here." % (label, seg[0]))
    if turn is not None and all(t == 0 for t in turn):
        warnings.append("turnover is zero in every row, so costs never apply; check --turnover-col.")
    if any(abs(r) >= 1.0 for r in ret):
        warnings.append("some returns are 100% or more in one period; are they percentages written without a % sign?")

    failed = [c for c in checks if c[1] is False]
    verdict = "SUPPORTED" if not failed and not constant else "NOT PROVEN"
    return {
        "name": name, "n": n, "n_dev": k, "n_holdout": n - k, "split": split, "cost_bps": cost_bps,
        "ppy": ppy,
        "dev_sharpe_gross": stats.sharpe(dev_gross, ppy), "dev_sharpe_net": dev_s,
        "holdout_sharpe_gross": stats.sharpe(hold_gross, ppy), "holdout_sharpe_net": hold_s,
        "benchmark_holdout_sharpe": bh,
        "breakeven_cost_bps": breakeven,
        "trials_tracked": tracked, "trials_extra": max(0, extra_trials), "trials_total": n_trials,
        "holdout_looks": looks, "dsr": dsr, "holdout_p": p_hold,
        "checks": [{"name": c[0], "passed": c[1], "detail": c[2]} for c in checks],
        "warnings": warnings,
        "verdict": verdict, "is_new_trial": is_new, "_entry": entry,
    }
