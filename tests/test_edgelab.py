import contextlib
import io
import json
import math
import os
import random
import tempfile
import unittest

from edgelab import cli, core, ledger, stats


def write_csv(path, drift, n=1500, seed=1, turnover=0.5, header="ret,turnover,bench"):
    rng = random.Random(seed)
    with open(path, "w") as fh:
        fh.write(header + "\n")
        for _ in range(n):
            fh.write("%.6f,%.3f,%.6f\n" % (rng.gauss(drift, 0.01), turnover, rng.gauss(0.0003, 0.01)))


def run_cli(args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(args)
    return code, out.getvalue(), err.getvalue()


class StatsTests(unittest.TestCase):
    def test_sharpe_flat_series_is_zero(self):
        self.assertEqual(stats.pp_sharpe([0.01] * 10), 0.0)

    def test_expected_max_sharpe_grows_with_trials(self):
        a = stats.expected_max_sharpe(0.01, 10)
        b = stats.expected_max_sharpe(0.01, 1000)
        self.assertGreater(b, a)
        self.assertEqual(stats.expected_max_sharpe(0.01, 1), 0.0)

    def test_more_trials_lower_dsr(self):
        rng = random.Random(3)
        x = [rng.gauss(0.0006, 0.01) for _ in range(800)]
        d1, _ = stats.deflated_sharpe(x, [], 1)
        d100, _ = stats.deflated_sharpe(x, [], 100)
        self.assertGreater(d1, d100)

    def test_p_value_small_for_strong_drift(self):
        rng = random.Random(4)
        x = [rng.gauss(0.003, 0.01) for _ in range(500)]
        self.assertLess(stats.one_sided_p(x), 0.001)


    def test_p_value_close_to_normal_for_normal_returns(self):
        rng = random.Random(8)
        x = [rng.gauss(0.0008, 0.01) for _ in range(2000)]
        naive = 1 - stats._N.cdf(stats.pp_sharpe(x) * math.sqrt(len(x)))
        self.assertAlmostEqual(stats.one_sided_p(x), naive, delta=0.02)

    def test_negative_skew_is_less_significant_than_normal_approximation(self):
        # small frequent gains, rare large losses: the normal approximation overstates confidence
        rng = random.Random(9)
        x = [(-0.08 if rng.random() < 0.02 else 0.003) + rng.gauss(0, 0.001) for _ in range(1500)]
        naive = 1 - stats._N.cdf(stats.pp_sharpe(x) * math.sqrt(len(x)))
        self.assertGreater(stats.one_sided_p(x), naive)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.csv = os.path.join(self.dir.name, "s.csv")
        self.led = os.path.join(self.dir.name, "l.jsonl")

    def args(self, name="a", *extra):
        return ["run", self.csv, "--name", name, "--turnover-col", "turnover", "--bench-col", "bench",
                "--ledger", self.led] + list(extra)

    def test_noise_not_proven_edge_supported(self):
        write_csv(self.csv, 0.0)
        code, out, _ = run_cli(self.args())
        self.assertEqual(code, 1)
        self.assertIn("NOT PROVEN", out)
        write_csv(self.csv, 0.0012)
        code, out, _ = run_cli(self.args("b"))
        self.assertEqual(code, 0, out)
        self.assertIn("SUPPORTED", out)

    def test_rerun_same_trial_not_double_counted(self):
        write_csv(self.csv, 0.001)
        run_cli(self.args())
        run_cli(self.args())
        self.assertEqual(len(ledger.read(self.led)), 1)

    def test_new_names_accumulate_trials_and_looks(self):
        write_csv(self.csv, 0.001)
        for i in range(5):
            run_cli(self.args("v%d" % i))
        code, out, _ = run_cli(self.args("v5", "--format", "json"))
        rep = json.loads(out)
        self.assertEqual(rep["trials_tracked"], 6)
        self.assertEqual(rep["holdout_looks"], 6)
        self.assertEqual(len(ledger.read(self.led)), 6)

    def test_more_trials_never_improve_dsr(self):
        write_csv(self.csv, 0.0007)
        _, out1, _ = run_cli(self.args("only", "--no-log", "--format", "json"))
        _, out2, _ = run_cli(self.args("only", "--no-log", "--format", "json", "--extra-trials", "200"))
        self.assertGreater(json.loads(out1)["dsr"], json.loads(out2)["dsr"])

    def test_different_data_is_separate_pool(self):
        write_csv(self.csv, 0.001, seed=1)
        run_cli(self.args("a"))
        write_csv(self.csv, 0.001, seed=2)
        _, out, _ = run_cli(self.args("a", "--format", "json"))
        self.assertEqual(json.loads(out)["trials_tracked"], 1)

    def test_no_log_writes_nothing(self):
        write_csv(self.csv, 0.001)
        run_cli(self.args("a", "--no-log"))
        self.assertFalse(os.path.exists(self.led))

    def test_breakeven_cost_closed_form(self):
        write_csv(self.csv, 0.001, turnover=0.5)
        s = core.load(self.csv, "ret", "turnover")
        _, out, _ = run_cli(self.args("a", "--no-log", "--format", "json"))
        be = json.loads(out)["breakeven_cost_bps"]
        self.assertAlmostEqual(be, stats.mean(s["ret"]) / 0.5 * 1e4, places=6)

    def test_no_turnover_skips_cost_check(self):
        write_csv(self.csv, 0.001)
        _, out, _ = run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log", "--format", "json"])
        checks = {c["name"]: c["passed"] for c in json.loads(out)["checks"]}
        self.assertIsNone(checks["Edge survives 2x the assumed cost"])

    def test_errors(self):
        write_csv(self.csv, 0.001)
        self.assertEqual(run_cli(["run", self.csv, "--name", "a", "--ret-col", "nope", "--ledger", self.led])[0], 2)
        self.assertEqual(run_cli(["run", self.csv + ".missing", "--name", "a", "--ledger", self.led])[0], 2)
        self.assertEqual(run_cli(self.args("a", "--split", "0.99"))[0], 2)
        with open(self.csv, "w") as fh:
            fh.write("ret\n0.01\nabc\n")
        self.assertEqual(run_cli(["run", self.csv, "--name", "a", "--ledger", self.led])[0], 2)

    def test_bad_numeric_options_rejected(self):
        write_csv(self.csv, 0.001)
        for bad in (["--extra-trials", "-1"], ["--cost-bps", "-2"], ["--periods-per-year", "0"], ["--periods-per-year", "-252"]):
            code, _, err = run_cli(self.args("a", "--no-log", *bad))
            self.assertEqual(code, 2, bad)
            self.assertIn("edgelab: error:", err)

    def write_dated(self, dates, header="date,ret"):
        with open(self.csv, "w") as fh:
            fh.write(header + "\n")
            for d in dates:
                fh.write("%s,0.001\n" % d)

    def days(self, n=100):
        import datetime
        start = datetime.date(2020, 1, 1)
        return [(start + datetime.timedelta(days=i)).isoformat() for i in range(n)]

    def test_sorted_dates_accepted(self):
        self.write_dated(self.days())
        self.assertNotEqual(run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log"])[0], 2)

    def test_reversed_dates_rejected(self):
        self.write_dated(list(reversed(self.days())))
        code, _, err = run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log"])
        self.assertEqual(code, 2)
        self.assertIn("is earlier than", err)
        self.assertIn("oldest first", err)

    def test_duplicate_dates_rejected(self):
        d = self.days()
        d[50] = d[49]
        self.write_dated(d)
        code, _, err = run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log"])
        self.assertEqual(code, 2)
        self.assertIn("line 52 repeats the date of line 51", err)

    def test_timestamps_with_time_zone_and_epochs(self):
        self.write_dated(["2024-01-01T%02d:00:00Z" % h for h in range(24)] + ["2024-01-02T%02d:00:00+00:00" % h for h in range(24)]
                         + ["2024-01-03T%02d:00:00+03:00" % h for h in range(3, 24)] + ["2024-01-04T00:30:00+03:00"], header="timestamp,ret")
        self.assertNotEqual(run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log"])[0], 2)
        self.write_dated([1700000000 + 60 * i for i in range(100)], header="time,ret")
        self.assertNotEqual(run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log"])[0], 2)

    def test_unparseable_auto_date_column_is_skipped_but_explicit_is_an_error(self):
        self.write_dated(["day %d" % i for i in range(100)])
        self.assertNotEqual(run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log"])[0], 2)
        code, _, err = run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log", "--date-col", "date"])
        self.assertEqual(code, 2)
        self.assertIn("is not a date", err)
        self.assertEqual(run_cli(["run", self.csv, "--name", "a", "--ledger", self.led, "--no-log", "--date-col", "nope"])[0], 2)

    def warnings_for(self, rows, header="ret,turnover", extra=()):
        with open(self.csv, "w") as fh:
            fh.write(header + "\n" + "".join(r + "\n" for r in rows))
        _, out, _ = run_cli(["run", self.csv, "--name", "w", "--ledger", self.led, "--no-log", "--format", "json", *extra])
        return json.loads(out)

    def test_constant_returns_warn_and_never_pass(self):
        rep = self.warnings_for(["0.001,0.5"] * 100, extra=["--turnover-col", "turnover"])
        self.assertTrue(any("meaningless" in w for w in rep["warnings"]))
        self.assertEqual(rep["verdict"], "NOT PROVEN")

    def test_zero_turnover_and_huge_returns_warn(self):
        rng = random.Random(10)
        rows = ["%.4f,0" % rng.gauss(0.5, 2.0) for _ in range(100)]
        w = " ".join(self.warnings_for(rows, extra=["--turnover-col", "turnover"])["warnings"])
        self.assertIn("turnover is zero", w)
        self.assertIn("100% or more", w)

    def test_clean_data_has_no_warnings(self):
        write_csv(self.csv, 0.001)
        _, out, _ = run_cli(self.args("c", "--no-log", "--format", "json"))
        self.assertEqual(json.loads(out)["warnings"], [])

    def test_too_short_series_rejected(self):
        write_csv(self.csv, 0.001, n=30)
        code, _, err = run_cli(self.args("a"))
        self.assertEqual(code, 2)
        self.assertIn("at least", err)

    def test_changing_the_split_counts_as_another_trial_and_look(self):
        write_csv(self.csv, 0.001)
        run_cli(self.args("a"))
        _, out, _ = run_cli(self.args("a", "--split", "0.6", "--format", "json"))
        rep = json.loads(out)
        self.assertEqual((rep["trials_tracked"], rep["holdout_looks"]), (2, 2))

    def test_json_is_valid_when_breakeven_is_infinite(self):
        write_csv(self.csv, 0.001, turnover=0.0)
        _, out, _ = run_cli(self.args("a", "--no-log", "--format", "json"))

        def reject(c):
            raise AssertionError(c)
        rep = json.loads(out, parse_constant=reject)
        self.assertTrue(rep["breakeven_never"])
        self.assertIsNone(rep["breakeven_cost_bps"])

    def test_ledger_line_that_is_not_a_trial(self):
        write_csv(self.csv, 0.001)
        for text in ('{"name": "x"}', "[1]", "3"):
            with open(self.led, "w") as fh:
                fh.write(text + "\n")
            for argv in (self.args("a"), ["ledger", "--ledger", self.led]):
                code, _, err = run_cli(argv)
                self.assertEqual(code, 2)
                self.assertIn("not an edgelab trial", err)

    def test_corrupt_ledger_reported(self):
        write_csv(self.csv, 0.001)
        with open(self.led, "w") as fh:
            fh.write("{not json\n")
        code, _, err = run_cli(self.args("a"))
        self.assertEqual(code, 2)
        self.assertIn("not valid JSON", err)

    def test_ledger_command(self):
        write_csv(self.csv, 0.001)
        run_cli(self.args("a"))
        code, out, _ = run_cli(["ledger", "--ledger", self.led])
        self.assertEqual(code, 0)
        self.assertIn("1 trial", out)
        self.assertEqual(run_cli(["ledger", "--ledger", self.led + "x"])[1].strip(), "Ledger %sx is empty." % self.led)

    def test_percent_values_are_divided_by_100(self):
        with open(self.csv, "w") as fh:
            fh.write("ret,turnover\n" + "0.1%,0.5\n" * 100)
        s = core.load(self.csv, "ret", "turnover")
        self.assertAlmostEqual(s["ret"][0], 0.001)
        _, out, _ = run_cli(["run", self.csv, "--name", "p", "--turnover-col", "turnover", "--ledger", self.led, "--no-log", "--format", "json"])
        self.assertAlmostEqual(json.loads(out)["breakeven_cost_bps"], 20.0, places=6)

    def test_negative_turnover_rejected(self):
        with open(self.csv, "w") as fh:
            fh.write("ret,turnover\n" + "0.001,-0.5\n" * 60)
        code, _, err = run_cli(["run", self.csv, "--name", "a", "--turnover-col", "turnover", "--ledger", self.led])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
