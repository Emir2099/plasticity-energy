"""Tests for the device scripts. Run: python3 -I tests/test_device_tools.py"""
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # repository root
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
import devfit  # noqa: E402
import energy_model  # noqa: E402
import make_synthetic_examples as syn  # noqa: E402
import step1_conductance as s1m  # noqa: E402
import step2_pulses as s2m  # noqa: E402
import step3_assemble as s3m  # noqa: E402

RESULTS = os.path.join(ROOT, "examples", "ideal_device_runs.jsonl")


def tmpdir():
    return tempfile.mkdtemp()


def quiet(fn, *a):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fn(*a)
    return code, out.getvalue(), err.getvalue()


def write_pulses_csv(path, rows):
    with open(path, "w") as fh:
        fh.write("direction,v_V,t_s,g_before_S,i_mean_A\n")
        for d, v, t, g, i in rows:
            fh.write(f"{d},{v},{t},{g},{'' if i is None else i}\n")


class TestShapeFit(unittest.TestCase):
    def test_recovers_nu_noiseless(self):
        xs = [k / 50 for k in range(51)]
        for nu in (-4.0, 0.0, 2.5, 6.0):
            got, rmse = devfit.fit_shape(xs, [devfit.shape(x, nu) for x in xs])
            self.assertAlmostEqual(got, nu, delta=0.02, msg=f"nu={nu}")
            self.assertLess(rmse, 1e-3)

    def test_recovers_nu_with_noise(self):
        rng = random.Random(1)
        xs = [k / 50 for k in range(51)]
        got, _ = devfit.fit_shape(xs, [devfit.shape(x, 3.0) + rng.gauss(0, 0.02) for x in xs])
        self.assertAlmostEqual(got, 3.0, delta=0.5)

    def test_shape_endpoints(self):
        for nu in (-3.0, 0.0, 4.0):
            self.assertAlmostEqual(devfit.shape(0.0, nu), 0.0, places=12)
            self.assertAlmostEqual(devfit.shape(1.0, nu), 1.0, places=12)


class TestStep1(unittest.TestCase):
    def setUp(self):
        self.d = tmpdir()
        syn.write_all(self.d)
        self.pot, self.dep = os.path.join(self.d, "potentiation.csv"), os.path.join(self.d, "depression.csv")

    def test_recovers_synthetic_ground_truth(self):
        r = s1m.analyse(self.pot, self.dep, 0.1, 1e-6)
        self.assertAlmostEqual(r["g_max_S"], 1e-4, delta=3e-6)
        self.assertAlmostEqual(r["g_min_S"], 1e-5, delta=3e-7)
        self.assertAlmostEqual(r["gmin_ratio"], 0.1, delta=0.01)
        self.assertAlmostEqual(r["nu_ltp"], 3.0, delta=0.4)
        self.assertAlmostEqual(r["nu_ltd"], 2.0, delta=0.4)
        self.assertEqual((r["pulses_ltp"], r["pulses_ltd"], r["n_states_suggested"]), (64, 64, 65))
        self.assertTrue(0.005 < r["cycle_to_cycle_rel_std"] < 0.02)
        self.assertEqual(r["warnings"], [])

    def test_single_noisy_cycle_still_recovers_the_window(self):
        for seed in (1, 2, 3):
            for path, rising, nu in ((self.pot, True, 3.0), (self.dep, False, 2.0)):
                with open(path, "w") as fh:
                    fh.write("pulse_index,conductance_S\n")
                    for c, p, g in syn.curve_rows(rising, nu, cycles=1, noise=0.03, seed=seed):
                        fh.write(f"{p},{g:.6e}\n")
            r = s1m.analyse(self.pot, self.dep, 0.1, 1e-6)
            self.assertAlmostEqual(r["g_max_S"], 1e-4, delta=5e-6, msg=f"seed {seed}")
            self.assertAlmostEqual(r["g_min_S"], 1e-5, delta=1e-6, msg=f"seed {seed}")
            self.assertAlmostEqual(r["nu_ltp"], 3.0, delta=1.0, msg=f"seed {seed}")

    def test_fit_curve_is_exact_on_noiseless_data(self):
        xs = [k / 40 for k in range(41)]
        for nu in (-3.0, 0.0, 4.0):
            a, b, got, err = devfit.fit_curve(xs, [2e-5 + 8e-5 * devfit.shape(x, nu) for x in xs])
            self.assertAlmostEqual(a, 2e-5, delta=1e-8)
            self.assertAlmostEqual(b, 1e-4, delta=1e-8)
            self.assertAlmostEqual(got, nu, delta=0.02)
            self.assertLess(err, 1e-3)

    def test_potentiation_only_warns(self):
        r = s1m.analyse(self.pot, None, 0.1, 1e-6)
        self.assertIsNone(r["nu_ltd"])
        self.assertTrue(any("no depression" in w for w in r["warnings"]))

    def test_rejects_a_curve_that_falls(self):
        with self.assertRaisesRegex(ValueError, "does not rise"):
            s1m.analyse(self.dep, None, 0.1, 1e-6)  # depression file used as potentiation
        with self.assertRaisesRegex(ValueError, "does not fall"):
            s1m.analyse(self.pot, self.pot, 0.1, 1e-6)

    def test_rejects_too_few_points_and_bad_numbers(self):
        short = os.path.join(self.d, "short.csv")
        with open(short, "w") as fh:
            fh.write("pulse_index,conductance_S\n0,1e-5\n1,2e-5\n2,3e-5\n")
        with self.assertRaisesRegex(ValueError, "at least 8"):
            s1m.analyse(short, None, 0.1, 1e-6)
        bad = os.path.join(self.d, "bad.csv")
        with open(bad, "w") as fh:
            fh.write("pulse_index,conductance_S\n" + "".join(f"{i},1e-5\n" for i in range(8)) + "8,oops\n")
        with self.assertRaisesRegex(ValueError, "line 10"):
            s1m.analyse(bad, None, 0.1, 1e-6)

    def test_missing_column_is_named(self):
        p = os.path.join(self.d, "nocol.csv")
        with open(p, "w") as fh:
            fh.write("pulse,conductance_S\n0,1e-5\n")
        with self.assertRaisesRegex(ValueError, "pulse_index"):
            s1m.analyse(p, None, 0.1, 1e-6)

    def test_cli(self):
        out = os.path.join(self.d, "o.json")
        code, text, _ = quiet(s1m.main, [self.pot, "--depression", self.dep, "--v-read", "0.1", "--t-read", "1e-6", "--out", out])
        self.assertEqual(code, 0)
        self.assertIn("g_max", text)
        with open(out) as fh:
            self.assertAlmostEqual(json.load(fh)["gmin_ratio"], 0.1, delta=0.01)
        code, _, err = quiet(s1m.main, ["/no/such.csv", "--v-read", "0.1", "--t-read", "1e-6"])
        self.assertEqual(code, 2)
        self.assertIn("error", err)
        code, _, err = quiet(s1m.main, [self.pot, "--v-read", "-1", "--t-read", "1e-6"])
        self.assertEqual(code, 2)


class TestStep2(unittest.TestCase):
    def setUp(self):
        self.d = tmpdir()
        self.path = os.path.join(self.d, "pulses.csv")

    def test_recovers_fixed_energy(self):
        write_pulses_csv(self.path, syn.pulse_rows())
        r = s2m.analyse(self.path)
        self.assertAlmostEqual(r["ltp"]["e_fixed_J"], 4e-12, delta=1e-15)
        self.assertAlmostEqual(r["ltd"]["e_fixed_J"], 1e-12, delta=1e-15)
        self.assertEqual((r["ltp"]["v_V"], r["ltd"]["v_V"], r["ltp"]["t_s"]), (1.5, 1.5, 5e-8))  # sign ignored
        self.assertEqual(r["ltp"]["n"], 200)
        self.assertTrue(r["ltp"]["current_measured"])
        self.assertGreater(r["ltp"]["measured_over_joule"], 1.0)
        self.assertEqual(r["warnings"], [])

    def test_negative_residual_is_clipped_with_warning(self):
        write_pulses_csv(self.path, syn.pulse_rows(extra_scale=-0.2))
        r = s2m.analyse(self.path)
        self.assertEqual(r["ltp"]["e_fixed_J"], 0.0)
        self.assertAlmostEqual(r["ltp"]["e_fixed_raw_J"], -8e-13, delta=1e-15)
        self.assertTrue(any("below the Joule" in w for w in r["warnings"]))

    def test_no_current_assumes_joule_heating(self):
        write_pulses_csv(self.path, syn.pulse_rows(with_current=False))
        r = s2m.analyse(self.path)
        self.assertFalse(r["ltp"]["current_measured"])
        self.assertEqual(r["ltp"]["e_fixed_J"], 0.0)
        self.assertIsNone(r["ltp"]["e_mean_measured_J"])
        self.assertTrue(any("no current measured" in w for w in r["warnings"]))

    def test_partial_current_is_rejected(self):
        rows = syn.pulse_rows(count=5)
        rows[0] = rows[0][:4] + (None,)
        write_pulses_csv(self.path, rows)
        with self.assertRaisesRegex(ValueError, "all have i_mean_A or none"):
            s2m.analyse(self.path)

    def test_missing_ltd_needs_the_flag(self):
        write_pulses_csv(self.path, [r for r in syn.pulse_rows(count=10) if r[0] == "ltp"])
        with self.assertRaisesRegex(ValueError, "no ltd rows"):
            s2m.analyse(self.path)
        r = s2m.analyse(self.path, allow_missing_ltd=True)
        self.assertTrue(any("depression assumed identical" in w for w in r["warnings"]))
        self.assertEqual(r["ltd"]["n"], 10)

    def test_bad_direction_names_the_line(self):
        with open(self.path, "w") as fh:
            fh.write("direction,v_V,t_s,g_before_S\nltp,1,1e-8,1e-5\nup,1,1e-8,1e-5\n")
        with self.assertRaisesRegex(ValueError, "line 3"):
            s2m.analyse(self.path)

    def test_cli_exit_codes(self):
        write_pulses_csv(self.path, syn.pulse_rows(count=20))
        self.assertEqual(quiet(s2m.main, [self.path, "--out", os.path.join(self.d, "o.json")])[0], 0)
        self.assertEqual(quiet(s2m.main, ["/no/such.csv"])[0], 2)


S1 = {"v_read_V": 0.1, "t_read_s": 1e-6, "g_max_S": 1e-4, "g_min_S": 1e-5, "gmin_ratio": 0.1, "nu_ltp": 3.0,
      "nu_ltd": 2.0, "pulses_ltp": 64, "pulses_ltd": 64, "n_states_suggested": 65, "warnings": []}
S2 = {"ltp": {"v_V": 1.5, "t_s": 5e-8, "e_fixed_J": 4e-12, "e_mean_measured_J": 7e-11, "e_mean_joule_J": 6e-11},
      "ltd": {"v_V": 1.5, "t_s": 5e-8, "e_fixed_J": 1e-12, "e_mean_measured_J": None, "e_mean_joule_J": 5e-11},
      "warnings": []}
PER = {"input_spike": {"direct_J": 1e-12}, "output_spike": {"direct_J": 1e-11},
       "write_op_overhead": {"cap_F": 1e-14, "volt_V": 1.5}, "rule_eval": {"ops": 4, "j_per_op": 1e-14},
       "static": {"direct_W": 0.0}, "sample_time_s": 0.1}
REC = {"N": 10, "samples": 100, "in_spikes": 1000, "out_spikes": 20, "pulses_ltp": 50, "pulses_ltd": 10,
       "rule_evals": 400, "write_ops": 40, "int_events": 800, "read_g_sum": 4000.0, "write_g_sum_ltp": 20.0,
       "write_g_sum_ltd": 4.0}


class TestStep3(unittest.TestCase):
    def test_term_energy_forms(self):
        self.assertEqual(s3m.term_energy({"direct_J": 2e-12}, "x"), 2e-12)
        self.assertAlmostEqual(s3m.term_energy({"cap_F": 1e-14, "volt_V": 1.5}, "x"), 2.25e-14, delta=1e-26)
        self.assertAlmostEqual(s3m.term_energy({"ops": 4, "j_per_op": 1e-14}, "x", allow_ops=True), 4e-14, delta=1e-26)
        with self.assertRaisesRegex(ValueError, "only for rule_eval"):
            s3m.term_energy({"ops": 4, "j_per_op": 1e-14}, "input_spike")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            s3m.term_energy({"direct_J": 1e-12, "cap_F": 1e-14, "volt_V": 1.0}, "x")
        with self.assertRaisesRegex(ValueError, "expected a number"):
            s3m.term_energy({"direct_J": None}, "x")
        with self.assertRaisesRegex(ValueError, ">= 0"):
            s3m.term_energy({"direct_J": -1.0}, "x")
        self.assertEqual(s3m.term_energy({"_comment": "hi", "direct_J": 3e-12}, "x"), 3e-12)

    def test_static_power_forms(self):
        self.assertEqual(s3m.static_power({"direct_W": 2e-6}), 2e-6)
        self.assertAlmostEqual(s3m.static_power({"current_A": 1e-6, "volt_V": 1.5}), 1.5e-6, delta=1e-18)
        with self.assertRaises(ValueError):
            s3m.static_power({"direct_W": 1.0, "volt_V": 1.0})

    def test_assembled_device_prices_a_record_by_hand(self):
        dev = s3m.build_device(S1, S2, PER, "t", "conductance")
        c = energy_model.components(REC, dev)
        self.assertAlmostEqual(c["read"], 0.1 ** 2 * 1e-6 * 1e-4 * 4000.0, delta=1e-20)              # 4e-9
        self.assertAlmostEqual(c["write_ltp"], 4e-12 * 50 + 1.5 ** 2 * 5e-8 * 1e-4 * 20.0, delta=1e-20)  # 4.25e-10
        self.assertAlmostEqual(c["write_ltd"], 1e-12 * 10 + 1.5 ** 2 * 5e-8 * 1e-4 * 4.0, delta=1e-20)   # 5.5e-11
        self.assertAlmostEqual(c["write_ops"], 1e-14 * 1.5 ** 2 * 40, delta=1e-24)
        self.assertAlmostEqual(c["input_spikes"], 1e-9, delta=1e-21)
        self.assertAlmostEqual(c["output_spikes"], 2e-10, delta=1e-22)
        self.assertAlmostEqual(c["rule_eval"], 4e-14 * 400, delta=1e-24)
        self.assertEqual(c["static"], 0.0)

    def test_constant_write_model_uses_measured_mean_else_joule_mean(self):
        dev = s3m.build_device(S1, S2, PER, "t", "constant")
        self.assertEqual(dev["write"]["ltp"], {"model": "constant", "e_fixed_J": 7e-11})
        self.assertEqual(dev["write"]["ltd"], {"model": "constant", "e_fixed_J": 5e-11})

    def test_errors(self):
        bad = dict(PER)
        bad.pop("static")
        with self.assertRaisesRegex(ValueError, "missing"):
            s3m.build_device(S1, S2, bad, "t", "conductance")
        with self.assertRaisesRegex(ValueError, "write model"):
            s3m.build_device(S1, S2, PER, "t", "fancy")
        nulls = dict(PER, input_spike={"direct_J": None})
        with self.assertRaisesRegex(ValueError, "expected a number"):
            s3m.build_device(S1, S2, nulls, "t", "conductance")

    def test_sanity_report_flags_a_lut_mismatch(self):
        dev = s3m.build_device(S1, S2, PER, "t", "conductance")
        lines, warn = s3m.sanity_report(dev, S1)
        self.assertEqual(len(warn), 1)
        self.assertIn("preliminary", warn[0])
        ok = dict(S1, gmin_ratio=0.02, nu_ltp=0.0, nu_ltd=0.0, pulses_ltp=31, pulses_ltd=31, n_states_suggested=32)
        dev_ok = s3m.build_device(ok, S2, PER, "t", "conductance")
        self.assertEqual(s3m.sanity_report(dev_ok, ok)[1], [])
        self.assertTrue(any("LTP/read" in l for l in lines))

    def test_device_file_carries_the_table_and_the_warning_names_every_difference(self):
        dev = s3m.build_device(S1, S2, PER, "t", "conductance")
        self.assertEqual(dev["table"], {"gmin_ratio": 0.1, "nu_ltp": 3.0, "nu_ltd": 2.0, "pulses_ltp": 64, "pulses_ltd": 64})
        warn = s3m.sanity_report(dev, S1)[1][0]
        for k in ("g_min", "nu_ltp", "nu_ltd", "pulses_ltp"):
            self.assertIn(k, warn)
        only_ltd = dict(S1, gmin_ratio=0.02, nu_ltp=0.0, nu_ltd=2.0, pulses_ltp=31, pulses_ltd=31, n_states_suggested=32)
        w = s3m.sanity_report(s3m.build_device(only_ltd, S2, PER, "t", "conductance"), only_ltd)[1]
        self.assertEqual(len(w), 1)  # the old check looked only at nu_ltp and would have stayed silent here
        self.assertIn("nu_ltd", w[0])

    def test_no_depression_sweep_gives_a_null_table_entry_that_the_energy_script_accepts(self):
        s1 = dict(S1, nu_ltd=None, pulses_ltd=None)
        dev = s3m.build_device(s1, S2, PER, "t", "conductance")
        self.assertIsNone(dev["table"]["nu_ltd"])
        self.assertTrue(energy_model.load_device(dev)["table"]["ltd_assumed"])

    def test_whole_chain_through_files(self):
        d = tmpdir()
        syn.write_all(d)
        j = lambda n: os.path.join(d, n)  # noqa: E731
        self.assertEqual(quiet(s1m.main, [j("potentiation.csv"), "--depression", j("depression.csv"), "--v-read", "0.1",
                                          "--t-read", "1e-6", "--out", j("s1.json")])[0], 0)
        self.assertEqual(quiet(s2m.main, [j("pulses.csv"), "--out", j("s2.json")])[0], 0)
        code, text, _ = quiet(s3m.main, [j("s1.json"), j("s2.json"), j("peripheral_example_SYNTHETIC.json"), "--out",
                                         j("dev.json"), "--name", "synthetic"])
        self.assertEqual(code, 0)
        self.assertIn("preliminary", text)  # synthetic device has g_min 10% and nu 3
        with open(j("dev.json")) as fh:
            dev = energy_model.load_device(json.load(fh))
        self.assertAlmostEqual(dev["write"]["ltp"]["e_fixed_J"], 4e-12, delta=1e-15)
        self.assertAlmostEqual(dev["read"]["g_max_S"], 1e-4, delta=3e-6)

    def test_cli_reports_unfilled_template(self):
        d = tmpdir()
        syn.write_all(d)
        j = lambda n: os.path.join(d, n)  # noqa: E731
        quiet(s1m.main, [j("potentiation.csv"), "--v-read", "0.1", "--t-read", "1e-6", "--out", j("s1.json")])
        quiet(s2m.main, [j("pulses.csv"), "--out", j("s2.json")])
        code, _, err = quiet(s3m.main, [j("s1.json"), j("s2.json"), os.path.join(ROOT, "examples", "peripheral_template.json")])
        self.assertEqual(code, 2)
        self.assertIn("expected a number", err)

    @unittest.skipUnless(os.path.exists(RESULTS), "examples/ideal_device_runs.jsonl is missing")
    def test_assembled_device_runs_in_the_energy_script(self):
        d = tmpdir()
        syn.write_all(d)
        j = lambda n: os.path.join(d, n)  # noqa: E731
        quiet(s1m.main, [j("potentiation.csv"), "--depression", j("depression.csv"), "--v-read", "0.1", "--t-read", "1e-6", "--out", j("s1.json")])
        quiet(s2m.main, [j("pulses.csv"), "--out", j("s2.json")])
        quiet(s3m.main, [j("s1.json"), j("s2.json"), j("peripheral_example_SYNTHETIC.json"), "--out", j("dev.json")])
        code, text, _ = quiet(energy_model.main, [RESULTS, j("dev.json"), "--targets", "0.6,0.7"])
        self.assertEqual(code, 0)
        self.assertIn("postwin", text)


class TestRunAsTheUserWillRunIt(unittest.TestCase):
    """Subprocess runs with python -I from a different directory, as a user will run them."""

    def run_script(self, cwd, script, *args):
        return subprocess.run([sys.executable, "-I", os.path.join(SRC, script), *args], cwd=cwd,
                              capture_output=True, text=True)

    def test_help_works_for_every_script(self):
        d = tmpdir()
        for script in ("step1_conductance.py", "step2_pulses.py", "step3_assemble.py", "energy_model.py"):
            r = self.run_script(d, script, "--help")
            self.assertEqual(r.returncode, 0, (script, r.stderr))

    def test_full_chain_in_isolated_mode(self):
        d = tmpdir()
        syn.write_all(d)
        r = self.run_script(d, "step1_conductance.py", "potentiation.csv", "--depression", "depression.csv",
                            "--v-read", "0.1", "--t-read", "1e-6", "--out", "step1_out.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self.run_script(d, "step2_pulses.py", "pulses.csv", "--out", "step2_out.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self.run_script(d, "step3_assemble.py", "step1_out.json", "step2_out.json",
                            "peripheral_example_SYNTHETIC.json", "--out", "my_device.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.exists(os.path.join(d, "my_device.json")))
        if os.path.exists(RESULTS):
            r = self.run_script(d, "energy_model.py", RESULTS, "my_device.json", "--targets", "0.7")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("postwin", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
