"""Tests for energy_model.py. Run: python3 -I tests/test_energy_model.py"""
import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import energy_model as em  # noqa: E402

DEVICE = {
    "name": "test device",
    "read": {"model": "constant", "e_per_synapse_read_J": 1e-15},
    "write": {"e_per_write_op_J": 5e-13,
              "ltp": {"model": "constant", "e_fixed_J": 2e-12},
              "ltd": {"model": "conductance", "e_fixed_J": 1e-13, "v_V": 1.0, "t_s": 1e-8, "g_max_S": 1e-4}},
    "e_input_spike_J": 1e-12, "e_output_spike_J": 1e-11, "e_rule_eval_J": 1e-13,
    "p_static_W": 1e-9, "sample_time_s": 0.1,
}


def rec(rule="postwin", seed=1, samples=100, acc=0.3, k=1.0, ep=0.01, ratio=0.0, eh=0.0):
    """Checkpoint at 100 samples with counters scaled by k * samples / 100."""
    f = k * samples / 100.0
    return {"rule": rule, "seed": seed, "N": 10, "n_states": 32, "lut": "linear", "ep": ep, "em_ratio": ratio,
            "eh": eh, "samples": samples, "acc": acc, "in_spikes": 1000 * f, "out_spikes": 20 * f,
            "pulses_ltp": 50 * f, "pulses_ltd": 10 * f, "rule_evals": 400 * f, "write_ops": 40 * f,
            "int_events": 800 * f, "read_g_sum": 4000.0 * f, "write_g_sum_ltp": 20.0 * f, "write_g_sum_ltd": 4.0 * f}


def write_jsonl(recs):
    fh = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    for r in recs:
        fh.write(json.dumps(r) + "\n")
    fh.close()
    return fh.name


def two_seed_config(**kw):
    k = kw.pop("k", 1.0)
    out = []
    for seed, a1, a2 in ((1, 0.30, 0.60), (2, 0.20, 0.60)):
        out.append(rec(seed=seed, samples=100, acc=a1, k=k, **kw))
        out.append(rec(seed=seed, samples=200, acc=a2, k=k, **kw))
    return out


class TestComponents(unittest.TestCase):
    def test_hand_computed_components(self):
        dev = em.load_device(DEVICE)
        c = em.components(rec(), dev)
        self.assertAlmostEqual(c["read"], 8e-12, delta=1e-24)          # 1e-15 * 800 events * N=10
        self.assertAlmostEqual(c["write_ltp"], 1e-10, delta=1e-22)     # 2e-12 * 50
        self.assertAlmostEqual(c["write_ltd"], 5e-12, delta=1e-24)     # 1e-13*10 + 1^2*1e-8*1e-4*4
        self.assertAlmostEqual(c["write_ops"], 2e-11, delta=1e-23)     # 5e-13 * 40
        self.assertAlmostEqual(c["input_spikes"], 1e-9, delta=1e-21)
        self.assertAlmostEqual(c["output_spikes"], 2e-10, delta=1e-22)
        self.assertAlmostEqual(c["rule_eval"], 4e-11, delta=1e-23)
        self.assertAlmostEqual(c["static"], 1e-8, delta=1e-20)         # 1e-9 W * 0.1 s * 100 samples
        self.assertAlmostEqual(sum(c.values()), 1.1373e-8, delta=1e-20)

    def test_amplitude_weighted_sum_replaces_the_plain_sum_when_present(self):
        dev = em.load_device(DEVICE)
        r = rec()
        r["write_ag_sum_ltp"], r["write_ag_sum_ltd"] = 20.0, 1.0
        c = em.components(r, dev)
        self.assertAlmostEqual(c["write_ltp"], 1e-10, delta=1e-22)                  # LTP side has no conductance term
        self.assertAlmostEqual(c["write_ltd"], 1e-12 + 1e-12, delta=1e-24)          # 1e-13 * 10 + 1^2 * 1e-8 * 1e-4 * 1
        self.assertAlmostEqual(em.components(rec(), dev)["write_ltd"], 5e-12, delta=1e-24)  # no counter: the plain sum, as before

    def test_subthreshold_pulses_are_charged_only_on_request(self):
        dev = em.load_device(DEVICE)
        r = rec()
        r["write_ag_sum_ltp"], r["write_ag_sum_ltd"] = 20.0, 1.0
        r["write_sub_g_sum_ltp"], r["write_sub_g_sum_ltd"] = 5.0, 2.0
        self.assertAlmostEqual(em.components(r, dev)["write_ltd"], 2e-12, delta=1e-24)
        self.assertAlmostEqual(em.components(r, dev, subthreshold=True)["write_ltd"], 2e-12 + 2e-12, delta=1e-24)
        self.assertAlmostEqual(em.components(rec(), dev, subthreshold=True)["write_ltd"], 5e-12, delta=1e-24)  # no counter: nothing added

    def test_subthreshold_flag_reaches_evaluate(self):
        dev = em.load_device(DEVICE)
        recs = []
        for r in two_seed_config():
            r = dict(r)
            r["write_ag_sum_ltd"], r["write_sub_g_sum_ltd"] = r["write_g_sum_ltd"], 400.0
            r["write_ag_sum_ltp"], r["write_sub_g_sum_ltp"] = r["write_g_sum_ltp"], 0.0
            recs.append(r)
        runs = em.load_runs(write_jsonl(recs))
        a = em.evaluate(runs, dev, [0.45])[0]["total"]
        b = em.evaluate(runs, dev, [0.45], subthreshold=True)[0]["total"]
        self.assertGreater(b, a)

    def test_conductance_read_model(self):
        d = copy.deepcopy(DEVICE)
        d["read"] = {"model": "conductance", "v_read_V": 0.2, "t_read_s": 1e-8, "g_max_S": 1e-4}
        c = em.components(rec(), em.load_device(d))
        self.assertAlmostEqual(c["read"], 0.04 * 1e-8 * 1e-4 * 4000.0, delta=1e-24)

    def test_unit_device_recovers_counts(self):
        d = {"read": {"model": "constant", "e_per_synapse_read_J": 1.0},
             "write": {"ltp": {"model": "constant", "e_fixed_J": 0.0}, "ltd": {"model": "constant", "e_fixed_J": 0.0}}}
        c = em.components(rec(), em.load_device(d))
        self.assertEqual(sum(c.values()), 800 * 10)


class TestMatchedAccuracy(unittest.TestCase):
    def setUp(self):
        self.dev = em.load_device(DEVICE)

    def test_interpolation_between_checkpoints(self):
        s = [rec(samples=100, acc=0.30), rec(samples=200, acc=0.60)]
        r = em.reach(s, 0.45, self.dev)
        self.assertAlmostEqual(sum(r[k] for k in em.COMPONENTS), 1.5 * 1.1373e-8, delta=1e-19)
        self.assertAlmostEqual(r["samples"], 150.0)

    def test_first_checkpoint_interpolates_from_chance_origin(self):
        s = [rec(samples=100, acc=0.30), rec(samples=200, acc=0.60)]
        r = em.reach(s, 0.20, self.dev)  # fraction (0.20-0.10)/(0.30-0.10) = 0.5 of the first checkpoint
        self.assertAlmostEqual(sum(r[k] for k in em.COMPONENTS), 0.5 * 1.1373e-8, delta=1e-19)

    def test_exact_hit_and_unreached(self):
        s = [rec(samples=100, acc=0.30), rec(samples=200, acc=0.60)]
        r = em.reach(s, 0.60, self.dev)
        self.assertAlmostEqual(sum(r[k] for k in em.COMPONENTS), 2 * 1.1373e-8, delta=1e-19)
        self.assertIsNone(em.reach(s, 0.61, self.dev))

    def test_target_at_or_below_chance_is_rejected(self):
        with self.assertRaises(ValueError):
            em.reach([rec()], 0.10, self.dev)

    def test_seed_mean_and_all_seeds_must_reach(self):
        path = write_jsonl(two_seed_config())
        runs = em.load_runs(path)
        rows = em.evaluate(runs, self.dev, [0.45, 0.70])
        self.assertEqual([r["target"] for r in rows], [0.45])  # 0.70 not reached by either seed
        # seed 1 fraction 0.5 -> 1.5x cp1, seed 2 fraction 0.625 -> 1.625x cp1, mean 1.5625x
        self.assertAlmostEqual(rows[0]["total"], 1.5625 * 1.1373e-8, delta=1e-19)
        self.assertAlmostEqual(rows[0]["samples"], 156.25)

    def test_one_seed_failing_excludes_the_config(self):
        recs = two_seed_config()
        recs[2]["acc"] = 0.5  # seed 2 now peaks at 0.5 (checkpoint 2 set below)
        recs[3]["acc"] = 0.5
        rows = em.evaluate(em.load_runs(write_jsonl(recs)), self.dev, [0.55])
        self.assertEqual(rows, [])

    def test_min_seeds_filter(self):
        recs = [r for r in two_seed_config() if r["seed"] == 1]
        runs = em.load_runs(write_jsonl(recs))
        self.assertEqual(em.evaluate(runs, self.dev, [0.45]), [])
        self.assertEqual(len(em.evaluate(runs, self.dev, [0.45], min_seeds=1)), 1)

    def test_best_row_is_cheapest_configuration_per_rule(self):
        recs = two_seed_config(ep=0.01, k=1.0) + two_seed_config(ep=0.02, k=0.5) + two_seed_config(rule="oja", k=0.1)
        rows = em.evaluate(em.load_runs(write_jsonl(recs)), self.dev, [0.45])
        best = em.best_rows(rows)
        self.assertEqual(best[("postwin", 0.45)]["config"][4], 0.02)
        # counters scale with k but the static term depends only on samples: cp1 = 1e-8 + 1.373e-9 * k
        self.assertAlmostEqual(best[("postwin", 0.45)]["total"], 1.5625 * (1e-8 + 1.373e-9 * 0.5), delta=1e-19)
        self.assertIn(("oja", 0.45), best)


class TestValidationAndFiles(unittest.TestCase):
    def mutate(self, fn):
        d = copy.deepcopy(DEVICE)
        fn(d)
        return d

    def test_valid_device_loads(self):
        em.load_device(DEVICE)

    def test_null_required_value_is_an_error(self):
        d = self.mutate(lambda d: d["read"].update(e_per_synapse_read_J=None))
        with self.assertRaisesRegex(ValueError, "null"):
            em.load_device(d)

    def test_null_optional_value_is_an_error(self):
        d = self.mutate(lambda d: d.update(e_rule_eval_J=None))
        with self.assertRaisesRegex(ValueError, "null"):
            em.load_device(d)

    def test_missing_optional_defaults_to_zero(self):
        d = self.mutate(lambda d: d.pop("e_rule_eval_J"))
        self.assertEqual(em.load_device(d)["e_rule_eval_J"], 0.0)

    def test_unknown_key_negative_value_and_bad_model(self):
        with self.assertRaisesRegex(ValueError, "unknown key"):
            em.load_device(self.mutate(lambda d: d.update(e_input_spike=1e-12)))
        with self.assertRaisesRegex(ValueError, ">= 0"):
            em.load_device(self.mutate(lambda d: d.update(e_output_spike_J=-1.0)))
        with self.assertRaisesRegex(ValueError, "model"):
            em.load_device(self.mutate(lambda d: d["read"].update(model="fancy")))
        with self.assertRaisesRegex(ValueError, "number"):
            em.load_device(self.mutate(lambda d: d.update(e_input_spike_J="1e-12")))

    def test_comment_keys_are_ignored(self):
        d = self.mutate(lambda d: d.update(_comment="hello"))
        em.load_device(d)

    def test_old_format_results_are_rejected(self):
        r = rec()
        r.pop("read_g_sum")
        with self.assertRaisesRegex(ValueError, "read_g_sum"):
            em.load_runs(write_jsonl([r]))

    def test_duplicate_checkpoints_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            em.load_runs(write_jsonl([rec(), rec()]))

    def test_cli_subthreshold_flag_charges_the_extra_pulses(self):
        recs = []
        for r in two_seed_config():
            r = dict(r)
            r["write_ag_sum_ltd"], r["write_sub_g_sum_ltd"] = r["write_g_sum_ltd"], 4000.0
            r["write_ag_sum_ltp"], r["write_sub_g_sum_ltp"] = r["write_g_sum_ltp"], 0.0
            recs.append(r)
        res = write_jsonl(recs)
        dev = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(DEVICE, dev)
        dev.close()
        out = {}
        for flag in ([], ["--subthreshold"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(em.main([res, dev.name, "--targets", "0.45"] + flag), 0)
            out[bool(flag)] = buf.getvalue()
        self.assertNotIn("Sub-threshold", out[False])
        self.assertIn("Sub-threshold", out[True])
        line = lambda t: [l for l in t.splitlines() if l.startswith("postwin")][0]
        self.assertNotEqual(line(out[False]), line(out[True]))

    def test_accuracy_field_selects_validation_or_test_accuracy(self):
        recs = []
        for r in two_seed_config():
            r = dict(r)
            r["acc_val"] = r["acc"] + 0.25  # the validation score runs ahead of the test score
            recs.append(r)
        runs = em.load_runs(write_jsonl(recs))
        dev = em.load_device(DEVICE)
        test = em.evaluate(runs, dev, [0.45], 2, False, "acc")[0]
        val = em.evaluate(runs, dev, [0.45], 2, False, "acc_val")[0]
        self.assertGreater(test["samples"], val["samples"])  # the validation curve reaches 0.45 earlier
        self.assertEqual(em.evaluate(runs, dev, [0.45], 2)[0]["samples"], test["samples"])  # default is the test accuracy
        res = write_jsonl(recs)
        dev_file = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(DEVICE, dev_file)
        dev_file.close()
        out = {}
        for name, extra in (("val", ["--acc-field", "acc_val"]), ("test", [])):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(em.main([res, dev_file.name, "--targets", "0.45"] + extra), 0)
            out[name] = buf.getvalue()
        self.assertIn("validation accuracy", out["val"])
        self.assertIn("test accuracy", out["test"])
        row = lambda s: [l for l in s.splitlines() if l.startswith("postwin")][0]
        self.assertNotEqual(row(out["val"]), row(out["test"]))  # the field reaches the pricing, not only the header

    def test_unmeasured_accuracy_is_an_error_not_a_zero(self):
        s = [dict(rec(samples=100, acc=0.30), acc=None, acc_val=0.4), dict(rec(samples=200, acc=0.60), acc=None, acc_val=0.7)]
        dev = em.load_device(DEVICE)
        with self.assertRaisesRegex(ValueError, "acc was not measured|no acc"):
            em.reach(s, 0.45, dev)
        self.assertIsNotNone(em.reach(s, 0.45, dev, field="acc_val"))

    def test_vdsp_configurations_are_told_apart_by_their_variant(self):
        a = [dict(r, rule="vdsp", variant="P_VTH8", ep=0.0) for r in two_seed_config(ratio=0.0)]
        b = [dict(r, rule="vdsp", variant="P_VTH16", ep=0.0) for r in two_seed_config(ratio=0.0, k=0.5)]
        res = write_jsonl(a + b)
        dev = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(DEVICE, dev)
        dev.close()
        out_csv = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(em.main([res, dev.name, "--targets", "0.45", "--csv", out_csv]), 0)
        self.assertIn("N=10 P_VTH16", buf.getvalue())   # the cheaper variant wins and is named
        self.assertNotIn("rate=", buf.getvalue().split("vdsp")[1].splitlines()[0])
        import csv
        with open(out_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(sorted(r["variant"] for r in rows), ["P_VTH16", "P_VTH8"])
        self.assertEqual(len(em.load_runs(res)), 2)

    def test_cli_end_to_end_with_csv(self):
        res = write_jsonl(two_seed_config(ep=0.01) + two_seed_config(ep=0.02, k=0.5))
        dev = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(DEVICE, dev)
        dev.close()
        out_csv = tempfile.NamedTemporaryFile(suffix=".csv", delete=False).name
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = em.main([res, dev.name, "--targets", "0.45,0.9", "--csv", out_csv])
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("rate=0.02", text)       # cheaper configuration wins
        self.assertIn("not reached", text)     # 0.9 is never reached
        import csv
        with open(out_csv, newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 2)         # 2 configurations at 0.45
        self.assertEqual(sum(r["is_best_for_rule"] == "1" for r in rows), 1)
        self.assertEqual({r["sim_table"] for r in rows}, {"legacy"})
        self.assertEqual(list(rows[0])[:4], ["rule", "N", "n_states", "lut"])  # column order is part of the interface

    def test_cli_reports_bad_device_without_traceback(self):
        res = write_jsonl(two_seed_config())
        bad = copy.deepcopy(DEVICE)
        bad["read"]["e_per_synapse_read_J"] = None
        dev = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(bad, dev)
        dev.close()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = em.main([res, dev.name])
        self.assertEqual(code, 2)
        self.assertIn("null", err.getvalue())
        self.assertEqual(em.main([res, "/no/such/file.json"]), 2)


def curve_rec(tag="curve_x", gmin=0.1, nu_p=3.0, nu_d=2.0, n_p=64, n_d=64, **kw):
    r = rec(**kw)
    r.update(lut="device", n_states=65, dev_tag=tag, dev_kind="curve", dev_gmin=gmin, dev_nu_ltp=nu_p,
             dev_nu_ltd=nu_d, dev_np_ltp=n_p, dev_np_ltd=n_d)
    return r


TABLE = {"gmin_ratio": 0.1, "nu_ltp": 3.0, "nu_ltd": 2.0, "pulses_ltp": 64, "pulses_ltd": 64}


def run_cli(results, device):
    dev = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(device, dev)
    dev.close()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = em.main([results, dev.name, "--targets", "0.45"])
    return code, buf.getvalue()


class TestDeviceTable(unittest.TestCase):
    def test_table_section_is_validated(self):
        d = dict(copy.deepcopy(DEVICE), table=dict(TABLE))
        t = em.load_device(d)["table"]
        self.assertEqual((t["gmin_ratio"], t["nu_ltd"], t["ltd_assumed"]), (0.1, 2.0, False))
        self.assertIsNone(em.load_device(DEVICE)["table"])  # optional
        d["table"] = dict(TABLE, nu_ltd=None, pulses_ltd=None)  # no depression sweep: mirrors potentiation
        t = em.load_device(d)["table"]
        self.assertEqual((t["nu_ltd"], t["pulses_ltd"], t["ltd_assumed"]), (3.0, 64.0, True))
        for bad in (dict(TABLE, gmin_ratio=1.5), dict(TABLE, nu_ltp="x"), dict(TABLE, pulses_ltp=1),
                    {k: v for k, v in TABLE.items() if k != "gmin_ratio"}, dict(TABLE, extra=1),
                    dict(TABLE, nu_ltp=float("nan"))):
            with self.assertRaises(ValueError, msg=bad):
                em.load_device(dict(copy.deepcopy(DEVICE), table=bad))

    def test_legacy_records_are_read_as_the_ideal_32_state_device(self):
        t = em.record_table(rec())
        self.assertEqual((t["kind"], t["gmin_ratio"], t["nu_ltp"], t["pulses_ltp"]), ("linear", 0.02, 0.0, 31))
        self.assertIsNone(em.record_table(dict(rec(), lut="nonlinear")))

    def test_mismatch_lists_each_difference_and_tolerates_small_ones(self):
        dev = em.load_device(dict(copy.deepcopy(DEVICE), table=dict(TABLE)))["table"]
        same = em.record_table(curve_rec())
        self.assertEqual(em.table_mismatch(dev, same), [])
        near = em.record_table(curve_rec(gmin=0.105, nu_p=3.2, nu_d=1.8, n_p=66, n_d=60))
        self.assertEqual(em.table_mismatch(dev, near), [])
        far = em.table_mismatch(dev, em.record_table(rec()))
        joined = " | ".join(far)
        for k in ("g_min", "nu_ltp", "nu_ltd", "pulses_ltp", "pulses_ltd"):
            self.assertIn(k, joined)
        only_ltd = em.table_mismatch(dev, em.record_table(curve_rec(nu_d=0.5)))
        self.assertEqual(len(only_ltd), 1)
        self.assertIn("nu_ltd", only_ltd[0])
        legacy_nl = em.record_table(dict(curve_rec(), dev_kind="legacy-nonlinear"))
        self.assertTrue(em.table_mismatch(dev, legacy_nl))
        self.assertTrue(em.table_mismatch(dev, None))

    def test_cli_flags_a_mismatched_table_as_preliminary(self):
        code, text = run_cli(write_jsonl(two_seed_config()), dict(copy.deepcopy(DEVICE), table=dict(TABLE)))
        self.assertEqual(code, 0)
        self.assertIn("PRELIMINARY", text)
        self.assertIn("ideal linear device", text)
        self.assertIn("differences:", text)

    def test_cli_is_quiet_when_the_table_matches(self):
        res = write_jsonl([curve_rec(seed=s, samples=n, acc=a) for s, a1, a2 in ((1, .3, .6), (2, .2, .6))
                           for n, a in ((100, a1), (200, a2))])
        code, text = run_cli(res, dict(copy.deepcopy(DEVICE), table=dict(TABLE)))
        self.assertEqual(code, 0)
        self.assertNotIn("PRELIMINARY", text)
        self.assertIn("matches your device", text)

    def test_cli_notes_a_device_file_without_a_table(self):
        code, text = run_cli(write_jsonl(two_seed_config()), DEVICE)
        self.assertEqual(code, 0)
        self.assertIn("no 'table' section", text)
        self.assertNotIn("PRELIMINARY", text)

    def test_configs_from_different_tables_are_not_mixed(self):
        a = two_seed_config(ep=0.01)
        b = [curve_rec(seed=s, samples=n, acc=ac, ep=0.01, k=0.5) for s, a1, a2 in ((1, .3, .6), (2, .2, .6))
             for n, ac in ((100, a1), (200, a2))]
        rows = em.evaluate(em.load_runs(write_jsonl(a + b)), em.load_device(DEVICE), [0.45])
        self.assertEqual(len(rows), 2)  # same rule and rates, different tables: two configurations


WINDOW_TABLE = {"kind": "window", "tag": "window_TiO2_sf1.05", "gmin_ratio": 0.1333, "pulses_ltp": 64, "pulses_ltd": 49}


def window_rec(tag="window_TiO2_sf1.05", **kw):
    r = rec(**kw)
    r.update(lut="device", n_states=50, dev_tag=tag, dev_kind="window", dev_gmin=0.1333, dev_nu_ltp=None,
             dev_nu_ltd=None, dev_np_ltp=64.0, dev_np_ltd=49.0)
    return r


class TestWindowTable(unittest.TestCase):
    def test_window_table_section_is_validated(self):
        t = em.load_device(dict(copy.deepcopy(DEVICE), table=dict(WINDOW_TABLE)))["table"]
        self.assertEqual((t["kind"], t["tag"], t["pulses_ltd"]), ("window", "window_TiO2_sf1.05", 49.0))
        for bad in (dict(WINDOW_TABLE, tag=""), dict(WINDOW_TABLE, tag=3), dict(WINDOW_TABLE, gmin_ratio=-1),
                    dict(WINDOW_TABLE, pulses_ltp=None), dict(WINDOW_TABLE, kind="other"), dict(WINDOW_TABLE, extra=1)):
            with self.assertRaises(ValueError, msg=bad):
                em.load_device(dict(copy.deepcopy(DEVICE), table=bad))

    def test_window_tables_match_only_on_the_same_tag(self):
        dev = em.load_device(dict(copy.deepcopy(DEVICE), table=dict(WINDOW_TABLE)))["table"]
        self.assertEqual(em.table_mismatch(dev, em.record_table(window_rec())), [])
        other = em.table_mismatch(dev, em.record_table(window_rec(tag="window_HZO_sf1.05")))
        self.assertEqual(len(other), 1)
        self.assertIn("window_HZO", other[0])
        self.assertTrue(em.table_mismatch(dev, em.record_table(rec())))          # ideal linear results vs a window device
        curve_dev = em.load_device(dict(copy.deepcopy(DEVICE), table=dict(TABLE)))["table"]
        self.assertTrue(em.table_mismatch(curve_dev, em.record_table(window_rec())))  # window results vs a curve device

    def test_cli_is_quiet_for_a_window_device_with_matching_results(self):
        res = write_jsonl([window_rec(seed=s, samples=n, acc=a) for s, a1, a2 in ((1, .3, .6), (2, .2, .6))
                           for n, a in ((100, a1), (200, a2))])
        code, text = run_cli(res, dict(copy.deepcopy(DEVICE), table=dict(WINDOW_TABLE)))
        self.assertEqual(code, 0)
        self.assertNotIn("PRELIMINARY", text)
        self.assertIn("window-model device window_TiO2_sf1.05", text)
        code, text = run_cli(write_jsonl(two_seed_config()), dict(copy.deepcopy(DEVICE), table=dict(WINDOW_TABLE)))
        self.assertIn("PRELIMINARY", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
