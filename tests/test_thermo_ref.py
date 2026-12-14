"""Tests for thermo_ref.py. Run: python3 -I tests/test_thermo_ref.py   (no data needed)"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import energy_model as em  # noqa: E402
import thermo_ref as tr  # noqa: E402

DEVICE = {
    "name": "test device",
    "read": {"model": "constant", "e_per_synapse_read_J": 1e-15},
    "write": {"e_per_write_op_J": 5e-13,
              "ltp": {"model": "constant", "e_fixed_J": 2e-12},
              "ltd": {"model": "conductance", "e_fixed_J": 1e-13, "v_V": 1.0, "t_s": 1e-8, "g_max_S": 1e-4}},
    "e_input_spike_J": 1e-12, "e_output_spike_J": 1e-11, "e_rule_eval_J": 1e-13,
    "p_static_W": 1e-9, "sample_time_s": 0.1,
}
# every component priced at exactly one unit per counted event: the interpolated "energy" is then the interpolated count
COUNTING = {
    "name": "counting device",
    "read": {"model": "constant", "e_per_synapse_read_J": 1.0},
    "write": {"e_per_write_op_J": 1.0, "ltp": {"model": "constant", "e_fixed_J": 1.0}, "ltd": {"model": "constant", "e_fixed_J": 1.0}},
}


def rec(seed=1, samples=100, acc=0.3, acc_val=None, ep=0.01, k=1.0, n=10, n_states=32):
    f = k * samples / 100.0
    r = {"rule": "postwin", "seed": seed, "N": n, "n_states": n_states, "lut": "linear", "ep": ep, "em_ratio": 0.0, "eh": 0.0,
         "samples": samples, "acc": acc, "in_spikes": 1000 * f, "out_spikes": 20 * f, "pulses_ltp": 50 * f, "pulses_ltd": 10 * f,
         "steps_ltp": 45 * f, "steps_ltd": 9 * f, "rule_evals": 400 * f, "write_ops": 40 * f, "int_events": 800 * f,
         "read_g_sum": 4000.0 * f, "write_g_sum_ltp": 20.0 * f, "write_g_sum_ltd": 4.0 * f}
    if acc_val is not None:
        r["acc_val"] = acc_val
    return r


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write_runs(self, recs):
        p = self.path("runs.jsonl")
        with open(p, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        return p

    def write_dev(self, obj=DEVICE):
        p = self.path("dev.json")
        with open(p, "w") as fh:
            json.dump(obj, fh)
        return p


class TestScale(Base):
    def test_landauer_value(self):
        self.assertAlmostEqual(tr.e_bit(300.0, 0.5), 1.380649e-23 * 300 * math.log(2), delta=1e-30)
        self.assertAlmostEqual(tr.e_bit(300.0, 0.5) / 2.8710e-21, 1.0, delta=1e-3)  # kT ln 2 at 300 K, 2.871e-21 J
        self.assertAlmostEqual(tr.e_bit(300.0, 1e-3) / tr.e_bit(300.0, 0.5), math.log(1000) / math.log(2), places=9)
        self.assertAlmostEqual(tr.e_bit(150.0, 0.5) * 2, tr.e_bit(300.0, 0.5), delta=1e-30)

    def test_bad_arguments(self):
        for t, d in ((300, 0.0), (300, 1.0), (300, 1.5), (0, 0.5), (-1, 0.5)):
            with self.assertRaises(ValueError):
                tr.e_bit(t, d)
        with self.assertRaises(ValueError):
            tr.bits_for(1)

    def test_bits(self):
        self.assertEqual([tr.bits_for(n) for n in (2, 3, 4, 22, 26, 32, 57, 64, 65)], [1, 2, 2, 5, 5, 5, 6, 6, 7])


class TestCounts(Base):
    def test_interpolation_by_hand(self):
        series = [rec(samples=100, acc=0.3), rec(samples=200, acc=0.6)]
        # target between the checkpoints: halfway in accuracy between 0.3 and 0.6
        c = tr.reach_counts(series, 0.45, "acc")
        self.assertAlmostEqual(c["pulses"], 60 + 0.5 * (120 - 60))
        self.assertAlmostEqual(c["ops"], 40 + 0.5 * (80 - 40))
        self.assertAlmostEqual(c["steps"], 54 + 0.5 * (108 - 54))
        self.assertAlmostEqual(c["reads"], 8000 + 0.5 * (16000 - 8000))  # int_events * N
        # target below the first checkpoint: straight line from zero counts at chance accuracy
        c = tr.reach_counts(series, 0.2, "acc")
        self.assertAlmostEqual(c["pulses"], 0.5 * 60)
        # not reached
        self.assertIsNone(tr.reach_counts(series, 0.7, "acc"))

    def test_same_interpolation_as_energy_model(self):
        series = [rec(samples=100, acc=0.3, k=1.0), rec(samples=250, acc=0.55, k=1.3), rec(samples=400, acc=0.8, k=2.1)]
        dev = em.load_device(COUNTING)
        for target in (0.15, 0.3, 0.42, 0.55, 0.7, 0.8):
            c = tr.reach_counts(series, target, "acc")
            r = em.reach(series, target, dev, False, "acc")
            self.assertAlmostEqual(c["pulses"], r["write_ltp"] + r["write_ltd"], places=9)
            self.assertAlmostEqual(c["ops"], r["write_ops"], places=9)
            self.assertAlmostEqual(c["reads"], r["read"], places=9)

    def test_field_and_target_checks(self):
        with self.assertRaises(ValueError):
            tr.reach_counts([rec()], 0.05, "acc")
        with self.assertRaises(ValueError):
            tr.reach_counts([rec()], 0.2, "acc_val")  # no validation accuracy in this record

    def test_missing_step_counters(self):
        r = rec()
        del r["steps_ltd"]
        with self.assertRaises(ValueError):
            tr.counts(r)


class TestReport(Base):
    def rows(self, recs, **kw):
        runs = em.load_runs(self.write_runs(recs))
        dev = em.load_device(DEVICE)
        args = dict(targets=[0.3], min_seeds=2, select_field="acc", report_field="acc", temperature=300.0, delta=0.5, bits=0)
        args.update(kw)
        return tr.report(runs, dev, **args)

    def test_floor_and_gap_by_hand(self):
        rows = self.rows([rec(seed=s) for s in (1, 2)])
        r = rows[0]
        self.assertTrue(r["reached"])
        # checkpoint at 100 samples, acc 0.3 reached exactly: counts are the record values
        m = 784 * 10
        unit = 5 * 1.380649e-23 * 300 * math.log(2)  # 32 states: 5 bits
        self.assertEqual((r["M"], r["b"]), (m, 5))
        self.assertAlmostEqual(r["ref_pulses"], (60 + m) * unit, delta=1e-12 * r["ref_pulses"])
        self.assertAlmostEqual(r["ref_ops"], (40 + m) * unit, delta=1e-12 * r["ref_ops"])
        self.assertAlmostEqual(r["ref_steps"], (54 + m) * unit, delta=1e-12 * r["ref_steps"])
        e_write = 50 * 2e-12 + (10 * 1e-13 + 1.0 ** 2 * 1e-8 * 1e-4 * 4.0) + 40 * 5e-13
        self.assertAlmostEqual(r["e_write"], e_write, delta=1e-12 * e_write)
        e_read = 1e-15 * 800 * 10
        e_total = e_write + e_read + 1000 * 1e-12 + 20 * 1e-11 + 400 * 1e-13 + 1e-9 * 0.1 * 100
        self.assertAlmostEqual(r["e_total"], e_total, delta=1e-12 * e_total)
        self.assertAlmostEqual(r["gw_pulses"], e_write / r["ref_pulses"], delta=1e-12 * r["gw_pulses"])
        self.assertAlmostEqual(r["gt_pulses"], e_total / r["ref_pulses"], delta=1e-12 * r["gt_pulses"])
        self.assertAlmostEqual(r["gw_steps"], e_write / r["ref_steps"], delta=1e-12 * r["gw_steps"])

    def test_bits_delta_and_temperature_rescale_every_reference_alike(self):
        base = self.rows([rec(seed=s) for s in (1, 2)])[0]
        b10 = self.rows([rec(seed=s) for s in (1, 2)], bits=10)[0]
        d3 = self.rows([rec(seed=s) for s in (1, 2)], delta=1e-3)[0]
        t150 = self.rows([rec(seed=s) for s in (1, 2)], temperature=150.0)[0]
        for k in ("ref_pulses", "ref_ops", "ref_steps"):
            self.assertAlmostEqual(b10[k] / base[k], 2.0, places=9)
            self.assertAlmostEqual(d3[k] / base[k], math.log(1000) / math.log(2), places=9)
            self.assertAlmostEqual(t150[k] / base[k], 0.5, places=9)
        self.assertAlmostEqual(base["gw_pulses"] / d3["gw_pulses"], math.log(1000) / math.log(2), places=9)

    def test_selection_on_select_field_report_on_report_field(self):
        # config A (ep 0.01) is cheaper on validation, config B (ep 0.02) is cheaper on test
        recs = []
        for s in (1, 2):
            recs += [rec(seed=s, samples=100, acc=0.2, acc_val=0.3, ep=0.01), rec(seed=s, samples=200, acc=0.4, acc_val=0.5, ep=0.01)]
            recs += [rec(seed=s, samples=100, acc=0.3, acc_val=0.2, ep=0.02), rec(seed=s, samples=200, acc=0.4, acc_val=0.5, ep=0.02)]
        r = self.rows(recs, select_field="acc_val", report_field="acc")[0]
        self.assertIn("ep=0.01", r["config"])
        # A on test reaches 0.3 halfway between 100 (0.2) and 200 (0.4)
        self.assertAlmostEqual(r["pulses"], 60 + 0.5 * (120 - 60))
        r2 = self.rows(recs, select_field="acc", report_field="acc")[0]
        self.assertIn("ep=0.02", r2["config"])
        self.assertAlmostEqual(r2["pulses"], 60.0)

    def test_not_reached_cases(self):
        recs = [rec(seed=s, acc=0.3, acc_val=0.3) for s in (1, 2)]
        self.assertIsNone(self.rows(recs, targets=[0.9])[0]["config"])  # no configuration reaches it on the selection field
        # reaches on validation for both seeds, but one seed misses it on test
        recs = [rec(seed=1, acc=0.3, acc_val=0.3), rec(seed=2, acc=0.2, acc_val=0.3)]
        r = self.rows(recs, select_field="acc_val", report_field="acc")[0]
        self.assertIsNotNone(r["config"])
        self.assertFalse(r["reached"])

    def test_standard_error_is_of_the_per_seed_ratio(self):
        self.assertEqual(tr.mean_se([5.0]), (5.0, 0.0))
        mean, se = tr.mean_se([1.0, 2.0, 3.0])
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(se, 100 * 1.0 / math.sqrt(3) / 2.0)  # sample sd 1, n = 3, as a percentage of the mean
        recs = [rec(seed=1, k=1.0), rec(seed=2, k=1.5), rec(seed=3, k=2.0)]
        r = self.rows(recs, min_seeds=3)[0]
        dev = em.load_device(DEVICE)
        ratios = []
        for k in (1.0, 1.5, 2.0):
            w = em.reach([rec(k=k)], 0.3, dev, False, "acc")
            e_write = w["write_ltp"] + w["write_ltd"] + w["write_ops"]
            ratios.append(e_write / ((60 * k + 7840) * 5 * tr.e_bit(300.0, 0.5)))
        mean, se = tr.mean_se(ratios)
        self.assertAlmostEqual(r["gw_pulses"], mean, delta=1e-12 * mean)
        self.assertAlmostEqual(r["gw_pulses_se"], se, delta=1e-9 * se)
        self.assertGreater(r["gw_pulses_se"], 0.0)

    def test_samples_and_energy_spread_fields(self):
        # three seeds reach the target at 100, 150 and 200 samples (one checkpoint each, accuracy exactly on the target); every count in rec()
        # is proportional to k * samples / 100, so the energies are in the ratio 1 : 1.5 : 2 times those of the first seed
        recs = [rec(seed=1, samples=100, k=1.0), rec(seed=2, samples=150, k=1.0), rec(seed=3, samples=200, k=1.0)]
        r = self.rows(recs, min_seeds=3)[0]
        self.assertAlmostEqual(r["samples"], 150.0)
        mean, se = tr.mean_se([100.0, 150.0, 200.0])
        self.assertAlmostEqual(r["samples_se"], se, delta=1e-9 * se)
        e_w1 = r["e_write"] / 1.5
        self.assertAlmostEqual(r["e_write_se"], tr.mean_se([e_w1, 1.5 * e_w1, 2 * e_w1])[1], delta=1e-9 * r["e_write_se"])
        e_t1 = r["e_total"] / 1.5
        self.assertAlmostEqual(r["e_total_se"], tr.mean_se([e_t1, 1.5 * e_t1, 2 * e_t1])[1], delta=1e-9 * r["e_total_se"])
        self.assertAlmostEqual(r["pulses_se"], tr.mean_se([60.0, 90.0, 120.0])[1], delta=1e-9 * r["pulses_se"])
        # one seed: zero spread, not an error
        one = self.rows([rec(seed=1)], min_seeds=1)[0]
        self.assertEqual((one["samples"], one["samples_se"], one["e_total_se"]), (100.0, 0.0, 0.0))

    def test_min_seeds(self):
        self.assertIsNone(self.rows([rec(seed=1)], min_seeds=2)[0]["config"])

    def test_cli_prints_table_and_scaling_note(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rows = tr.main([self.write_runs([rec(seed=s) for s in (1, 2)]), self.write_dev(), "--targets", "0.3", "--min-seeds", "2",
                            "--select-field", "acc"])
        out = buf.getvalue()
        self.assertEqual(len(rows), 1)
        self.assertIn("E_bit = kT ln(1/delta) = 2.87e-21 J", out)
        self.assertIn("postwin", out)
        self.assertIn("gaps divided by 9.97", out)  # delta' = 1e-3
        self.assertIn("selection on acc, report on acc", out)


if __name__ == "__main__":
    unittest.main()
