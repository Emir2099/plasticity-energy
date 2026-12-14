"""Tests for gated_report.py. Run: python3 -I tests/test_gated_report.py   (no data needed)"""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling test modules
import energy_model as em  # noqa: E402
import gated_report as gr  # noqa: E402
import thermo_ref as tr  # noqa: E402
from test_thermo_ref import DEVICE  # noqa: E402


def rec(seed, k, samples=100, acc=0.3, acc_val=0.3, pg=1.0, ep=0.02):
    f = k * samples / 100.0
    return {"rule": "gated", "seed": seed, "N": 10, "n_states": 32, "lut": "linear", "ep": ep, "em_ratio": 0.0, "eh": 0.0,
            "variant": None if pg == 1.0 else f"P_GATE{pg:g}", "samples": samples, "acc": acc, "acc_val": acc_val, "p_gate": pg,
            "in_spikes": 1000 * f, "out_spikes": 20 * f, "pulses_ltp": 50 * f, "pulses_ltd": 10 * f, "steps_ltp": 45 * f, "steps_ltd": 9 * f,
            "rule_evals": 400 * f, "write_ops": 40 * f, "int_events": 800 * f, "read_g_sum": 4000.0 * f,
            "write_g_sum_ltp": 20.0 * f, "write_g_sum_ltd": 4.0 * f, "err_events": 5 * f, "gate_open": 20 * f}


class TestArithmetic(unittest.TestCase):
    def test_ratio_with_se(self):
        q, se = gr.ratio_with_se(2.0, 3.0, 1.0, 4.0)
        self.assertEqual(q, 2.0)
        self.assertAlmostEqual(se, 5.0)  # hypot(0.03, 0.04) = 0.05

    def test_ratio_needs_positive_means(self):
        with self.assertRaises(ValueError):
            gr.ratio_with_se(0.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            gr.ratio_with_se(1.0, 1.0, -2.0, 1.0)

    def test_two_standard_error_rule(self):
        self.assertTrue(gr.differs(1.1, 4.0))     # 0.10 > 2 * 1.1 * 0.04 = 0.088
        self.assertFalse(gr.differs(1.1, 5.0))    # 0.10 < 0.11
        self.assertTrue(gr.differs(0.5, 10.0))    # 0.5 > 0.1
        self.assertFalse(gr.differs(1.0, 0.0))


class TestTables(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefix = os.path.join(self.tmp.name, "final_X")
        self.dev_path = os.path.join(self.tmp.name, "dev.json")
        with open(self.dev_path, "w") as fh:
            json.dump(DEVICE, fh)
        # pg = 1: three seeds with event counts 1, 1.5, 2 times the unit run; pg = 0: exactly half of every count, same samples
        self.write("1", [rec(s, k) for s, k in ((1, 1.0), (2, 1.5), (3, 2.0))])
        self.write("0", [rec(s, 0.5 * k, pg=0.0) for s, k in ((1, 1.0), (2, 1.5), (3, 2.0))])

    def write(self, pg, recs):
        with open(f"{self.prefix}_pg{pg}.jsonl", "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))

    def run_main(self, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gr.main([self.dev_path, self.prefix, "--targets", "0.3", "--min-seeds", "3", *extra])
        return buf.getvalue()

    def test_levels_found_in_the_fixed_order_and_missing_ones_skipped(self):
        dev = em.load_device(DEVICE)
        levels = gr.load_levels(self.prefix, dev, [0.3], 3)
        self.assertEqual(list(levels), ["1", "0"])

    def test_table_one_numbers_by_hand(self):
        dev = em.load_device(DEVICE)
        r = gr.load_levels(self.prefix, dev, [0.3], 3)["1"][0.3]
        self.assertTrue(r["reached"])
        # unit run: 60 pulses, 100 samples; seeds scale it by 1, 1.5, 2
        self.assertAlmostEqual(r["pulses"], 60 * 1.5)
        self.assertAlmostEqual(r["pulses_se"], tr.mean_se([60.0, 90.0, 120.0])[1])
        e_w = 50 * 2e-12 + (10 * 1e-13 + 1.0 ** 2 * 1e-8 * 1e-4 * 4.0) + 40 * 5e-13
        self.assertAlmostEqual(r["e_write"], 1.5 * e_w, delta=1e-12 * e_w)
        # everything but the write terms: reads 8e-12, input spikes 1e-9, output spikes 2e-10, rule evaluations 4e-11 (all scale with the seed's k, mean 1.5)
        # and the static term 1e-9 W * 0.1 s * 100 samples = 1e-8 (does not scale with k)
        e_rest = 1.5 * (8e-12 + 1e-9 + 2e-10 + 4e-11) + 1e-8
        self.assertAlmostEqual(gr.e_rest(r), e_rest, delta=1e-9 * e_rest)
        text = self.run_main()
        self.assertIn("Table 1", text)
        self.assertIn("3/3", text)
        self.assertIn("gated ep=0.02 ratio=0", text)

    def test_table_two_ratios(self):
        text = self.run_main()
        i = text.index("Table 2")
        line = [ln for ln in text[i:].splitlines() if ln.startswith("    0") and "30%" in ln]
        self.assertEqual(len(line), 1, text)
        cells = line[0].split()
        # samples 1.00 (same checkpoint, no spread), pulses 0.50 and E_write 0.50 (every write count is halved, seed spread 19% on each, so the
        # ratio is 0.5 with a 27% error: more than two se from 1, starred). E_total is not exactly half: the static term depends on samples only
        self.assertEqual(cells[2:5], ["1.00", "0.50*", "0.50*"])
        self.assertTrue(0.5 < float(cells[5].rstrip("*")) < 1.0)

    def test_configuration_is_chosen_on_validation_not_on_test(self):
        # ep 0.02 reaches 0.3 on both splits at the unit price. ep 0.04 is half the price on the test images but never reaches 0.3 on validation.
        # Choosing on validation must keep ep 0.02 although the test curve of ep 0.04 is cheaper
        recs = [rec(s, 1.0, ep=0.02) for s in (1, 2, 3)] + [rec(s, 0.5, acc=0.3, acc_val=0.2, ep=0.04) for s in (1, 2, 3)]
        self.write("1", recs)
        text = self.run_main()
        self.assertIn("ep=0.02", text)
        self.assertNotIn("ep=0.04", text)

    def test_not_reached_is_reported_not_hidden(self):
        # a gate level whose accuracy never gets to 0.3 on validation
        self.write("0.1", [rec(s, 1.0, acc=0.2, acc_val=0.2, pg=0.1) for s in (1, 2, 3)])
        text = self.run_main()
        self.assertIn("not reached on validation", text)
        self.assertIn("not compared", text)

    def test_baseline_table(self):
        base = os.path.join(self.tmp.name, "base.jsonl")
        recs = []
        for s, k in ((1, 1.0), (2, 1.5), (3, 2.0)):
            r = rec(s, 4 * k)
            r["rule"], r["variant"] = "postwin", None
            recs.append(r)
        with open(base, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        text = self.run_main("--baseline", base)
        self.assertIn("Table 3", text)
        line = [ln for ln in text.splitlines() if ln.startswith("postwin")][0]
        self.assertTrue(line.split()[-1].startswith("0."), line)  # labelled arm uses a quarter of the counts: ratio below 1

    def test_baseline_may_have_fewer_seeds_than_the_gate_levels(self):
        # ten-seed gate levels against the five-seed unlabelled runs: the baseline needs its own seed count
        self.write("1", [rec(s, k) for s, k in ((1, 1.0), (2, 1.5), (3, 2.0), (4, 2.5))])
        self.write("0", [rec(s, 0.5 * k, pg=0.0) for s, k in ((1, 1.0), (2, 1.5), (3, 2.0), (4, 2.5))])
        base = os.path.join(self.tmp.name, "base.jsonl")
        recs = []
        for s, k in ((1, 1.0), (2, 1.5), (3, 2.0)):
            r = rec(s, 4 * k)
            r["rule"], r["variant"] = "postwin", None
            recs.append(r)
        with open(base, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        line = [ln for ln in self.run_main("--min-seeds", "4", "--baseline", base).splitlines() if ln.startswith("postwin")][0]
        self.assertIn("not reached", line)  # three seeds are fewer than the four demanded of every file
        line = [ln for ln in self.run_main("--min-seeds", "4", "--baseline", base, "--baseline-min-seeds", "3").splitlines() if ln.startswith("postwin")][0]
        self.assertNotIn("not reached", line)
        self.assertTrue(line.split()[-1].startswith("0."), line)


if __name__ == "__main__":
    unittest.main()
