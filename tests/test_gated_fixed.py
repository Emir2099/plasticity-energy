"""Tests for gated_fixed_report.py. Run: python3 -I tests/test_gated_fixed.py   (no data needed)"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling test modules
import energy_model as em  # noqa: E402
import gated_fixed_report as gf  # noqa: E402
from test_gated_report import rec  # noqa: E402
from test_thermo_ref import DEVICE  # noqa: E402

SEEDS = ((1, 1.0), (2, 1.5), (3, 2.0))


class TestHelpers(unittest.TestCase):
    def test_ep_of_reads_the_rate_from_the_configuration_text(self):
        self.assertEqual(gf.ep_of({"config": "gated ep=0.02 ratio=0 P_GATE0.3"}), 0.02)
        self.assertEqual(gf.ep_of({"config": "gated ep=0.0025 ratio=0"}), 0.0025)
        self.assertEqual(gf.ep_of({"config": "gated ep=1e-05 ratio=0"}), 1e-05)


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.ten, self.fixed = os.path.join(d, "ten_X"), os.path.join(d, "fixed_X")
        self.dev_path = os.path.join(d, "dev.json")
        with open(self.dev_path, "w") as fh:
            json.dump(DEVICE, fh)
        # ungated arm: eta 0.02, target 0.3 reached at the first checkpoint (100 samples), counts 1, 1.5, 2 times the unit run
        self.write(self.ten, "1", [rec(s, k) for s, k in SEEDS])
        # gate pg = 0 at the screened rate 0.04: reaches the target at 100 samples with half of every count
        self.write(self.ten, "0", [rec(s, 0.5 * k, pg=0.0, ep=0.04) for s, k in SEEDS])
        # gate pg = 0 at the ungated rate 0.02: acc 0.2 at 100 samples, 0.3 at 200, the same counts per sample as at 0.04 (half the unit run)
        self.write(self.fixed, "0", [r for s, k in SEEDS for r in (rec(s, 0.5 * k, samples=100, acc=0.2, acc_val=0.2, pg=0.0, ep=0.02),
                                                                     rec(s, 0.5 * k, samples=200, acc=0.3, acc_val=0.3, pg=0.0, ep=0.02))])

    @staticmethod
    def write(prefix, pg, recs):
        with open(f"{prefix}_pg{pg}.jsonl", "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))

    def compute(self):
        dev = em.load_device(DEVICE)
        return gf.compute(dev, self.ten, self.fixed, [0.3], 3)

    def test_baseline_rate_is_read_from_the_ungated_arm(self):
        c = self.compute()["0"][0.3]
        self.assertEqual(c["baseline_ep"], 0.02)

    def test_locked_cell_uses_only_runs_at_the_ungated_rate(self):
        c = self.compute()["0"][0.3]
        self.assertIn("ep=0.02", c["locked"]["config"])
        self.assertIn("ep=0.04", c["free"]["config"])
        self.assertTrue(c["new"])

    def test_ratios_by_hand(self):
        c = self.compute()["0"][0.3]
        rl, rf = c["ratio_locked"], c["ratio_free"]
        # locked: reaches the target at 200 samples against 100 (ratio 2), pulses per sample are half of the ungated count so the pulse count
        # at 200 samples equals the unit run: ratio 1; free: same samples, half the pulses
        self.assertAlmostEqual(rl["samples"]["ratio"], 2.0)
        self.assertAlmostEqual(rl["pulses"]["ratio"], 1.0)
        self.assertAlmostEqual(rf["samples"]["ratio"], 1.0)
        self.assertAlmostEqual(rf["pulses"]["ratio"], 0.5)
        self.assertTrue(rl["samples"]["sig"] and not rl["pulses"]["sig"])
        self.assertTrue(rf["pulses"]["sig"])

    def test_a_run_in_both_files_is_taken_once_and_is_not_new(self):
        # put the rate-locked runs of the fixed file into the ten-seed file as well
        extra = [r for s, k in SEEDS for r in (rec(s, 0.5 * k, samples=100, acc=0.2, acc_val=0.2, pg=0.0, ep=0.02),
                                                 rec(s, 0.5 * k, samples=200, acc=0.3, acc_val=0.3, pg=0.0, ep=0.02))]
        self.write(self.ten, "0", [rec(s, 0.5 * k, pg=0.0, ep=0.04) for s, k in SEEDS] + extra)
        c = self.compute()["0"][0.3]
        self.assertFalse(c["new"])
        self.assertAlmostEqual(c["ratio_locked"]["samples"]["ratio"], 2.0)

    def test_no_run_at_the_ungated_rate_gives_no_locked_cell(self):
        os.remove(f"{self.fixed}_pg0.jsonl")
        c = self.compute()["0"][0.3]
        self.assertIsNone(c["locked"]["config"])
        self.assertIsNone(c["ratio_locked"])
        self.assertIsNotNone(c["ratio_free"])

    def test_merge_prefers_the_first_file_for_the_same_config_and_seed(self):
        a, b = self.ten + "_pg1.jsonl", os.path.join(self.tmp.name, "other.jsonl")
        with open(b, "w") as fh:
            fh.write("".join(json.dumps(rec(s, 9.0 * k)) + "\n" for s, k in SEEDS))
        runs = gf.merged_runs([a, b])
        (by,) = runs.values()
        self.assertEqual(by[1][0]["in_spikes"], 1000.0)  # the first file's record (k = 1), not 9

    def test_counts_and_json(self):
        dev = em.load_device(DEVICE)
        res = gf.compute(dev, self.ten, self.fixed, [0.3], 3)
        c = gf.counts(res, [0.3])
        self.assertEqual(c["ratio_locked"]["cells"], 1)
        self.assertEqual(c["ratio_locked"]["not_compared"], 3)  # pg 0.3, 0.1, 0.03 have no files
        self.assertEqual(c["ratio_free"]["write_lower"], 1)
        j = gf.to_json(res, [0.3])
        json.dumps(j)
        self.assertEqual(j["cells"]["0"]["30"]["baseline_ep"], 0.02)

    def test_main_prints_three_tables(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gf.main([self.dev_path, self.ten, self.fixed, "--targets", "0.3", "--min-seeds", "3"])
        text = buf.getvalue()
        for k in ("Table 1.", "Table 2.", "Table 3."):
            self.assertIn(k, text)


if __name__ == "__main__":
    unittest.main()
