"""Tests for the pilot simulator. Run: python3 -I tests/test_sim.py   (MNIST_DIR env var points at the idx files)"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402

import anchors  # noqa: E402
import devtable  # noqa: E402
import exp  # noqa: E402
import sim  # noqa: E402

MNIST_DIR = os.environ.get("MNIST_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mnist"))
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = sim.load_mnist(MNIST_DIR)
    return _DATA


def trace_after(rule, T=3):
    """One input pixel spikes on every step, no output neuron can fire; return the final pre trace."""
    n_in, N = 4, 2
    S = np.zeros((n_in, N), np.int16)
    lut, tr = sim.make_lut(32), sim.linear_transitions(32)
    theta = np.full(N, 1e9)
    P = sim.default_params(P_T=T, P_PSP=1.0)
    spk = np.zeros(N, np.int64)
    x = np.zeros(n_in)
    y = np.zeros(N)
    last = np.zeros(n_in, np.int64)
    active = np.zeros(n_in, np.int64)
    ctr = np.zeros(sim.NCTR, np.float64)
    sim.seed_rng(0)
    sim.run_sample(np.array([1.0, 0.0, 0.0, 0.0]), S, lut, tr, theta, spk, rule, True, P, ctr, x, y, last, active)
    return x[0], float(np.exp(-1.0 / P[sim.P_TXP]))


class TestTraces(unittest.TestCase):
    def test_nearest_trace_resets_to_one(self):
        x, _ = trace_after(sim.R_NEAREST)
        self.assertAlmostEqual(x, 1.0, places=12)

    def test_all2all_trace_accumulates_with_one_decay_per_step(self):
        x, d = trace_after(sim.R_ALL2ALL)
        self.assertAlmostEqual(x, 1 + d + d * d, places=12)

    def test_oja_trace_decays_once_per_step(self):
        x, d = trace_after(sim.R_OJA)
        self.assertAlmostEqual(x, 1 + d + d * d, places=12)


GMIN = 0.02
PK = dict(P_VTH=8, P_THP=0.1, P_THDEC=0.999, P_EP=0.01, P_EM=0.005, P_EH=0.001)


def small_run(rule, seed=1, **over):
    pk = dict(PK)
    pk.update(over)
    return exp.run(data(), rule, seed, N=20, n_train=300, ckpts=[150, 300], n_lab=100, n_test=100, **pk)


class TestCounters(unittest.TestCase):
    def test_invariants_all_rules(self):
        for rule in (sim.R_POSTWIN, sim.R_NEAREST, sim.R_ALL2ALL, sim.R_OJA):
            recs, S, _ = small_run(rule)
            self.assertGreaterEqual(int(S.min()), 0)
            self.assertLessEqual(int(S.max()), 31)
            prev = None
            for r in recs:
                tag = (sim.RULE_NAMES[rule], r["samples"])
                self.assertEqual(r["state_sum"] - r["init_state_sum"], r["steps_ltp"] - r["steps_ltd"], tag)
                self.assertLessEqual(r["steps_ltp"], r["pulses_ltp"], tag)
                self.assertLessEqual(r["steps_ltd"], r["pulses_ltd"], tag)
                self.assertLessEqual(r["write_ops"], r["pulses_ltp"] + r["pulses_ltd"], tag)
                self.assertLessEqual(r["write_ops"], r["rule_evals"], tag)
                self.assertLessEqual(r["int_events"], r["in_spikes"], tag)
                self.assertGreater(r["int_events"], 0, tag)
                n = r["N"]
                self.assertGreaterEqual(r["read_g_sum"], r["int_events"] * n * GMIN - 1e-6, tag)
                self.assertLessEqual(r["read_g_sum"], r["int_events"] * n * 1.0 + 1e-6, tag)
                for side in ("ltp", "ltd"):
                    g, k = r["write_g_sum_" + side], r["pulses_" + side]
                    self.assertGreaterEqual(g, k * GMIN - 1e-6, tag)
                    self.assertLessEqual(g, k * 1.0 + 1e-6, tag)
                if prev is not None:
                    for key in ("in_spikes", "pulses_ltp", "pulses_ltd", "rule_evals", "int_events", "read_g_sum"):
                        self.assertGreaterEqual(r[key], prev[key], tag)
                prev = r

    def test_read_conductance_sum_is_exact(self):
        N = 12
        lut, tr = sim.make_lut(32), sim.linear_transitions(32)
        S = np.full((784, N), 10, np.int16)
        theta = np.zeros(N)
        P = sim.default_params(P_VTH=8)
        spk = np.zeros(N, np.int64)
        x, y = np.zeros(784), np.zeros(N)
        last, active = np.zeros(784, np.int64), np.zeros(784, np.int64)
        ctr = np.zeros(sim.NCTR, np.float64)
        sim.seed_rng(3)
        sim.run_sample(data()[0][0], S, lut, tr, theta, spk, sim.R_POSTWIN, False, P, ctr, x, y, last, active)
        self.assertGreater(ctr[sim.C_RD], 0)
        self.assertAlmostEqual(ctr[sim.C_RDG], ctr[sim.C_RD] * N * lut[10], places=6)
        self.assertEqual(ctr[sim.C_PLTP] + ctr[sim.C_PLTD], 0)  # no learning in eval mode

    def test_apply_pulse_accounting_is_exact(self):
        lut, tr = sim.make_lut(33), sim.linear_transitions(33)  # 32 pulses per swing: dw = 0.0625 requests exactly 2
        npp = npd = 32.0
        S = np.zeros((2, 2), np.int16)
        S[0, 0] = 5
        ctr = np.zeros(sim.NCTR, np.float64)
        sim.seed_rng(0)
        sim._apply(S, lut, tr, 0, 0, 0.0625, npp, npd, ctr)
        self.assertEqual((int(S[0, 0]), ctr[sim.C_PLTP], ctr[sim.C_SLTP], ctr[sim.C_EVAL], ctr[sim.C_OPS]), (7, 2, 2, 1, 1))
        self.assertAlmostEqual(ctr[sim.C_WGP], lut[5] + lut[6], places=12)
        sim._apply(S, lut, tr, 0, 0, -0.0625, npp, npd, ctr)
        self.assertEqual((int(S[0, 0]), ctr[sim.C_PLTD], ctr[sim.C_SLTD]), (5, 2, 2))
        self.assertAlmostEqual(ctr[sim.C_WGD], lut[7] + lut[6], places=12)
        before = ctr.copy()
        sim._apply(S, lut, tr, 0, 0, 0.0, npp, npd, ctr)  # zero request is not an evaluation
        self.assertTrue(np.array_equal(before, ctr))
        S[1, 1] = 32  # clipping: two attempted pulses at the top state, no state change
        ctr[:] = 0
        sim._apply(S, lut, tr, 1, 1, 0.0625, npp, npd, ctr)
        self.assertEqual((int(S[1, 1]), ctr[sim.C_PLTP], ctr[sim.C_SLTP]), (32, 2, 0))
        self.assertAlmostEqual(ctr[sim.C_WGP], 2 * lut[32], places=12)

    def test_evaluate_does_not_change_the_network(self):
        recs, S, theta = small_run(sim.R_NEAREST)
        S2, th2 = S.copy(), theta.copy()
        Xtr, ytr, Xte, yte = data()
        P = sim.default_params(**PK)
        sim.evaluate(S, sim.make_lut(32), sim.linear_transitions(32), theta, P, sim.R_NEAREST, Xtr[:50], ytr[:50], Xte[:50], yte[:50])
        self.assertTrue(np.array_equal(S, S2))
        self.assertTrue(np.array_equal(theta, th2))

    def test_same_seed_same_schedule_is_identical(self):
        a, _, _ = small_run(sim.R_ALL2ALL, seed=5)
        b, _, _ = small_run(sim.R_ALL2ALL, seed=5)
        for ra, rb in zip(a, b):
            ra.pop("secs"), rb.pop("secs")
            self.assertEqual(ra, rb)

    def test_zero_ltd_means_no_depression_and_no_depression_evals(self):
        a, _, _ = small_run(sim.R_NEAREST, P_EM=0.0)
        b, _, _ = small_run(sim.R_NEAREST, P_EM=1e-9)
        self.assertEqual((a[-1]["pulses_ltd"], a[-1]["write_g_sum_ltd"]), (0, 0.0))
        self.assertLess(a[-1]["rule_evals"], b[-1]["rule_evals"])


class TestDeviceTables(unittest.TestCase):
    def test_linear_device_matches_legacy_lut_and_clips(self):
        dev = devtable.linear_device(32, 0.02)
        self.assertTrue(np.array_equal(dev["lut"], sim.make_lut(32)))
        self.assertTrue(np.array_equal(dev["tr"], sim.linear_transitions(32)))
        self.assertEqual((dev["npp"], dev["npd"]), (31.0, 31.0))
        self.assertEqual((int(dev["tr"][1, 31]), int(dev["tr"][0, 0])), (31, 0))

    def test_curve_device_follows_the_analytic_curves(self):
        gmin, nu_p, nu_d, n = 0.1, 3.0, 2.0, 64
        dev = devtable.curve_device(gmin, nu_p, nu_d, n, n)
        x = np.arange(n + 1) / n
        up = devtable.trace_curve(dev, "ltp", n)
        dn = devtable.trace_curve(dev, "ltd", n)
        want_up = gmin + (1 - gmin) * devtable.shape(x, nu_p)
        want_dn = 1 - (1 - gmin) * devtable.shape(x, nu_d)
        self.assertLess(np.abs(up - want_up).max(), 2e-3)
        self.assertLess(np.abs(dn - want_dn).max(), 2e-3)
        self.assertAlmostEqual(up[0], gmin, places=9)
        self.assertAlmostEqual(up[-1], 1.0, places=2)
        self.assertAlmostEqual(dn[0], 1.0, places=9)
        self.assertAlmostEqual(dn[-1], gmin, places=2)
        self.assertTrue(np.all(np.diff(up) >= 0) and np.all(np.diff(dn) <= 0))

    def test_every_pulse_moves_unless_at_the_end_of_the_window(self):
        dev = devtable.curve_device(0.05, 10.0, 10.0, 100, 100)  # so steep that the flat end needs the one-point floor
        tr, M = dev["tr"], len(dev["lut"])
        raw_up = np.rint((devtable.shape(np.minimum(devtable.shape_inv((dev["lut"] - 0.05) / 0.95, 10.0) + 0.01, 1.0), 10.0)
                          * 0.95) * (M - 1)).astype(np.int64)
        self.assertTrue(np.any(raw_up[:-1] <= np.arange(M - 1)))  # the unfloored table would stall somewhere
        self.assertTrue(np.all(tr[1, :-1] > np.arange(M - 1)))
        self.assertTrue(np.all(tr[0, 1:] < np.arange(1, M)))
        self.assertEqual((int(tr[1, -1]), int(tr[0, 0])), (M - 1, 0))

    def test_unequal_curves_do_not_retrace(self):
        dev = devtable.curve_device(0.1, 3.0, 1.0, 64, 64)
        s = len(dev["lut"]) // 3
        there = int(dev["tr"][1, s])
        back = int(dev["tr"][0, there])
        self.assertNotEqual(back, s)  # a pulse pair is not a no-op
        self.assertLess(abs(dev["lut"][back] - dev["lut"][s]), 0.05)

    def test_equal_curves_roughly_retrace_in_the_linear_case(self):
        dev = devtable.curve_device(0.1, 0.0, 0.0, 50, 50)
        s = len(dev["lut"]) // 2
        back = int(dev["tr"][0, int(dev["tr"][1, s])])
        self.assertLess(abs(dev["lut"][back] - dev["lut"][s]), 1e-3)

    def test_from_step1_reads_the_json_and_flags_a_missing_depression(self):
        d = {"gmin_ratio": 0.1, "nu_ltp": 3.0, "pulses_ltp": 64, "nu_ltd": 2.0, "pulses_ltd": 64}
        dev = devtable.from_step1(d)
        self.assertEqual((dev["npp"], dev["npd"], dev["meta"]["n_states"]), (64.0, 64.0, 65))
        self.assertFalse(dev["meta"]["ltd_assumed_equal_to_ltp"])
        d2 = dict(d, nu_ltd=None, pulses_ltd=None)
        dev2 = devtable.from_step1(d2)
        self.assertTrue(dev2["meta"]["ltd_assumed_equal_to_ltp"])
        self.assertEqual(dev2["meta"]["nu_ltd"], 3.0)
        with self.assertRaises(ValueError):
            devtable.from_step1({"nu_ltp": 3.0})
        with self.assertRaises(ValueError):
            devtable.curve_device(1.2, 1.0, 1.0, 10, 10)

    def test_apply_accounting_on_a_curve_device(self):
        dev = devtable.curve_device(0.1, 3.0, 2.0, 20, 20)
        lut, tr = dev["lut"], dev["tr"]
        S = np.zeros((2, 2), np.int16)
        S[0, 0] = 100
        ctr = np.zeros(sim.NCTR, np.float64)
        sim.seed_rng(0)
        sim._apply(S, lut, tr, 0, 0, 3.0 / 20, dev["npp"], dev["npd"], ctr)  # exactly 3 LTP pulses
        s1 = int(tr[1, 100]); s2 = int(tr[1, s1]); s3 = int(tr[1, s2])
        self.assertEqual((int(S[0, 0]), ctr[sim.C_PLTP], ctr[sim.C_SLTP], ctr[sim.C_OPS]), (s3, 3, 3, 1))
        self.assertAlmostEqual(ctr[sim.C_WGP], lut[100] + lut[s1] + lut[s2], places=12)
        sim._apply(S, lut, tr, 0, 0, -2.0 / 20, dev["npp"], dev["npd"], ctr)  # exactly 2 LTD pulses
        d1 = int(tr[0, s3]); d2 = int(tr[0, d1])
        self.assertEqual((int(S[0, 0]), ctr[sim.C_PLTD], ctr[sim.C_SLTD]), (d2, 2, 2))
        self.assertAlmostEqual(ctr[sim.C_WGD], lut[s3] + lut[d1], places=12)
        top = len(lut) - 1
        S[1, 1] = top
        before = ctr.copy()
        sim._apply(S, lut, tr, 1, 1, 2.0 / 20, dev["npp"], dev["npd"], ctr)  # pulses at the top state: counted, no move
        self.assertEqual((int(S[1, 1]), ctr[sim.C_PLTP] - before[sim.C_PLTP], ctr[sim.C_SLTP] - before[sim.C_SLTP]), (top, 2, 0))

    def test_pulses_per_unit_weight_follow_the_device_not_a_constant(self):
        dev = devtable.curve_device(0.1, 2.0, 2.0, 100, 40)
        S = np.full((1, 1), 500, np.int16)
        for dw, key, n in ((0.1, sim.C_PLTP, 10), (-0.1, sim.C_PLTD, 4)):
            ctr = np.zeros(sim.NCTR, np.float64)
            sim._apply(S, dev["lut"], dev["tr"], 0, 0, dw, dev["npp"], dev["npd"], ctr)
            self.assertEqual(ctr[key], n)

    def test_unequal_pulse_counts_set_each_direction_separately(self):
        gmin, nu_p, nu_d, n_p, n_d = 0.1, 2.0, 3.0, 100, 40
        dev = devtable.curve_device(gmin, nu_p, nu_d, n_p, n_d)
        up = devtable.trace_curve(dev, "ltp", n_p)
        dn = devtable.trace_curve(dev, "ltd", n_d)
        x_p, x_d = np.arange(n_p + 1) / n_p, np.arange(n_d + 1) / n_d
        self.assertLess(np.abs(up - (gmin + (1 - gmin) * devtable.shape(x_p, nu_p))).max(), 2e-3)
        self.assertLess(np.abs(dn - (1 - (1 - gmin) * devtable.shape(x_d, nu_d))).max(), 2e-3)
        self.assertAlmostEqual(up[-1], 1.0, places=2)
        self.assertAlmostEqual(dn[-1], gmin, places=2)

    def test_run_on_a_curve_device_keeps_the_bounds_and_is_deterministic(self):
        dev = devtable.curve_device(0.1, 3.0, 2.0, 64, 64, fine=2048)
        pk = dict(PK)
        a, S, _ = exp.run(data(), sim.R_POSTWIN, 3, N=20, n_train=300, ckpts=[150, 300], n_lab=100, n_test=100,
                          device=dev, **pk)
        b, _, _ = exp.run(data(), sim.R_POSTWIN, 3, N=20, n_train=300, ckpts=[150, 300], n_lab=100, n_test=100,
                          device=dev, **pk)
        self.assertGreaterEqual(int(S.min()), 0)
        self.assertLess(int(S.max()), 2048)
        for ra, rb in zip(a, b):
            ra.pop("secs"), rb.pop("secs")
            self.assertEqual(ra, rb)
        r = a[-1]
        self.assertEqual((r["lut"], r["dev_tag"]), ("device", dev["tag"]))
        self.assertGreater(r["pulses_ltp"], 0)
        self.assertGreaterEqual(r["read_g_sum"], r["int_events"] * r["N"] * 0.1 - 1e-6)
        self.assertLessEqual(r["read_g_sum"], r["int_events"] * r["N"] + 1e-6)
        for side in ("ltp", "ltd"):
            self.assertGreaterEqual(r["write_g_sum_" + side], r["pulses_" + side] * 0.1 - 1e-6)
            self.assertLessEqual(r["write_g_sum_" + side], r["pulses_" + side] + 1e-6)
        self.assertLessEqual(r["steps_ltp"], r["pulses_ltp"])
        self.assertLessEqual(r["steps_ltd"], r["pulses_ltd"])


def one_step(rule, offset_free, T=1, em=0.0, ep=0.5, eh=0.5, npd=8.0):
    """One input that spikes on every step into one output neuron that fires at the first step. Three states with
    g/g_max = 0.5, 0.75, 1.0, the synapse in the middle one: the network weight is 0.75 with the offset kept and 0.5 with it
    removed. Returns the counters."""
    lut, tr = np.array([0.5, 0.75, 1.0]), sim.linear_transitions(3)
    S = np.ones((1, 1), np.int16)
    P = sim.default_params(P_T=T, P_PSP=1.0, P_VTH=0.1, P_EP=ep, P_EM=em, P_EH=eh, P_NPP=8.0, P_NPD=npd)
    if offset_free:
        P[sim.P_WOFF], P[sim.P_WSC] = 0.5, 2.0
    spk = np.zeros(1, np.int64)
    x, y = np.zeros(1), np.zeros(1)
    last, active = np.zeros(1, np.int64), np.zeros(1, np.int64)
    ctr = np.zeros(sim.NCTR, np.float64)
    sim.seed_rng(0)
    sim.run_sample(np.array([1.0]), S, lut, tr, np.zeros(1), spk, rule, True, P, ctr, x, y, last, active)
    return ctr, int(S[0, 0])


class TestOffsetFreeWeights(unittest.TestCase):
    """P_WOFF and P_WSC change the weight the network sees, never the conductance that energy is counted on."""

    def test_defaults_leave_the_weight_equal_to_the_table(self):
        P = sim.default_params()
        self.assertEqual((P[sim.P_WOFF], P[sim.P_WSC]), (0.0, 1.0))

    def test_ltp_request_uses_the_offset_free_weight_in_every_rule(self):
        # LTP request ep (1 - w) with ep 0.5 and 8 pulses per unit weight: w = 0.75 asks 1 pulse, w = 0.5 asks 2 (exact)
        for rule in (sim.R_POSTWIN, sim.R_NEAREST, sim.R_ALL2ALL):
            kept, _ = one_step(rule, False)
            free, _ = one_step(rule, True)
            self.assertEqual((kept[sim.C_PLTP], free[sim.C_PLTP]), (1, 2), sim.RULE_NAMES[rule])

    def test_oja_request_uses_the_offset_free_weight(self):
        kept, _ = one_step(sim.R_OJA, False)
        free, _ = one_step(sim.R_OJA, True)
        self.assertEqual((kept[sim.C_PLTP], free[sim.C_PLTP]), (1, 2))

    def test_trace_ltd_on_a_pre_spike_uses_the_offset_free_weight(self):
        # step 0 fires the output neuron (trace 1), ep = 0 so the state stays; at step 1 the pre spike asks em w y npd pulses
        y = float(np.exp(-1.0 / sim.default_params()[sim.P_TYP]))
        for rule in (sim.R_NEAREST, sim.R_ALL2ALL):
            kept, _ = one_step(rule, False, T=2, ep=0.0, em=0.2, npd=1000.0)
            free, _ = one_step(rule, True, T=2, ep=0.0, em=0.2, npd=1000.0)
            self.assertLessEqual(abs(kept[sim.C_PLTD] - 0.2 * 0.75 * y * 1000.0), 1.0, sim.RULE_NAMES[rule])
            self.assertLessEqual(abs(free[sim.C_PLTD] - 0.2 * 0.5 * y * 1000.0), 1.0, sim.RULE_NAMES[rule])

    def test_postwin_ltd_uses_the_offset_free_weight(self):
        # an input that did not spike inside the window is depressed by em w at an output spike; here the window is shut
        lut, tr = np.array([0.5, 0.75, 1.0]), sim.linear_transitions(3)
        res = []
        for off in (False, True):
            S = np.ones((2, 1), np.int16)
            P = sim.default_params(P_T=1, P_PSP=1.0, P_VTH=0.1, P_EP=0.0, P_EM=0.2, P_NPD=1000.0)
            if off:
                P[sim.P_WOFF], P[sim.P_WSC] = 0.5, 2.0
            spk, x, y = np.zeros(1, np.int64), np.zeros(2), np.zeros(1)
            last, active = np.zeros(2, np.int64), np.zeros(2, np.int64)
            ctr = np.zeros(sim.NCTR, np.float64)
            sim.seed_rng(0)
            sim.run_sample(np.array([1.0, 0.0]), S, lut, tr, np.zeros(1), spk, sim.R_POSTWIN, True, P, ctr, x, y, last, active)
            res.append(ctr[sim.C_PLTD])  # input 1 never spiked: depressed by em w
        self.assertLessEqual(abs(res[0] - 0.2 * 0.75 * 1000.0), 1.0)
        self.assertLessEqual(abs(res[1] - 0.2 * 0.5 * 1000.0), 1.0)

    def test_integration_uses_the_offset_free_weight_and_reads_count_the_full_conductance(self):
        # every synapse at its lowest state (g/g_max 0.5): with the offset removed the weight is 0 and nothing can fire
        N = 10
        lut, tr = np.array([0.5, 0.75, 1.0]), sim.linear_transitions(3)
        out = []
        for off in (False, True):
            S = np.zeros((784, N), np.int16)
            P = sim.default_params(P_PSP=1.0, P_VTH=12.0)
            if off:
                P[sim.P_WOFF], P[sim.P_WSC] = 0.5, 2.0
            spk, x, y = np.zeros(N, np.int64), np.zeros(784), np.zeros(N)
            last, active = np.zeros(784, np.int64), np.zeros(784, np.int64)
            ctr = np.zeros(sim.NCTR, np.float64)
            sim.seed_rng(5)
            sim.run_sample(np.ones(784), S, lut, tr, np.zeros(N), spk, sim.R_POSTWIN, False, P, ctr, x, y, last, active)
            out.append((ctr[sim.C_OUT], ctr[sim.C_RD], ctr[sim.C_RDG]))
        self.assertGreater(out[0][0], 0)                    # offset kept: 784 inputs at 0.5 pass the threshold
        self.assertEqual(out[1][0], 0)                      # offset removed: weights are all 0
        self.assertGreater(out[1][1], 0)
        self.assertAlmostEqual(out[1][2], out[1][1] * N * 0.5, places=6)  # reads still counted on g/g_max = 0.5

    def test_window_device_flag_sets_offset_and_scale(self):
        base = devtable.window_device(0.4, 0.1, 1.5, 0.1, 1.5, 20, 20)
        free = devtable.window_device(0.4, 0.1, 1.5, 0.1, 1.5, 20, 20, offset_free=True)
        self.assertNotIn("woff", base)
        self.assertFalse(base["meta"]["offset_free"])
        self.assertTrue(free["meta"]["offset_free"])
        self.assertAlmostEqual(free["woff"], 0.4, places=15)
        self.assertAlmostEqual(free["wscale"], 1 / 0.6, places=15)
        self.assertTrue(np.array_equal(base["lut"], free["lut"]) and np.array_equal(base["tr"], free["tr"]))  # same device

    def test_anchor_flag_keeps_tables_and_changes_the_tag_and_the_file_name(self):
        a, b = anchors.anchor("HZO"), anchors.anchor("HZO", offset_free=True)
        self.assertEqual(b["tag"], a["tag"] + "_nooff")
        self.assertTrue(np.array_equal(a["lut"], b["lut"]) and np.array_equal(a["tr"], b["tr"]))
        self.assertEqual((a["npp"], a["npd"]), (b["npp"], b["npd"]))
        self.assertAlmostEqual(b["woff"], 17e6 / 45e6, places=12)  # g_min / g_max = LRS / HRS
        ja, jb = anchors.device_json(a), anchors.device_json(b)
        self.assertEqual(ja["write"], jb["write"])
        self.assertEqual(ja["read"], jb["read"])
        self.assertIn("offset-free", jb["name"])
        self.assertNotIn("offset-free", ja["name"])
        self.assertEqual(jb["table"]["tag"], b["tag"])
        self.assertEqual(anchors.resolve("anchor-nooff:HZO:1.2")["tag"], "window_HZO_sf1.2_pd1.2_nooff")
        self.assertEqual(anchors.resolve("anchor:HZO:1.2")["tag"], "window_HZO_sf1.2_pd1.2")

    def test_run_with_an_offset_free_device_is_deterministic_and_differs_from_the_kept_offset(self):
        dev_a, dev_b = anchors.anchor("HZO"), anchors.anchor("HZO", offset_free=True)
        kw = dict(N=20, n_train=200, ckpts=[200], n_lab=100, n_test=100, **PK)
        ra = exp.run(data(), sim.R_POSTWIN, 1, device=dev_a, **kw)[0][-1]
        rb = exp.run(data(), sim.R_POSTWIN, 1, device=dev_b, **kw)[0][-1]
        rb2 = exp.run(data(), sim.R_POSTWIN, 1, device=dev_b, **kw)[0][-1]
        for r in (ra, rb, rb2):
            r.pop("secs")
        self.assertEqual(rb, rb2)
        self.assertNotEqual(ra["dev_tag"], rb["dev_tag"])
        self.assertNotEqual((ra["pulses_ltp"], ra["out_spikes"]), (rb["pulses_ltp"], rb["out_spikes"]))


class TestWindowDevice(unittest.TestCase):
    def test_table_follows_the_window_recursion(self):
        gmin, a_p, g_p, a_d, g_d = 0.2, 0.05, 1.7, 0.06, 0.5
        dev = devtable.window_device(gmin, a_p, g_p, a_d, g_d, 60, 40)
        up = devtable.trace_curve(dev, "ltp", 150)
        dn = devtable.trace_curve(dev, "ltd", 150)
        w = 0.0
        for n in range(1, 151):
            w += a_p * (1 - w) ** g_p
            self.assertAlmostEqual((up[n] - gmin) / (1 - gmin), w, delta=2e-3, msg=f"LTP pulse {n}")
        w = 1.0
        for n in range(1, 151):
            w = max(w - a_d * w ** g_d, 0.0)
            self.assertAlmostEqual((dn[n] - gmin) / (1 - gmin), w, delta=2e-3, msg=f"LTD pulse {n}")

    def test_window_shapes_the_step_and_closes_the_ends(self):
        dev = devtable.window_device(0.1, 0.05, 2.0, 0.05, 2.0, 50, 50)
        tr, lut = dev["tr"], dev["lut"]
        M = len(lut)
        self.assertEqual((int(tr[1, M - 1]), int(tr[0, 0])), (M - 1, 0))      # no pulse leaves the window
        self.assertTrue(np.all(tr[1] >= np.arange(M)) and np.all(tr[0] <= np.arange(M)))
        mid, end = M // 2, int(0.95 * M)
        self.assertGreater(tr[1, mid] - mid, 3 * (tr[1, end] - end))           # LTP step shrinks towards the top
        self.assertGreater(mid - tr[0, mid], 3 * (int(0.05 * M) - tr[0, int(0.05 * M)]))  # LTD step shrinks towards the bottom

    def test_window_device_validates_its_inputs(self):
        for bad in (dict(gmin=0.0), dict(gmin=1.0), dict(a_p=0.0), dict(g_d=-1.0), dict(npp=0.5), dict(fine=10)):
            kw = dict(gmin=0.1, a_p=0.05, g_p=1.0, a_d=0.05, g_d=1.0, npp=20, npd=20, fine=1024)
            kw.update(bad)
            with self.assertRaises(ValueError, msg=bad):
                devtable.window_device(kw["gmin"], kw["a_p"], kw["g_p"], kw["a_d"], kw["g_d"], kw["npp"], kw["npd"], kw["fine"])

    def test_anchor_numbers_follow_table_1_and_the_stated_conventions(self):
        t = anchors.GARG2025_TABLE1  # printed values of Table 1, typed in again here so an accidental edit shows up
        self.assertEqual(t["TiO2"], dict(alpha_p=0.678, alpha_d=0.762, th_p=1.432, th_d=1.563, gamma_p=1.68, gamma_d=1.583, hrs=15e3, lrs=2e3, sf_pd=1.057))
        self.assertEqual(t["HZO"], dict(alpha_p=1.159, alpha_d=0.549, th_p=0.411, th_d=0.387, gamma_p=1.067, gamma_d=1.684, hrs=45e6, lrs=17e6, sf_pd=1.2))
        self.assertEqual(t["CMO-HfO2"], dict(alpha_p=0.96, alpha_d=1.27, th_p=0.8, th_d=0.85, gamma_p=1.017, gamma_d=0.5, hrs=4e3, lrs=1e3, sf_pd=1.0))
        d = anchors.anchor("TiO2", sf=1.05)
        m = d["meta"]
        sf_d = 1.05 * 1.057                                                           # depression scale = sf * sf_pd (Table 1)
        self.assertAlmostEqual(m["gmin_ratio"], 2e3 / 15e3, places=12)               # g_min / g_max = LRS / HRS
        self.assertAlmostEqual(m["a_p"], np.exp(0.678 * 1.432 * 0.05) - 1, places=12)  # a = exp(alpha theta (s - 1)) - 1
        self.assertAlmostEqual(m["a_d"], np.exp(0.762 * 1.563 * (sf_d - 1)) - 1, places=12)
        self.assertAlmostEqual(m["sf_d"], sf_d, places=12)
        self.assertAlmostEqual(d["npp"], 1 / (m["a_p"] * 0.5 ** 1.68), places=9)       # calibrated at the middle of the window
        self.assertAlmostEqual(d["npd"], 1 / (m["a_d"] * 0.5 ** 1.583), places=9)
        self.assertAlmostEqual(d["phys"]["v_ltp_V"], 1.05 * 1.432, places=12)
        self.assertAlmostEqual(d["phys"]["v_ltd_V"], sf_d * 1.563, places=12)          # LTD voltage uses sf_d and its own threshold
        self.assertAlmostEqual(d["phys"]["g_max_S"], 1 / 2e3, places=15)
        self.assertEqual(d["tag"], "window_TiO2_sf1.05_pd1.057")
        # sf_pd = 1 is the equal-scale device of the first version of this code and keeps its old tag, so old results stay identifiable
        old = anchors.anchor("TiO2", sf=1.05, sf_pd=1.0)
        self.assertEqual(old["tag"], "window_TiO2_sf1.05")
        self.assertAlmostEqual(old["meta"]["a_d"], np.exp(0.762 * 1.563 * 0.05) - 1, places=12)
        self.assertAlmostEqual(old["phys"]["v_ltd_V"], 1.05 * 1.563, places=12)
        self.assertGreater(m["a_d"], 2 * old["meta"]["a_d"])
        h = anchors.anchor("HZO", sf=1.05)                                             # HZO: sf_pd = 1.2
        self.assertAlmostEqual(h["meta"]["a_d"], np.exp(0.549 * 0.387 * (1.05 * 1.2 - 1)) - 1, places=12)
        self.assertEqual(anchors.anchor("CMO-HfO2")["tag"], "window_CMO-HfO2_sf1.05")  # sf_pd = 1: unchanged by the correction
        with self.assertRaises(ValueError):
            anchors.anchor("TiO2", sf=1.0)
        with self.assertRaisesRegex(ValueError, r"sf \* sf_pd = 0\.945 must be above 1"):
            anchors.anchor("TiO2", sf=1.05, sf_pd=0.9)                                # LTD pulse below its threshold
        with self.assertRaisesRegex(ValueError, r"sf \* sf_pd = 1 must be above 1"):
            anchors.anchor("TiO2", sf=2.0, sf_pd=0.5)                                 # exactly at the threshold: does nothing
        with self.assertRaises(ValueError):
            anchors.anchor("Si")
        self.assertEqual(anchors.resolve("anchor:HZO:1.2")["tag"], "window_HZO_sf1.2_pd1.2")
        self.assertEqual(anchors.resolve("anchor:HZO:1.2:1")["tag"], "window_HZO_sf1.2")
        self.assertEqual(anchors.resolve("anchor:TiO2")["tag"], "window_TiO2_sf1.05_pd1.057")
        with self.assertRaises(ValueError):
            anchors.resolve("anchor:HZO:1.2:1:7")

    def test_anchor_device_file_is_accepted_and_priced_by_hand(self):
        import energy_model as em
        d = anchors.anchor("CMO-HfO2")
        dev = em.load_device(anchors.device_json(d))
        self.assertEqual(dev["table"]["kind"], "window")
        self.assertEqual(dev["table"]["tag"], "window_CMO-HfO2_sf1.05")
        j = anchors.device_json(d)
        self.assertAlmostEqual(j["write"]["ltp"]["v_V"] ** 2 * j["write"]["ltp"]["t_s"] * j["write"]["ltp"]["g_max_S"],
                               (1.05 * 0.8) ** 2 * 200e-9 * 1e-3, places=18)       # Joule energy of a pulse at g_max
        self.assertAlmostEqual(j["write"]["ltd"]["v_V"] ** 2 * j["write"]["ltd"]["t_s"] * j["write"]["ltd"]["g_max_S"],
                               (1.05 * 0.85) ** 2 * 200e-9 * 1e-3, places=18)      # LTD uses its own threshold
        self.assertAlmostEqual(j["read"]["v_read_V"] ** 2 * j["read"]["t_read_s"] * j["read"]["g_max_S"], 0.01 * 200e-9 * 1e-3, places=18)
        jh = anchors.device_json(anchors.anchor("HZO", sf=1.2))                      # sf_pd = 1.2: LTD pulse at 1.2 * 1.2 * theta_d
        self.assertAlmostEqual(jh["write"]["ltd"]["v_V"], 1.2 * 1.2 * 0.387, places=12)
        self.assertAlmostEqual(jh["write"]["ltp"]["v_V"], 1.2 * 0.411, places=12)
        self.assertEqual(jh["table"]["tag"], "window_HZO_sf1.2_pd1.2")
        self.assertIn("sf_pd=1.2", jh["name"])

    def test_anchor_command_line_writes_a_device_file_and_rejects_bad_input(self):
        import subprocess
        import tempfile
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "d.json")
            r = subprocess.run([sys.executable, "-I", os.path.join(here, "anchors.py"), "HZO", "--out", out], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("tag window_HZO_sf1.05_pd1.2 ", r.stdout)
            self.assertEqual(json.load(open(out)), anchors.device_json(anchors.anchor("HZO")))
            r = subprocess.run([sys.executable, "-I", os.path.join(here, "anchors.py"), "HZO", "--sf-pd", "1", "--out", out], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("tag window_HZO_sf1.05 ", r.stdout)
            self.assertEqual(json.load(open(out)), anchors.device_json(anchors.anchor("HZO", sf_pd=1.0)))
            r = subprocess.run([sys.executable, "-I", os.path.join(here, "anchors.py"), "HZO", "--sf-pd", "0.5", "--out", out], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            r = subprocess.run([sys.executable, "-I", os.path.join(here, "anchors.py"), "HZO", "--sf", "1.0", "--out", out], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertTrue(r.stdout.startswith("error:"))

    def test_run_on_a_window_device_records_its_identity(self):
        d = anchors.anchor("TiO2")
        recs, S, _ = exp.run(data(), sim.R_POSTWIN, 2, N=20, n_train=300, ckpts=[300], n_lab=100, n_test=100, device=d, **PK)
        r = recs[-1]
        self.assertEqual((r["lut"], r["dev_kind"], r["dev_tag"], r["dev_nu_ltp"]), ("device", "window", "window_TiO2_sf1.05_pd1.057", None))
        self.assertAlmostEqual(r["dev_gmin"], 2 / 15, places=3)
        self.assertGreater(r["pulses_ltp"], 0)
        self.assertGreaterEqual(r["read_g_sum"], r["int_events"] * r["N"] * r["dev_gmin"] - 1e-3)
        self.assertLessEqual(int(S.max()), len(d["lut"]) - 1)


import math  # noqa: E402

import numba as nb  # noqa: E402


@nb.njit
def _draws(n):
    out = np.zeros(n)
    for i in range(n):
        out[i] = np.random.random()
    return out


def analog_params(dev, **kw):
    P = sim.default_params(**kw)
    an = dev["analog"]
    P[sim.P_KP], P[sim.P_KD], P[sim.P_SFP], P[sim.P_SFD] = an["k_p"], an["k_d"], an["sf_p"], an["sf_d"]
    P[sim.P_GP], P[sim.P_GD] = an["gamma_p"], an["gamma_d"]
    return P


def lif_potential(rise_steps, k, tau=30.0):
    """Potential k steps after the end of the refractory period for an input whose rise takes `rise_steps` steps, by iterating
    v += (I - v) / tau from the reset potential -1, with the constant drive I that crosses threshold halfway through step rise_steps."""
    qt = (1.0 - 1.0 / tau) ** (rise_steps - 0.5)
    drive = (1.0 + qt) / (1.0 - qt)
    v = -1.0
    for _ in range(k):
        v += (drive - v) / tau
    return v


class TestVdspPulse(unittest.TestCase):
    """_apply_analog: one pulse from a pre neuron at a post spike, amplitude |v| sf theta."""

    @classmethod
    def setUpClass(cls):
        cls.dev = anchors.anchor("HZO")  # sf 1.05 for LTP, sf_d = 1.05 * 1.2 = 1.26 for LTD
        cls.P = analog_params(cls.dev)
        cls.top = len(cls.dev["lut"]) - 1

    def pulse(self, s0, v):
        S = np.array([[s0]], np.int16)
        ctr = np.zeros(sim.NCTR)
        sim._apply_analog(S, self.dev["lut"], 0, 0, v, self.P, ctr)
        return int(S[0, 0]), ctr

    def test_full_amplitude_pulse_is_the_table_step(self):
        tr = self.dev["tr"]
        bad = [s0 for s0 in range(self.top + 1) if self.pulse(s0, -1.0)[0] != tr[1, s0] or self.pulse(s0, 1.0)[0] != tr[0, s0]]
        self.assertEqual(bad, [])

    def test_partial_amplitude_step_follows_the_exponential_in_the_overdrive(self):
        s0 = 3000
        full = self.pulse(s0, -1.0)[0] - s0
        part = self.pulse(s0, -0.97)[0] - s0
        an = self.dev["analog"]
        ratio = math.expm1(an["k_p"] * (an["sf_p"] * 0.97 - 1.0)) / math.expm1(an["k_p"] * (an["sf_p"] - 1.0))
        self.assertGreater(full, 300)
        self.assertAlmostEqual(part / full, ratio, delta=0.005)
        self.assertLess(part, full)
        full_d = s0 - self.pulse(s0, 1.0)[0]
        part_d = s0 - self.pulse(s0, 0.9)[0]
        ratio_d = math.expm1(an["k_d"] * (an["sf_d"] * 0.9 - 1.0)) / math.expm1(an["k_d"] * (an["sf_d"] - 1.0))
        self.assertAlmostEqual(part_d / full_d, ratio_d, delta=0.005)

    def test_below_threshold_leaves_the_state_alone_but_is_logged_as_dissipation(self):
        g = self.dev["lut"]
        s, c = self.pulse(3000, -0.95)  # 1.05 * 0.95 = 0.9975 < 1
        self.assertEqual(s, 3000)
        self.assertEqual(list(c[[sim.C_PLTP, sim.C_PLTD, sim.C_OPS, sim.C_EVAL, sim.C_WGP, sim.C_WAP]]), [0.0] * 6)
        self.assertAlmostEqual(c[sim.C_WSP], g[3000] * 0.95 ** 2, places=12)
        self.assertEqual(c[sim.C_WSD], 0.0)
        s, c = self.pulse(3000, 0.79)  # 1.26 * 0.79 = 0.9954 < 1
        self.assertEqual(s, 3000)
        self.assertAlmostEqual(c[sim.C_WSD], g[3000] * 0.79 ** 2, places=12)
        self.assertEqual(c[sim.C_WSP], 0.0)
        s, c = self.pulse(3000, 0.0)
        self.assertEqual((s, c.sum()), (3000, 0.0))

    def test_threshold_is_one_over_sf_on_each_side(self):
        # just above the threshold the step is below half a grid point and the state stalls, so look at the counters
        for v, key, other in ((-0.9524, sim.C_PLTP, sim.C_WSP), (0.7940, sim.C_PLTD, sim.C_WSD)):  # 1.05 * 0.9524, 1.26 * 0.7940 > 1
            c = self.pulse(3000, v)[1]
            self.assertEqual((c[key], c[other]), (1.0, 0.0), v)
        for v, key, other in ((-0.9523, sim.C_PLTP, sim.C_WSP), (0.7930, sim.C_PLTD, sim.C_WSD)):  # 1.05 * 0.9523, 1.26 * 0.7930 < 1
            c = self.pulse(3000, v)[1]
            self.assertEqual((c[key], c[other] > 0), (0.0, True), v)

    def test_polarity_negative_potentiates_positive_depresses(self):
        self.assertGreater(self.pulse(3000, -1.0)[0], 3000)
        self.assertLess(self.pulse(3000, 1.0)[0], 3000)

    def test_switching_pulse_counters(self):
        g = self.dev["lut"]
        s, c = self.pulse(3000, -0.97)
        self.assertGreater(s, 3000)
        self.assertEqual([c[sim.C_PLTP], c[sim.C_SLTP], c[sim.C_PLTD], c[sim.C_SLTD], c[sim.C_OPS], c[sim.C_EVAL]], [1, 1, 0, 0, 1, 1])
        self.assertAlmostEqual(c[sim.C_WGP], g[3000], places=12)
        self.assertAlmostEqual(c[sim.C_WAP], g[3000] * 0.97 ** 2, places=12)
        self.assertEqual((c[sim.C_WGD], c[sim.C_WAD], c[sim.C_WSP], c[sim.C_WSD]), (0.0, 0.0, 0.0, 0.0))
        s, c = self.pulse(3000, 0.9)
        self.assertLess(s, 3000)
        self.assertEqual([c[sim.C_PLTD], c[sim.C_SLTD], c[sim.C_PLTP], c[sim.C_SLTP]], [1, 1, 0, 0])
        self.assertAlmostEqual(c[sim.C_WGD], g[3000], places=12)
        self.assertAlmostEqual(c[sim.C_WAD], g[3000] * 0.81, places=12)

    def test_a_pulse_at_the_end_of_the_window_counts_as_a_pulse_but_not_a_step(self):
        s, c = self.pulse(self.top, -1.0)
        self.assertEqual(s, self.top)
        self.assertEqual([c[sim.C_PLTP], c[sim.C_SLTP]], [1, 0])
        s, c = self.pulse(0, 1.0)
        self.assertEqual(s, 0)
        self.assertEqual([c[sim.C_PLTD], c[sim.C_SLTD]], [1, 0])


class TestLifInputsAndVdspNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = anchors.anchor("HZO")

    def run_pixels(self, p, s0, rule, T=10, psp=1 / 20, vth=0.1, learn=True, enc=1, seed=0):
        n = len(p)
        S = np.array(s0, np.int16).reshape(n, 1)
        P = analog_params(self.dev, P_T=T, P_PSP=psp, P_VTH=vth, P_ENC=enc)
        spk = np.zeros(1, np.int64)
        x, y = np.zeros(n), np.zeros(1)
        last, active = np.zeros(n, np.int64), np.zeros(n, np.int64)
        ctr = np.zeros(sim.NCTR)
        sim.seed_rng(seed)
        sim.run_sample(np.array(p), S, self.dev["lut"], self.dev["tr"], np.zeros(1), spk, rule, learn, P, ctr, x, y, last, active)
        return S[:, 0].astype(int), ctr, spk

    def test_post_spike_pulses_match_an_independent_lif_oracle(self):
        """Four input pixels (periods set by 1 / (p psp) with 5 refractory steps) with random phases; pixel 0 completes its
        cycle on the last step of the sample and makes the output neuron fire there. The expected potential of every pixel at
        that moment comes from iterating the leaky integrate-and-fire recursion, and the expected pulse from its sign and size.
        The seeds cover the four cases: LTP at the reset potential, LTP below threshold, LTD above threshold, LTD below it."""
        lut, an = self.dev["lut"], self.dev["analog"]
        fine = len(lut) - 1
        p = [1.0, 0.5, 0.2, 0.1]
        s0 = [100, 5000, 9000, 12000]
        seen = set()
        for seed in (2, 3, 11, 16, 28):
            sim.seed_rng(seed)
            r = _draws(4)
            geo = []
            for pi, rd in zip(p, r):
                kr = max(1, int(1 / (pi / 20) - 5 + 0.5))
                geo.append((kr, kr + 5, int(rd * (kr + 5))))
            T = geo[0][1] - geo[0][2]
            for kr, per, c in geo[1:]:
                self.assertGreater(per - c - 1, T - 1)  # only pixel 0 spikes, on the last step
            S, ctr, spk = self.run_pixels(p, s0, sim.R_VDSP, T=T, seed=seed)
            self.assertEqual(int(spk[0]), 1, seed)
            exp_S, exp_ctr = list(s0), np.zeros(sim.NCTR)
            for i, (kr, per, c) in enumerate(geo):
                k = c + T - 5
                v = -1.0 if (i == 0 or k <= 0) else lif_potential(kr, k)
                g, w = lut[s0[i]], s0[i] / fine
                if v < 0 and an["sf_p"] * -v > 1:
                    wn = w + math.expm1(an["k_p"] * (an["sf_p"] * -v - 1)) * (1 - w) ** an["gamma_p"]
                    exp_S[i] = int(np.rint(wn * fine))
                    exp_ctr[[sim.C_PLTP, sim.C_OPS, sim.C_EVAL]] += 1
                    exp_ctr[sim.C_SLTP] += exp_S[i] != s0[i]
                    exp_ctr[sim.C_WGP] += g
                    exp_ctr[sim.C_WAP] += g * v * v
                    seen.add("ltp-switch")
                elif v < 0:
                    exp_ctr[sim.C_WSP] += g * v * v
                    seen.add("ltp-below")
                elif an["sf_d"] * v > 1:
                    wn = w - math.expm1(an["k_d"] * (an["sf_d"] * v - 1)) * w ** an["gamma_d"]
                    exp_S[i] = int(np.rint(wn * fine))
                    exp_ctr[[sim.C_PLTD, sim.C_OPS, sim.C_EVAL]] += 1
                    exp_ctr[sim.C_SLTD] += exp_S[i] != s0[i]
                    exp_ctr[sim.C_WGD] += g
                    exp_ctr[sim.C_WAD] += g * v * v
                    seen.add("ltd-switch")
                else:
                    exp_ctr[sim.C_WSD] += g * v * v
                    seen.add("ltd-below")
            self.assertEqual(list(S), exp_S, seed)
            for name in ("C_PLTP", "C_PLTD", "C_SLTP", "C_SLTD", "C_OPS", "C_EVAL"):
                self.assertEqual(ctr[getattr(sim, name)], exp_ctr[getattr(sim, name)], (seed, name))
            for name in ("C_WGP", "C_WGD", "C_WAP", "C_WAD", "C_WSP", "C_WSD"):
                self.assertAlmostEqual(ctr[getattr(sim, name)], exp_ctr[getattr(sim, name)], places=9, msg=(seed, name))
        self.assertEqual(seen, {"ltp-switch", "ltp-below", "ltd-switch", "ltd-below"})

    def test_no_post_spike_no_update_and_no_learning_no_update(self):
        S, ctr, spk = self.run_pixels([1.0, 0.5], [100, 5000], sim.R_VDSP, vth=1e9)
        self.assertEqual(list(S), [100, 5000])
        self.assertEqual(ctr[sim.C_EVAL] + ctr[sim.C_WSD] + ctr[sim.C_WSP] + ctr[sim.C_PLTP], 0.0)
        S, ctr, spk = self.run_pixels([1.0, 0.5], [100, 5000], sim.R_VDSP, learn=False)
        self.assertEqual(list(S), [100, 5000])
        self.assertEqual(ctr[sim.C_PLTP] + ctr[sim.C_WSD], 0.0)

    def test_silent_pixel_is_never_updated_or_charged(self):
        S, ctr, spk = self.run_pixels([1.0, 0.0], [100, 5000], sim.R_VDSP)
        self.assertEqual(S[1], 5000)
        self.assertEqual(ctr[sim.C_WSD] + ctr[sim.C_WSP], 0.0)

    def test_background_potential_programs_silent_inputs_only_when_asked(self):
        lut, an = self.dev["lut"], self.dev["analog"]
        P = analog_params(self.dev, P_T=10, P_PSP=1 / 20, P_VTH=0.1, P_ENC=1, P_VBG=0.9)
        self.assertGreater(an["sf_d"] * 0.9, 1.0)
        S = np.array([[100], [5000]], np.int16)
        spk = np.zeros(1, np.int64)
        ctr = np.zeros(sim.NCTR)
        sim.seed_rng(0)
        sim.run_sample(np.array([1.0, 0.0]), S, lut, self.dev["tr"], np.zeros(1), spk, sim.R_VDSP, True, P, ctr,
                       np.zeros(2), np.zeros(1), np.zeros(2, np.int64), np.zeros(2, np.int64))
        w = 5000 / (len(lut) - 1)
        a = math.expm1(an["k_d"] * (an["sf_d"] * 0.9 - 1.0))
        self.assertEqual(int(S[1, 0]), int(np.rint((w - a * w ** an["gamma_d"]) * (len(lut) - 1))))
        self.assertAlmostEqual(ctr[sim.C_WAD], lut[5000] * 0.81, places=12)
        self.assertEqual(sim.default_params()[sim.P_VBG], 0.0)

    def test_lif_pixel_fires_regularly_with_the_requested_period(self):
        for p, per in ((1.0, 20), (0.5, 40), (0.2, 100)):
            for seed_shift in range(3):  # different phases
                P = analog_params(self.dev, P_T=200, P_PSP=1 / 20, P_VTH=1e9, P_ENC=1)
                S = np.array([[100]], np.int16)
                spk = np.zeros(1, np.int64)
                ctr = np.zeros(sim.NCTR)
                sim.seed_rng(seed_shift)
                sim.run_sample(np.array([p]), S, self.dev["lut"], self.dev["tr"], np.zeros(1), spk, sim.R_POSTWIN, False, P, ctr,
                               np.zeros(1), np.zeros(1), np.zeros(1, np.int64), np.zeros(1, np.int64))
                self.assertIn(ctr[sim.C_IN], (200 // per, 200 // per + 1), (p, seed_shift))

    def test_lif_and_poisson_inputs_have_the_same_mean_rate(self):
        X = data()[0][:150]
        tot = {}
        for enc in (0, 1):
            P = analog_params(self.dev, P_VTH=1e9, P_ENC=enc)
            S = np.zeros((784, 1), np.int16)
            ctr = np.zeros(sim.NCTR)
            sim.seed_rng(3)
            for x in X:
                sim.run_sample(x, S, self.dev["lut"], self.dev["tr"], np.zeros(1), np.zeros(1, np.int64), sim.R_POSTWIN, False, P, ctr,
                               np.zeros(784), np.zeros(1), np.zeros(784, np.int64), np.zeros(784, np.int64))
            tot[enc] = ctr[sim.C_IN]
        self.assertAlmostEqual(tot[1] / tot[0], 1.0, delta=0.06)

    def test_lif_inputs_leave_the_baseline_rules_working(self):
        recs, S, _ = exp.run(data(), sim.R_POSTWIN, 1, N=20, n_train=300, ckpts=[300], n_lab=100, n_test=100,
                             device=anchors.anchor("TiO2"), P_ENC=1, **PK)
        r = recs[-1]
        self.assertEqual(r["enc"], 1)
        self.assertGreater(r["pulses_ltp"], 0)
        self.assertEqual(r["write_ag_sum_ltp"], r["write_g_sum_ltp"])  # a fixed-amplitude pulse has relative amplitude 1
        self.assertEqual((r["write_sub_g_sum_ltp"], r["write_sub_g_sum_ltd"]), (0.0, 0.0))

    def test_vdsp_run_records_amplitude_weighted_energy_counters(self):
        recs, S, _ = exp.run(data(), sim.R_VDSP, 1, N=20, n_train=300, ckpts=[300], n_lab=100, n_test=100,
                             device=anchors.anchor("HZO", sf=1.3), P_ENC=1, **PK)  # wide window: both sides switch at partial amplitude
        r = recs[-1]
        self.assertEqual((r["rule"], r["enc"], r["dev_kind"]), ("vdsp", 1, "window"))
        self.assertGreater(r["pulses_ltp"], 0)
        self.assertGreater(r["pulses_ltd"], 0)
        for side in ("ltp", "ltd"):
            self.assertLess(r["write_ag_sum_" + side], r["write_g_sum_" + side])  # amplitudes are below the maximum
            self.assertGreater(r["write_ag_sum_" + side], 0.0)
            self.assertGreater(r["write_sub_g_sum_" + side], 0.0)
        self.assertEqual(r["pulses_ltp"] + r["pulses_ltd"], r["write_ops"])  # one pulse per update, never rounded to zero
        self.assertLessEqual(r["steps_ltp"], r["pulses_ltp"])

    def test_vdsp_needs_an_analog_window_device_and_lif_inputs(self):
        with self.assertRaisesRegex(ValueError, "analog"):
            exp.run(data(), sim.R_VDSP, 1, N=5, n_train=10, ckpts=[10], n_lab=10, n_test=10, P_ENC=1)
        plain = devtable.window_device(0.1, 0.02, 1.5, 0.02, 1.5, 20.0, 20.0)
        with self.assertRaisesRegex(ValueError, "analog"):
            exp.run(data(), sim.R_VDSP, 1, N=5, n_train=10, ckpts=[10], n_lab=10, n_test=10, device=plain, P_ENC=1)
        with self.assertRaisesRegex(ValueError, "P_ENC=1"):
            exp.run(data(), sim.R_VDSP, 1, N=5, n_train=10, ckpts=[10], n_lab=10, n_test=10, device=self.dev)

    def test_result_checker_accepts_real_runs_and_rejects_inconsistent_amplitude_sums(self):
        import subprocess
        import tempfile
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        dev = anchors.anchor("HZO", sf=1.3)
        files = {}
        for rule in (sim.R_VDSP, sim.R_POSTWIN):
            recs, _, _ = exp.run(data(), rule, 1, N=10, n_train=240, ckpts=list(range(20, 241, 20)), n_lab=50, n_test=50,
                                 device=dev, P_ENC=1, **PK)
            for r in recs:
                r.update(ep=0.01, em_ratio=0.5, eh=0.0)
            files[rule] = recs

        def check(recs):
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, "r.jsonl")
                with open(path, "w") as fh:
                    fh.write("".join(json.dumps(r) + "\n" for r in recs))
                return subprocess.run([sys.executable, "-I", os.path.join(here, "check_device_results.py"), path, "anchor:HZO:1.3"],
                                      capture_output=True, text=True).returncode

        def tampered(recs, **kw):
            out = [dict(r) for r in recs]
            out[5].update(kw)
            return out

        for rule in files:
            self.assertEqual(check(files[rule]), 0, rule)
        both = files[sim.R_VDSP] + files[sim.R_POSTWIN]
        self.assertEqual(check(both), 0)
        self.assertEqual(check([r for r in both if r["samples"] <= 200]), 0)           # 10 checkpoints per run is complete too
        self.assertEqual(check(both[:-1]), 1)                                          # one run one checkpoint short
        self.assertEqual(check(both[:12] + both[13:]), 1)                              # a missing checkpoint in the middle of a run
        v, b = files[sim.R_VDSP], files[sim.R_POSTWIN]
        self.assertEqual(check(tampered(v, write_ag_sum_ltp=v[5]["write_g_sum_ltp"] + 1.0)), 1)   # weighted sum above the plain sum
        self.assertEqual(check(tampered(v, write_sub_g_sum_ltd=-1.0)), 1)                          # negative dissipation
        self.assertEqual(check(tampered(b, write_ag_sum_ltd=b[5]["write_g_sum_ltd"] * 0.5)), 1)   # full-amplitude rule: sums must agree
        self.assertEqual(check(tampered(b, write_sub_g_sum_ltp=1.0)), 1)                          # only vdsp has sub-threshold pulses

    def test_apply_device_copies_every_programming_parameter(self):
        d = anchors.anchor("HZO", sf=1.1)
        P = sim.default_params()
        exp.apply_device(P, d)
        an = d["analog"]
        self.assertEqual([P[sim.P_NPP], P[sim.P_NPD]], [d["npp"], d["npd"]])
        self.assertEqual([P[sim.P_KP], P[sim.P_KD], P[sim.P_SFP], P[sim.P_SFD]], [an["k_p"], an["k_d"], an["sf_p"], an["sf_d"]])
        self.assertEqual([P[sim.P_GP], P[sim.P_GD]], [1.067, 1.684])
        self.assertEqual([P[sim.P_WOFF], P[sim.P_WSC]], [0.0, 1.0])
        P = sim.default_params()
        exp.apply_device(P, anchors.anchor("TiO2", offset_free=True))
        self.assertAlmostEqual(P[sim.P_WOFF], 2 / 15, places=12)
        self.assertAlmostEqual(P[sim.P_WSC], 1 / (1 - 2 / 15), places=12)

    def test_analog_block_of_a_window_device(self):
        an = anchors.anchor("HZO", sf=1.1)["analog"]
        self.assertAlmostEqual(an["k_p"], 1.159 * 0.411, places=12)
        self.assertAlmostEqual(an["k_d"], 0.549 * 0.387, places=12)
        self.assertAlmostEqual(an["sf_p"], 1.1, places=12)
        self.assertAlmostEqual(an["sf_d"], 1.1 * 1.2, places=12)
        self.assertEqual((an["gamma_p"], an["gamma_d"]), (1.067, 1.684))
        self.assertNotIn("analog", devtable.window_device(0.1, 0.02, 1.5, 0.02, 1.5, 20.0, 20.0))
        for bad in ({"k_p": 1.0, "k_d": 1.0, "sf_p": 1.1}, {"k_p": 1.0, "k_d": 0.0, "sf_p": 1.1, "sf_d": 1.1}):
            with self.assertRaisesRegex(ValueError, "analog"):
                devtable.window_device(0.1, 0.02, 1.5, 0.02, 1.5, 20.0, 20.0, analog=bad)



class TestHeldOutValidation(unittest.TestCase):
    """exp.run(n_val > 0): a validation set that is never trained on, and a test set that can be left unscored."""

    @classmethod
    def setUpClass(cls):
        cls.dev = anchors.anchor("HZO")

    def run_small(self, **kw):
        base = dict(N=6, n_train=40, ckpts=[20, 40], n_lab=30, device=self.dev, **PK)
        base.update(kw)
        return exp.run(data(), sim.R_POSTWIN, 3, **base)[0]

    def test_split_is_fixed_disjoint_and_sized(self):
        pool, hold = exp.holdout_split(60000)
        pool2, hold2 = exp.holdout_split(60000)
        self.assertEqual((len(pool), len(hold)), (50000, exp.HOLDOUT))
        self.assertTrue(np.array_equal(pool, pool2) and np.array_equal(hold, hold2))
        self.assertEqual(len(set(pool.tolist()) | set(hold.tolist())), 60000)
        self.assertFalse(set(pool.tolist()) & set(hold.tolist()))

    def test_training_never_sees_a_held_out_image(self):
        Xtr = data()[0]
        _, hold = exp.holdout_split(len(Xtr))
        held = {Xtr[i].tobytes() for i in hold}
        seen = []
        orig = sim.train_chunk

        def spy(X, *a, **k):
            seen.extend(x.tobytes() for x in X)
            return orig(X, *a, **k)

        sim.train_chunk = spy
        try:
            self.run_small(n_val=20, n_test=20)
        finally:
            sim.train_chunk = orig
        self.assertEqual(len(seen), 40)
        self.assertFalse(set(seen) & held)

    def test_validation_set_is_the_first_n_val_held_out_images(self):
        Xtr, ytr = data()[0], data()[1]
        _, hold = exp.holdout_split(len(Xtr))
        seen = []
        orig = sim.evaluate_multi

        def spy(S, lut, tr, theta, P, rule, Xlab, ylab, sets):
            seen.append(sets[0])
            return orig(S, lut, tr, theta, P, rule, Xlab, ylab, sets)

        sim.evaluate_multi = spy
        try:
            self.run_small(n_val=20, n_test=0)
        finally:
            sim.evaluate_multi = orig
        Xv, yv = seen[0]
        self.assertTrue(np.array_equal(Xv, Xtr[hold[:20]]) and np.array_equal(yv, ytr[hold[:20]]))

    def test_labelling_images_are_training_images(self):
        # the first n_lab images of a run's order come from the pool, never from the held-out part
        Xtr, ytr = data()[0], data()[1]
        pool, hold = exp.holdout_split(len(Xtr))
        rng = np.random.default_rng(3)
        rng.integers(0, 2, size=(784, 6))  # same draw order as exp.run before the permutation
        order = pool[rng.permutation(len(pool))]
        self.assertFalse(set(order[:30].tolist()) & set(hold.tolist()))

    def test_fields_and_test_set_can_be_skipped(self):
        both = self.run_small(n_val=20, n_test=20)
        val_only = self.run_small(n_val=20, n_test=0)
        legacy = self.run_small(n_test=20)
        for r in both:
            self.assertIsNotNone(r["acc"])
            self.assertIsNotNone(r["acc_val"])
            self.assertEqual((r["n_lab"], r["n_val"], r["n_test"]), (30, 20, 20))
        for r in val_only:
            self.assertIsNone(r["acc"])
            self.assertIsNotNone(r["acc_val"])
            self.assertEqual((r["n_val"], r["n_test"]), (20, 0))
        for r in legacy:
            self.assertIsNone(r["acc_val"])
            self.assertEqual(r["n_val"], 0)
        # same split, same seed: up to the first checkpoint (before any scoring pass has advanced the noise stream) skipping the
        # test set changes nothing; afterwards the two runs draw different spike noise, so later checkpoints are not comparable
        a, b = both[0], val_only[0]
        self.assertEqual((a["acc_val"], a["in_spikes"], a["pulses_ltp"]), (b["acc_val"], b["in_spikes"], b["pulses_ltp"]))
        with self.assertRaisesRegex(ValueError, "nothing to evaluate"):
            self.run_small(n_val=0, n_test=0)
        with self.assertRaisesRegex(ValueError, "n_val"):
            self.run_small(n_val=exp.HOLDOUT + 1)

    def test_evaluate_multi_matches_evaluate_on_each_set(self):
        X, y, Xe, ye = data()
        S = np.random.default_rng(0).integers(0, 6, size=(784, 6)).astype(np.int16)
        theta = np.zeros(6)
        P = sim.default_params(**PK)
        lut, tr = self.dev["lut"], self.dev["tr"]
        exp.apply_device(P, self.dev)

        def fresh():
            sim.seed_rng(5)
            return S.copy()

        one = sim.evaluate(fresh(), lut, tr, theta, P, sim.R_POSTWIN, X[:30], y[:30], Xe[:25], ye[:25])
        res, hist = sim.evaluate_multi(fresh(), lut, tr, theta, P, sim.R_POSTWIN, X[:30], y[:30], [(Xe[:25], ye[:25]), (Xe[25:50], ye[25:50])])
        self.assertEqual(res[0], one[:3])
        self.assertTrue(np.array_equal(hist, one[3]))
        self.assertEqual(len(res), 2)
        sim.seed_rng(5)
        S2 = S.copy()
        second = sim.evaluate(S2, lut, tr, theta, P, sim.R_POSTWIN, X[:30], y[:30], Xe[:25], ye[:25])  # the RNG advances: not the same draws
        self.assertEqual(second[:3], one[:3])  # deterministic given the seed


class TestSweepGrids(unittest.TestCase):
    """The grids that read a JSON list of configurations: seeds, sizes, evaluation sizes and the dense checkpoint schedule."""

    CFG = [[5, 0, 0, 0, {"P_VTH": 12}], [5, 0, 0, 0, {"P_VTH": 16, "P_VBG": 0.99}], [11, 0.02, 0.5, 0]]

    def setUp(self):
        import tempfile
        import sweep
        self.sweep = sweep
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "cfg.json")
        with open(self.path, "w") as fh:
            json.dump(self.CFG, fh)

    def tearDown(self):
        self.tmp.cleanup()

    def test_ns2_is_a_one_seed_validation_only_dense_screen(self):
        T = self.sweep.grid("ns2:" + self.path)
        self.assertEqual(len(T), 3)
        for t in T:
            rule, ep, ratio, eh, seed, N, n_train, ncp, nst, nonlin, pe = t
            self.assertEqual((seed, N, n_train, ncp), (21, 400, 20000, len(self.sweep.EARLY_CKPTS)))
            self.assertEqual((pe["n_lab"], pe["n_val"], pe["n_test"]), (5000, 5000, 0))
            self.assertEqual(pe["ckpts"], self.sweep.EARLY_CKPTS)
        self.assertEqual(T[0][10]["P_VTH"], 12)
        self.assertEqual(T[1][10]["P_VBG"], 0.99)
        self.assertEqual(T[2][0], 11)

    def test_nf2_and_e1_keep_their_seeds_and_evaluation_sizes(self):
        T = self.sweep.grid("nf2:" + self.path)
        self.assertEqual(sorted({t[4] for t in T}), [21, 22, 23, 24, 25])
        self.assertEqual(len(T), 15)
        self.assertTrue(all(t[5] == 400 and t[10]["n_test"] == 10000 and t[10]["ckpts"] == self.sweep.EARLY_CKPTS for t in T))
        T = self.sweep.grid("e1:" + self.path)
        self.assertEqual(sorted({t[4] for t in T}), [11, 12, 13, 14, 15])
        self.assertTrue(all(t[5] == 100 and "n_test" not in t[10] and t[10]["ckpts"] == self.sweep.EARLY_CKPTS for t in T))
        self.assertEqual(self.sweep.EARLY_CKPTS[0], 500)
        self.assertEqual(self.sweep.EARLY_CKPTS[-1], 20000)

    def test_nf3_is_nf2_with_the_second_batch_of_seeds_and_nothing_else_changed(self):
        T2 = self.sweep.grid("nf2:" + self.path)
        T3 = self.sweep.grid("nf3:" + self.path)
        self.assertEqual(sorted({t[4] for t in T3}), [26, 27, 28, 29, 30])
        self.assertEqual(len(T3), len(T2))
        for a, b in zip(T2, T3):
            self.assertEqual(b[:4], a[:4])
            self.assertEqual(b[4], a[4] + 5)
            self.assertEqual(b[5:], a[5:])  # N, samples, checkpoints, evaluation sizes, device-independent overrides
        self.assertTrue(all(t[5] == 400 and t[6] == 20000 and t[10]["n_test"] == 10000 for t in T3))

    def test_dense_schedule_is_pinned(self):
        # the schedule is part of the method: it fixes the interpolation error at 70% and above, and it moves the RNG trajectories
        self.assertEqual(self.sweep.EARLY_CKPTS, [500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7500, 10000, 12500, 15000, 20000])

    def test_split_vdsp_separates_schemes_and_never_mixes_them(self):
        import split_vdsp
        rows = [
            {"rule": "vdsp", "variant": None, "samples": 1},
            {"rule": "vdsp", "variant": "P_VBG0.99_P_VTH16", "samples": 2},
            {"rule": "vdsp", "variant": "P_VTH16", "samples": 3},
            {"rule": "postwin", "variant": None, "samples": 4},
            {"rule": "oja", "variant": "P_VBG0.99", "samples": 5},
        ]
        self.assertEqual([split_vdsp.scheme(r) for r in rows], ["paper", "hold", "paper", "lif", "lif"])
        src = os.path.join(self.tmp.name, "mixed.jsonl")
        with open(src, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
        prefix = os.path.join(self.tmp.name, "out")
        self.assertEqual(split_vdsp.split(src, prefix), {"paper": 2, "hold": 1, "lif": 2})
        for k, want in (("paper", [1, 3]), ("hold", [2]), ("lif", [4, 5])):
            with open(f"{prefix}_{k}.jsonl") as fh:
                self.assertEqual([json.loads(l)["samples"] for l in fh], want)

    def test_overrides_are_labelled_but_run_keys_are_not(self):
        self.assertEqual(self.sweep.variant({"P_VTH": 16, "P_VBG": 0.99, "ckpts": [1]}), "P_VBG0.99_P_VTH16")
        self.assertIsNone(self.sweep.variant({"n_val": 5, "ckpts": [1]}))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + sys.argv[1:], verbosity=2)
