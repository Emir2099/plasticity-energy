"""Tests for the labelled (three-factor gated) rule, rule 6 of sim.py. Run: python3 -I tests/test_gated.py   (MNIST_DIR env var points at the idx files;
only the last test class needs the data). The first classes use a hand-built network of two inputs and 10 or 20 outputs on a 3-state device
(g/g_max 0.5, 0.75, 1.0) with 8 pulses per unit weight, so every pulse count below is computed by hand and exact."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402

import exp  # noqa: E402
import sim  # noqa: E402

MNIST_DIR = os.environ.get("MNIST_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mnist"))
LUT, TR = np.array([0.5, 0.75, 1.0]), sim.linear_transitions(3)


def make_net(N, states):
    """Two inputs. `states` maps (input, output) to the state of that synapse; every other synapse is at state 0 except the
    silent input 1 of the winner, which the caller sets. Input 0 spikes at every step, input 1 never does."""
    S = np.zeros((2, N), np.int16)
    for (i, j), v in states.items():
        S[i, j] = v
    return S


def step(rule, label, S, pg=1.0, seed=0, learn=True, ep=0.5, em=0.5, vth=0.7, theta=None):
    """One sample of one time step (P_T = 1): input 0 spikes, the output neuron with the largest margin fires, the rule runs.
    Returns the counters and the new state matrix (S is not modified)."""
    N = S.shape[1]
    S = S.copy()
    P = sim.default_params(P_T=1, P_PSP=1.0, P_VTH=vth, P_THP=0.0, P_EP=ep, P_EM=em, P_NPP=8.0, P_NPD=8.0, P_GATE=pg)
    P[sim.P_LABEL] = float(label)
    spk, x, y = np.zeros(N, np.int64), np.zeros(2), np.zeros(N)
    last, active = np.zeros(2, np.int64), np.zeros(2, np.int64)
    ctr = np.zeros(sim.NCTR, np.float64)
    sim.seed_rng(seed)
    sim.run_sample(np.array([1.0, 0.0]), S, LUT, TR, np.zeros(N) if theta is None else np.array(theta, float), spk, rule, learn, P, ctr, x, y, last, active)
    return ctr, S


# winner is neuron 3 (state 1, weight 0.75, margin 0.05); neuron 5 and every other neuron sit at state 0 (weight 0.5, below threshold)
BASE = {(0, 3): 1, (1, 3): 2, (1, 5): 1}


class TestRuleIds(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((sim.R_GATED, sim.RULE_NAMES[sim.R_GATED]), (6, "gated"))
        self.assertEqual((sim.NCTR, sim.C_ERR, sim.C_GATE), (18, 16, 17))
        self.assertEqual(sim.NPAR, 29)
        P = sim.default_params()
        self.assertEqual((P[sim.P_LABEL], P[sim.P_GATE]), (-1.0, 1.0))


class TestRightClass(unittest.TestCase):
    """Label 3, winner 3."""

    def test_open_gate_runs_the_window_update(self):
        # input 0 spiked inside the window: LTP ep (1 - 0.75) = 0.125, times 8 = exactly 1 pulse (state 1 to 2).
        # input 1 never spiked: LTD em w with w = 1.0: 0.5 times 8 = 4 pulses (state 2 to 0, two of them clipped)
        ctr, S = step(sim.R_GATED, 3, make_net(10, BASE))
        self.assertEqual((ctr[sim.C_OUT], ctr[sim.C_ERR], ctr[sim.C_GATE]), (1, 0, 1))
        self.assertEqual((ctr[sim.C_PLTP], ctr[sim.C_PLTD], ctr[sim.C_OPS], ctr[sim.C_EVAL]), (1, 4, 2, 2))
        self.assertEqual((ctr[sim.C_SLTP], ctr[sim.C_SLTD]), (1, 2))
        self.assertEqual((S[0, 3], S[1, 3]), (2, 0))

    def test_open_gate_is_exactly_rule_1_when_the_class_is_right(self):
        cg, Sg = step(sim.R_GATED, 3, make_net(10, BASE))
        cp, Sp = step(sim.R_POSTWIN, 3, make_net(10, BASE))
        np.testing.assert_array_equal(Sg, Sp)
        np.testing.assert_array_equal(cg[:16], cp[:16])

    def test_depression_uses_em_not_ep(self):
        # ep = 0.5 and em = 0.25 (the other tests use ep = em): input 1 now loses em w = 0.25 * 1.0 = 0.25, times 8 = 2 pulses (state 2 to 0)
        ctr, S = step(sim.R_GATED, 3, make_net(10, BASE), em=0.25)
        self.assertEqual((ctr[sim.C_PLTP], ctr[sim.C_PLTD], ctr[sim.C_OPS], ctr[sim.C_EVAL]), (1, 2, 2, 2))
        self.assertEqual((S[0, 3], S[1, 3]), (2, 0))
        cp, Sp = step(sim.R_POSTWIN, 3, make_net(10, BASE), em=0.25)
        np.testing.assert_array_equal(S, Sp)
        np.testing.assert_array_equal(ctr[:16], cp[:16])

    def test_closed_gate_writes_nothing(self):
        ctr, S = step(sim.R_GATED, 3, make_net(10, BASE), pg=0.0)
        self.assertEqual((ctr[sim.C_OUT], ctr[sim.C_ERR], ctr[sim.C_GATE]), (1, 0, 0))
        self.assertEqual((ctr[sim.C_PLTP], ctr[sim.C_PLTD], ctr[sim.C_OPS], ctr[sim.C_EVAL]), (0, 0, 0, 0))
        np.testing.assert_array_equal(S, make_net(10, BASE))

    def test_gate_opens_with_probability_pg(self):
        for pg in (0.25, 0.5, 0.75):
            opened = sum(step(sim.R_GATED, 3, make_net(10, BASE), pg=pg, seed=s)[0][sim.C_GATE] for s in range(400))
            self.assertLess(abs(opened / 400 - pg), 0.08, pg)

    def test_pg_one_never_draws_a_random_number(self):
        # with pg = 1 two different seeds give the same writes even though stochastic rounding exists: the pulse counts are exact here,
        # so the check is that the gate itself never closes
        for s in range(20):
            self.assertEqual(step(sim.R_GATED, 3, make_net(10, BASE), pg=1.0, seed=s)[0][sim.C_GATE], 1)


class TestWrongClass(unittest.TestCase):
    """Label 5, winner 3: the gate opens whatever pg is."""

    def check(self, pg):
        ctr, S = step(sim.R_GATED, 5, make_net(10, BASE), pg=pg)
        self.assertEqual((ctr[sim.C_OUT], ctr[sim.C_ERR], ctr[sim.C_GATE]), (1, 1, 1))
        # winner 3 unlearns input 0 (inside the window): LTD ep w = 0.5 * 0.75 = 0.375, times 8 = 3 pulses (state 1 to 0); input 1 is outside
        # the window and stays. Neuron 5 gets the rule-1 update: input 0 LTP 0.5 * (1 - 0.5) = 0.25, times 8 = 2 pulses (0 to 2);
        # input 1 LTD 0.5 * 0.75 = 0.375, times 8 = 3 pulses (state 1 to 0)
        self.assertEqual((ctr[sim.C_PLTP], ctr[sim.C_PLTD], ctr[sim.C_OPS], ctr[sim.C_EVAL]), (2, 6, 3, 3))
        self.assertEqual((ctr[sim.C_SLTP], ctr[sim.C_SLTD]), (2, 2))
        self.assertEqual((S[0, 3], S[1, 3]), (0, 2))
        self.assertEqual((S[0, 5], S[1, 5]), (2, 0))
        other = np.ones(S.shape, bool)
        other[:, [3, 5]] = False
        np.testing.assert_array_equal(S[other], make_net(10, BASE)[other])

    def test_error_update_uses_ep_for_the_winner_and_em_for_the_teacher(self):
        # ep = 0.5, em = 0.25, neuron 5 has input 1 at state 2 (weight 1.0). The winner (3) loses ep w = 0.375 on input 0: 3 pulses (1 to 0).
        # Teacher 5: input 0 LTP 0.5 * 0.5 = 0.25, 2 pulses (0 to 2); input 1 (outside the window) LTD em w = 0.25, 2 pulses (2 to 0)
        net = make_net(10, {(0, 3): 1, (1, 3): 2, (1, 5): 2})
        ctr, S = step(sim.R_GATED, 5, net, em=0.25)
        self.assertEqual((ctr[sim.C_PLTP], ctr[sim.C_PLTD], ctr[sim.C_OPS], ctr[sim.C_EVAL]), (2, 5, 3, 3))
        self.assertEqual((ctr[sim.C_SLTP], ctr[sim.C_SLTD]), (2, 3))
        self.assertEqual((S[0, 3], S[1, 3], S[0, 5], S[1, 5]), (0, 2, 2, 0))

    def test_gate_always_opens_on_an_error(self):
        for pg in (1.0, 0.3, 0.0):
            self.check(pg)

    def test_teacher_is_the_right_class_neuron_closest_to_threshold(self):
        # N = 20: class 7 holds neurons 7 and 17. Neuron 3 wins with weight 1.0. Neuron 17 (weight 0.75) is closer to threshold 0.7 than
        # neuron 7 (0.5), so it gets the potentiation: input 0 LTP 0.5 (1 - 0.75) = 0.125, times 8 = 1 pulse
        net = make_net(20, {(0, 3): 2, (1, 3): 2, (0, 17): 1})
        ctr, S = step(sim.R_GATED, 7, net)
        self.assertEqual((ctr[sim.C_ERR], S[0, 17], S[0, 7]), (1, 2, 0))
        # swap the two: now neuron 7 is the closer one and neuron 17 stays
        net = make_net(20, {(0, 3): 2, (1, 3): 2, (0, 7): 1})
        ctr, S = step(sim.R_GATED, 7, net)
        self.assertEqual((S[0, 7], S[0, 17]), (2, 0))

    def test_teacher_margin_counts_the_adaptive_threshold(self):
        # N = 20, label 7: neurons 7 (weight 0.75) and 17 (weight 0.5). Neuron 3 wins with weight 1.0. With equal thresholds neuron 7 is closer.
        # Neuron 7 carries an adaptive threshold of 0.4, so its margin is 0.75 - (0.7 + 0.4) = -0.35 against -0.2 for neuron 17: now 17 is the teacher
        net = make_net(20, {(0, 3): 2, (1, 3): 2, (0, 7): 1})
        theta = np.zeros(20)
        theta[7] = 0.4
        ctr, S = step(sim.R_GATED, 7, net, theta=theta)
        self.assertEqual((ctr[sim.C_ERR], S[0, 7], S[0, 17]), (1, 1, 2))

    def test_class_is_the_neuron_index_modulo_ten(self):
        # neuron 13 wins (class 3): label 3 is a right answer, label 13 is not a class at all, label 4 is wrong
        net = make_net(20, {(0, 13): 1, (1, 13): 2})
        self.assertEqual(step(sim.R_GATED, 3, net)[0][sim.C_ERR], 0)
        self.assertEqual(step(sim.R_GATED, 4, net)[0][sim.C_ERR], 1)


class TestGuards(unittest.TestCase):
    def test_training_without_a_label_is_refused(self):
        with self.assertRaises(ValueError):
            step(sim.R_GATED, -1, make_net(10, BASE))
        with self.assertRaises(ValueError):
            step(sim.R_GATED, 10, make_net(10, BASE))

    def test_no_label_is_needed_without_learning(self):
        ctr, S = step(sim.R_GATED, -1, make_net(10, BASE), learn=False)
        self.assertEqual((ctr[sim.C_OUT], ctr[sim.C_PLTP], ctr[sim.C_PLTD], ctr[sim.C_ERR], ctr[sim.C_GATE]), (1, 0, 0, 0, 0))
        np.testing.assert_array_equal(S, make_net(10, BASE))

    def test_train_chunk_lab_hands_over_each_label_and_resets_it(self):
        # two identical samples, labels 3 then 5, homeostasis off: the first is right, the second is an error
        N = 10
        S = make_net(N, BASE)
        P = sim.default_params(P_T=1, P_PSP=1.0, P_VTH=0.7, P_THP=0.0, P_EP=0.5, P_EM=0.5, P_NPP=8.0, P_NPD=8.0)
        # keep the winner the same for both samples: neuron 3 at weight 0.75, and the first sample leaves S[0, 3] at 2 (still the winner)
        ctr = np.zeros(sim.NCTR, np.float64)
        sim.seed_rng(0)
        X = np.array([[1.0, 0.0], [1.0, 0.0]])
        sim.train_chunk_lab(X, np.array([3, 5], np.int64), S, LUT, TR, np.zeros(N), P, sim.R_GATED, ctr)
        self.assertEqual((ctr[sim.C_OUT], ctr[sim.C_ERR], ctr[sim.C_GATE]), (2, 1, 2))
        self.assertEqual(P[sim.P_LABEL], -1.0)
        # sample 1 (label 3) is the right-class update of neuron 3: (S[0,3], S[1,3]) = (2, 0). Sample 2 (label 5) is an error: neuron 3 unlearns
        # input 0 (ep w = 0.5 * 1.0 = 0.5, 4 pulses, state 2 to 0) and the teacher is neuron 5, the only neuron of class 5: input 0 0 to 2,
        # input 1 LTD 0.5 * 0.75 * 8 = 3 pulses, 1 to 0. A neuron of another class must not be touched.
        self.assertEqual((S[0, 3], S[1, 3], S[0, 5], S[1, 5], S[0, 0]), (0, 0, 2, 0, 0))


@unittest.skipUnless(os.path.exists(os.path.join(MNIST_DIR, "train-images-idx3-ubyte.gz")), "needs the MNIST idx files (MNIST_DIR)")
class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = sim.load_mnist(MNIST_DIR)

    def run_small(self, pg, seed=1):
        return exp.run(self.data, sim.R_GATED, seed, N=20, n_train=300, ckpts=[150, 300], n_lab=100, n_test=100,
                       P_VTH=8, P_THP=0.1, P_THDEC=0.999, P_EP=0.01, P_EM=0.005, P_GATE=pg)[0]

    def test_records_carry_the_gate_counters_and_invariants_hold(self):
        for pg in (1.0, 0.3):
            recs = self.run_small(pg)
            self.assertEqual([r["rule"] for r in recs], ["gated", "gated"])
            for r in recs:
                self.assertEqual(r["p_gate"], pg)
                self.assertLessEqual(r["err_events"], r["out_spikes"])
                self.assertLessEqual(r["err_events"], r["gate_open"])
                self.assertLessEqual(r["gate_open"], r["out_spikes"])
                self.assertLessEqual(r["steps_ltp"], r["pulses_ltp"])
                self.assertLessEqual(r["write_ops"], r["pulses_ltp"] + r["pulses_ltd"])
            self.assertGreater(recs[1]["pulses_ltp"], recs[0]["pulses_ltp"])

    def test_gate_counters_mean_what_they_say(self):
        # with pg = 1 every output spike opens the gate, and some of them are right (so errors are fewer than gate openings)
        r = self.run_small(1.0)[-1]
        self.assertEqual(r["gate_open"], r["out_spikes"])
        self.assertGreater(r["err_events"], 0)
        self.assertLess(r["err_events"], r["gate_open"])

    def test_a_closed_gate_cuts_the_writes(self):
        open_, shut = self.run_small(1.0)[-1], self.run_small(0.0)[-1]
        self.assertLess(shut["pulses_ltp"] + shut["pulses_ltd"], open_["pulses_ltp"] + open_["pulses_ltd"])
        self.assertEqual(shut["gate_open"], shut["err_events"])  # with pg = 0 the gate opens only on errors

    def test_result_checker_accepts_real_gated_runs_and_rejects_inconsistent_gate_counters(self):
        import json
        import subprocess
        import tempfile
        import anchors
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        dev = anchors.anchor("HZO", sf=1.3)
        runs = {}
        for pg in (1.0, 0.3, 0.0):
            recs = exp.run(self.data, sim.R_GATED, 1, N=10, n_train=240, ckpts=list(range(40, 241, 40)), n_lab=50, n_test=50, device=dev,
                           P_VTH=8, P_THP=0.1, P_THDEC=0.999, P_EP=0.01, P_EM=0.005, P_GATE=pg)[0]
            for r in recs:
                r.update(ep=0.01, em_ratio=0.5, eh=0.0)
            runs[pg] = recs

        def check(recs):
            with tempfile.TemporaryDirectory() as td:
                path = os.path.join(td, "r.jsonl")
                with open(path, "w") as fh:
                    fh.write("".join(json.dumps(r) + "\n" for r in recs))
                return subprocess.run([sys.executable, "-I", os.path.join(here, "check_device_results.py"), path, "anchor:HZO:1.3"],
                                      capture_output=True, text=True).returncode

        def tampered(recs, k=-1, **kw):
            out = [dict(r) for r in recs]
            out[k].update(kw)
            return out

        for pg, recs in runs.items():
            self.assertEqual(check(recs), 0, pg)
        o, m, c = runs[1.0], runs[0.3], runs[0.0]
        # preconditions that make each tampering below break exactly one rule
        self.assertGreater(m[-2]["err_events"], 0)
        self.assertLess(m[-1]["gate_open"] + 1, m[-1]["out_spikes"])
        self.assertLess(m[-1]["err_events"] + 1, m[-1]["gate_open"])
        self.assertGreater(m[-2]["out_spikes"], m[-1]["gate_open"])
        # 0 < pg < 1: only the general ordering and the monotonicity apply
        self.assertEqual(check(tampered(m, gate_open=m[-1]["out_spikes"] + 1)), 1)        # more openings than output spikes
        self.assertEqual(check(tampered(m, err_events=m[-1]["gate_open"] + 1)), 1)        # more errors than openings
        self.assertEqual(check(tampered(m, k=0, err_events=-1)), 1)                       # negative count
        self.assertEqual(check(tampered(m, err_events=0)), 1)                             # error counter goes back down
        self.assertEqual(check(tampered(m, k=-2, gate_open=m[-2]["out_spikes"])), 1)      # gate counter goes back down
        # the two limits
        self.assertEqual(check(tampered(o, gate_open=o[-1]["out_spikes"] - 1)), 1)        # pg = 1 opens on every output spike
        self.assertEqual(check(tampered(c, gate_open=c[-1]["gate_open"] + 1)), 1)         # pg = 0 opens only on errors

    def test_the_unlabelled_rules_do_not_get_the_extra_fields(self):
        r = exp.run(self.data, sim.R_POSTWIN, 1, N=20, n_train=150, ckpts=[150], n_lab=100, n_test=100,
                    P_VTH=8, P_THP=0.1, P_THDEC=0.999, P_EP=0.01, P_EM=0.005)[0][0]
        self.assertNotIn("err_events", r)
        self.assertNotIn("p_gate", r)


if __name__ == "__main__":
    unittest.main()
