"""Experiment driver for the pilot. Run with: python3 -I src/exp.py <mode> <data_dir> [options]"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import devtable  # noqa: E402
import sim  # noqa: E402

CTR_NAMES = ["in_spikes", "out_spikes", "pulses_ltp", "pulses_ltd", "steps_ltp", "steps_ltd",
             "rule_evals", "write_ops", "int_events", "read_g_sum", "write_g_sum_ltp", "write_g_sum_ltd",
             "write_ag_sum_ltp", "write_ag_sum_ltd", "write_sub_g_sum_ltp", "write_sub_g_sum_ltd"]


def apply_device(P, device):
    """Copy a device's pulse calibration, weight convention and (for the vdsp rule) analog programming into the parameters."""
    P[sim.P_NPP], P[sim.P_NPD] = device["npp"], device["npd"]
    P[sim.P_WOFF], P[sim.P_WSC] = device.get("woff", 0.0), device.get("wscale", 1.0)
    an = device.get("analog")
    if an is not None:
        P[sim.P_KP], P[sim.P_KD], P[sim.P_SFP], P[sim.P_SFD] = an["k_p"], an["k_d"], an["sf_p"], an["sf_d"]
        P[sim.P_GP], P[sim.P_GD] = an["gamma_p"], an["gamma_d"]


HOLDOUT = 10000
HOLDOUT_SEED = 20261108


def holdout_split(n):
    """(training pool, held-out indices): a fixed permutation of range(n), the last HOLDOUT indices are held out."""
    perm = np.random.default_rng(HOLDOUT_SEED).permutation(n)
    return perm[:-HOLDOUT], perm[-HOLDOUT:]


def run(data, rule, seed, N=100, n_states=32, lut_kind="linear", n_train=10000,
        ckpts=None, n_lab=1000, n_test=1000, init_frac=0.3, device=None, n_val=0, **pkw):
    """device: None for the legacy device (n_states levels, one state per pulse, lut_kind 'linear' or 'nonlinear'),
    or a dict from devtable.py. With a device, n_states and lut_kind are ignored.
    n_val > 0 switches on the held-out split: the last HOLDOUT images of a fixed permutation of the training set are never
    trained on and never used to label neurons; the first n_val of them are scored at every checkpoint (acc_val). n_test = 0
    skips the test set (acc is None), so a screen can select configurations without touching it. With n_val = 0 nothing changes."""
    Xtr, ytr, Xte, yte = data
    P = sim.default_params(**pkw)
    if device is None:
        lut = sim.make_lut(n_states, lut_kind)
        tr = sim.linear_transitions(n_states)
        P[sim.P_NPP] = P[sim.P_NPD] = n_states - 1
        dev_tag, lut_name = f"{lut_kind}{n_states}_g0.02", lut_kind
        nu = 0.0 if lut_kind == "linear" else 3.5  # make_lut's fixed curvature for the legacy 'nonlinear' table
        meta = {"kind": "linear" if lut_kind == "linear" else "legacy-nonlinear", "gmin_ratio": 0.02, "nu_ltp": nu,
                "nu_ltd": nu, "pulses_ltp": n_states - 1, "pulses_ltd": n_states - 1}
    else:
        lut, tr = device["lut"], device["tr"]
        apply_device(P, device)
        n_states, lut_name, dev_tag = device["meta"]["n_states"], "device", device["tag"]
        meta = device["meta"]
    if rule == sim.R_VDSP:
        if device is None or device.get("analog") is None:
            raise ValueError("the vdsp rule programs with an analog amplitude and needs a window device from anchors.py")
        if P[sim.P_ENC] != 1:
            raise ValueError("the vdsp rule reads the pre neurons' membrane potential: pass P_ENC=1 (leaky integrate-and-fire inputs)")
    M = len(lut)
    rng = np.random.default_rng(seed)
    sim.seed_rng(seed)
    S = rng.integers(0, int(init_frac * (M - 1)) + 1, size=(784, N)).astype(np.int16)
    S0 = S.copy()
    theta = np.zeros(N)
    ctr = np.zeros(sim.NCTR, np.float64)
    if n_val > 0:
        if n_val > HOLDOUT:
            raise ValueError(f"n_val is at most {HOLDOUT}")
        pool, hold = holdout_split(len(Xtr))
        order = pool[rng.permutation(len(pool))]
        Xv, yv = Xtr[hold[:n_val]], ytr[hold[:n_val]]
    else:
        order = rng.permutation(len(Xtr))
    if n_val == 0 and n_test == 0:
        raise ValueError("nothing to evaluate: n_val and n_test are both 0")
    lab_idx = order[:n_lab]
    Xlab, ylab = Xtr[lab_idx], ytr[lab_idx]
    Xe, ye = Xte[:n_test], yte[:n_test]
    if ckpts is None:
        ckpts = [n_train]
    recs = []
    done = 0
    t0 = time.time()
    for c in ckpts:
        idx = order[done:c] if c <= len(order) else order[done:]
        if rule == sim.R_GATED:  # the labelled arm: every training sample comes with its class label
            sim.train_chunk_lab(Xtr[idx], ytr[idx], S, lut, tr, theta, P, rule, ctr)
        else:
            sim.train_chunk(Xtr[idx], S, lut, tr, theta, P, rule, ctr)
        done = c
        acc_val = None
        if n_val == 0:
            acc, spt, silent, hist = sim.evaluate(S, lut, tr, theta, P, rule, Xlab, ylab, Xe, ye)
        else:
            sets = [(Xv, yv)] + ([(Xe, ye)] if n_test > 0 else [])
            res, hist = sim.evaluate_multi(S, lut, tr, theta, P, rule, Xlab, ylab, sets)
            acc_val = res[0][0]
            acc, spt, silent = res[-1] if n_test > 0 else (None,) + res[0][1:]
        r = dict(rule=sim.RULE_NAMES[rule], seed=seed, N=N, n_states=n_states, lut=lut_name, dev_tag=dev_tag,
                 samples=int(done), acc=acc, spikes_per_test=spt, silent_frac=silent,
                 net_disp=int(np.abs(S.astype(np.int64) - S0.astype(np.int64)).sum()),
                 g_disp=float(np.abs(lut[S] - lut[S0]).sum()),
                 mean_state=float(S.mean()), theta_mean=float(theta.mean()),
                 label_hist=hist.tolist(), secs=time.time() - t0)
        r.update(dev_kind=meta["kind"], dev_gmin=float(meta["gmin_ratio"]),
                 dev_nu_ltp=None if meta.get("nu_ltp") is None else float(meta["nu_ltp"]),  # window devices have no nu
                 dev_nu_ltd=None if meta.get("nu_ltd") is None else float(meta["nu_ltd"]),
                 dev_np_ltp=float(meta["pulses_ltp"]), dev_np_ltd=float(meta["pulses_ltd"]))
        r["enc"] = int(P[sim.P_ENC])
        r.update(acc_val=acc_val, n_lab=n_lab, n_val=n_val, n_test=n_test)
        r["init_state_sum"] = int(S0.sum(dtype=np.int64))
        r["state_sum"] = int(S.sum(dtype=np.int64))
        for k, nm in enumerate(CTR_NAMES):
            r[nm] = float(ctr[k]) if "g_sum" in nm else int(ctr[k])
        if rule == sim.R_GATED:  # counters of the third factor and the gate probability the run used
            r.update(err_events=int(ctr[sim.C_ERR]), gate_open=int(ctr[sim.C_GATE]), p_gate=float(P[sim.P_GATE]))
        recs.append(r)
    return recs, S, theta


def main():
    mode, ddir = sys.argv[1], sys.argv[2]
    data = sim.load_mnist(ddir)
    if mode == "calib":
        Xtr = data[0][:300]
        N = 100
        lut, tr = sim.make_lut(32), sim.linear_transitions(32)
        rng = np.random.default_rng(0)
        S = rng.integers(0, 10, size=(784, N)).astype(np.int16)
        for vth in [4, 6, 8, 10, 12, 16, 20, 30]:
            P = sim.default_params(P_VTH=vth)
            out = np.zeros((len(Xtr), N), np.int64)
            sim.collect(Xtr, S, lut, tr, np.zeros(N), P, 1, out)
            print(f"vth={vth:5.1f}  spikes/sample={out.sum(1).mean():6.2f}  silent={np.mean(out.sum(1)==0):.2f}")
    elif mode == "smoke":
        rule = int(sys.argv[3])
        N = int(sys.argv[4])
        n_train = int(sys.argv[5])
        extra = {}
        for kv in sys.argv[6:]:
            k, v = kv.split("=")
            if k == "device":
                extra["device"] = devtable.from_step1(v)
            else:
                extra[k] = float(v)
        ncp = int(extra.pop("ncp", 3))
        seed = int(extra.pop("seed", 1))
        if "n_states" in extra:
            extra["n_states"] = int(extra["n_states"])
        if extra.pop("nonlin", 0):
            extra["lut_kind"] = "nonlinear"
        ck = sorted(set(int(round(x)) for x in np.linspace(n_train / ncp, n_train, ncp)))
        recs, S, th = run(data, rule, seed, N=N, n_train=n_train, ckpts=ck, **extra)
        for r in recs:
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    else:
        raise SystemExit("unknown mode")


if __name__ == "__main__":
    main()
