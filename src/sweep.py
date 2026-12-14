"""Grid sweep over plasticity rules. python3 -I src/sweep.py <data_dir> <out.jsonl> <grid> [workers] [step1_out.json]
With a step1_out.json (or "anchor:TiO2", "anchor:HZO", "anchor:CMO-HfO2", optionally ":sf") the synapses use that
device's conductance table (devtable.from_step1 or anchors.anchor); without it the
legacy ideal 32-state linear device. Use one output file per device.
The grids of the paper are n1, n1b, m1 and the file-driven ns:, nf:, ns2:, nf2:, nf3:, e1:, mf: (pipelines/run_mnist.py and pipelines/run_fmnist.py call them).
g1, g2, g3, d1, d2, w1, v1, v2, v3, l1 and cfg: are the earlier one-epoch screens of the pilot; their results are not part of this repository."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import anchors  # noqa: E402
import devtable  # noqa: E402
import exp  # noqa: E402
import sim  # noqa: E402

DATA = None
DEVICES = {}
EARLY_CKPTS = [500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7500, 10000, 12500, 15000, 20000]  # dense early schedule


def init(ddir):
    global DATA
    DATA = sim.load_mnist(ddir)


def work(task):
    rule, ep, ratio, eh, seed, N, n_train, ncp, nstates, nonlin, pe, dev_path = task
    enc = 0
    if rule == sim.R_VDSP:  # vdsp reads the pre neurons' membrane potential: leaky integrate-and-fire inputs
        enc = 1
    elif rule >= 11:  # rule ids 11 to 14: the same rule as 1 to 4, driven by leaky integrate-and-fire inputs
        rule, enc = rule - 10, 1
    if dev_path and dev_path not in DEVICES:
        DEVICES[dev_path] = anchors.resolve(dev_path)
    device = DEVICES.get(dev_path)
    ck = sorted(set(int(round(x)) for x in np.linspace(n_train / ncp, n_train, ncp)))
    if "ckpts" in pe:  # explicit checkpoint schedule, e.g. dense early checkpoints
        ck = [int(c) for c in pe["ckpts"]]
        n_train = ck[-1]
    pkw = dict(P_VTH=8, P_THP=0.1, P_THDEC=0.999 if N <= 100 else 0.9997,
               P_EP=ep, P_EM=ep * ratio, P_EH=eh, P_ENC=enc)
    pkw.update({k: v for k, v in pe.items() if k.startswith("P_")})  # network parameters overridden for this task, e.g. {"P_VTH": 16, "P_VBG": 0.9}
    ev = {k: pe[k] for k in ("n_lab", "n_val", "n_test") if k in pe}  # evaluation sizes, e.g. {"n_lab": 5000, "n_val": 5000, "n_test": 0}
    recs, _, _ = exp.run(DATA, rule, seed, N=N, n_train=n_train, ckpts=ck, n_states=nstates,
                         lut_kind="nonlinear" if nonlin else "linear", device=device, **ev, **pkw)
    for r in recs:
        r.update(ep=ep, em_ratio=ratio, eh=eh, variant=variant(pe))
    return recs


def variant(pe):
    """Label of the network-parameter overrides of a task, or None."""
    pp = {k: v for k, v in pe.items() if k.startswith("P_")}
    return "_".join(f"{k}{v:g}" for k, v in sorted(pp.items())) if pp else None


def grid(name):
    T = []
    if name == "g1":  # rules x rate x LTD ratio x seed at N=100
        for seed in (1, 2):
            for rule in (1, 2, 3):
                for ep in (0.0025, 0.005, 0.01, 0.02, 0.04):
                    for ratio in (0.0, 0.25, 0.5):
                        T.append((rule, ep, ratio, 0.0, seed, 100, 20000, 8, 32, 0))
            for eh in (0.0005, 0.001, 0.002, 0.005, 0.01):
                T.append((4, 0.0, 0.0, eh, seed, 100, 20000, 8, 32, 0))
    elif name in ("g2", "g3"):  # one MNIST epoch, drops the two highest rates, adds integrated-event counter
        for seed in (1, 2):
            for rule in (1, 2, 3):
                for ep in (0.0025, 0.005, 0.01):
                    for ratio in (0.0, 0.25, 0.5):
                        T.append((rule, ep, ratio, 0.0, seed, 100, 60000, 12, 32, 0))
            for eh in (0.00025, 0.0005, 0.001):
                T.append((4, 0.0, 0.0, eh, seed, 100, 60000, 12, 32, 0))
    elif name == "d1":  # small grid for a measured device: both seeds, the rates that were best on the ideal device
        for seed in (1, 2):
            for rule in (1, 2, 3):
                for ep in (0.005, 0.01):
                    for ratio in (0.0, 0.5):
                        T.append((rule, ep, ratio, 0.0, seed, 100, 60000, 12, 32, 0))
            for eh in (0.0005, 0.001):
                T.append((4, 0.0, 0.0, eh, seed, 100, 60000, 12, 32, 0))
    elif name == "d2":  # subset of g3 (same rates and LTD ratios 0 and 0.5), so results compare with the ideal device
        for seed in (1, 2):
            for rule in (1, 2, 3):
                for ep in (0.0025, 0.005, 0.01):
                    for ratio in (0.0, 0.5):
                        T.append((rule, ep, ratio, 0.0, seed, 100, 60000, 12, 32, 0))
            for eh in (0.00025, 0.0005, 0.001):
                T.append((4, 0.0, 0.0, eh, seed, 100, 60000, 12, 32, 0))
    elif name == "w1":  # wide screen: one seed, 30k samples, rates and LTD ratios past the edges of g3 (7 Nov 2026)
        for rule in (1, 2, 3):
            for ep in (0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04):
                for ratio in (0.0, 0.25, 0.5, 1.0):
                    T.append((rule, ep, ratio, 0.0, 1, 100, 30000, 10, 32, 0))
        for eh in (0.000125, 0.00025, 0.0005, 0.001, 0.002, 0.004):
            T.append((4, 0.0, 0.0, eh, 1, 100, 30000, 10, 32, 0))
    elif name in ("v2", "v3"):  # vdsp: output threshold 8 to 24; v2 programs only the active inputs, v3 also the silent ones (P_VBG 0.99, just below threshold)
        for seed in (11, 12, 13):
            for vth in (8, 12, 16, 24):
                T.append((5, 0.0, 0.0, 0.0, seed, 100, 60000, 12, 32, 0, {"P_VTH": vth, **({"P_VBG": 0.99} if name == "v3" else {})}))
    elif name == "v1":  # vdsp (no learning rate: the step comes from the device and sf), five seeds, 60k samples
        for seed in (11, 12, 13, 14, 15):
            T.append((5, 0.0, 0.0, 0.0, seed, 100, 60000, 12, 32, 0))
    elif name == "l1":  # postwin on leaky integrate-and-fire inputs, the baseline for vdsp (same encoder, same device)
        for seed in (11, 12):
            for ep in (0.005, 0.01, 0.02):
                for ratio in (0.0, 0.5):
                    T.append((11, ep, ratio, 0.0, seed, 100, 60000, 12, 32, 0))
    elif name.startswith("cfg:"):  # configurations listed in a JSON file [[rule, ep, ratio, eh], ...], seeds 11 to 15, 60k samples
        for seed in (11, 12, 13, 14, 15):
            for rule, ep, ratio, eh in json.load(open(name[4:])):
                T.append((int(rule), float(ep), float(ratio), float(eh), seed, 100, 60000, 12, 32, 0))
    elif name == "n1":  # N=400 screen on held-out validation images only (the test set is not scored): 44 runs, one seed, 50k samples
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 0}
        for rule in (1, 2, 3):
            for ep in (0.0025, 0.005, 0.01, 0.02):
                for ratio in ((0.0, 0.25, 0.5, 1.0) if rule == 1 else (0.0, 0.25, 0.5)):
                    T.append((rule, ep, ratio, 0.0, 21, 400, 50000, 10, 32, 0, dict(ev)))
        for eh in (0.000125, 0.00025, 0.0005, 0.001):
            T.append((4, 0.0, 0.0, eh, 21, 400, 50000, 10, 32, 0, dict(ev)))
    elif name == "n1b":  # N=400 screen, higher rates: the best configurations of n1 sat at its top rate 0.02 (HZO, 8 Nov 2026)
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 0}
        for rule in (1, 2, 3):
            for ep in (0.04, 0.08):
                for ratio in (0.0, 0.25, 0.5):
                    T.append((rule, ep, ratio, 0.0, 21, 400, 50000, 10, 32, 0, dict(ev)))
    elif name.startswith("ns2:"):
        # N=400 screen with the dense early schedule on held-out validation images only (the test set is not scored):
        # one seed (21), 20,000 samples, configurations from a JSON file [[rule, ep, ratio, eh(, {overrides})], ...].
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 0, "ckpts": EARLY_CKPTS}
        for c in json.load(open(name[4:])):
            rule, ep, ratio, eh = int(c[0]), float(c[1]), float(c[2]), float(c[3])
            T.append((rule, ep, ratio, eh, 21, 400, 20000, len(EARLY_CKPTS), 32, 0, {**(c[4] if len(c) > 4 else {}), **ev}))
    elif name.startswith(("nf2:", "nf3:", "e1:")):
        # dense early checkpoints, because at 70 to 85% most configurations cross the target inside the first 5,000 samples
        # (energy there is interpolated from the chance origin). nf2: N=400, seeds 21 to 25, validation and 10k test images.
        # nf3: the same configurations with seeds 26 to 30 (the second batch of a ten-seed run; the configurations are NOT reselected).
        # e1: N=100, seeds 11 to 15, the 1,000 labelling and 1,000 test images of the earlier N=100 runs. Configurations from a JSON file.
        n400 = name.startswith(("nf2:", "nf3:"))
        early = EARLY_CKPTS
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 10000, "ckpts": early} if n400 else {"ckpts": early}
        for seed in ((26, 27, 28, 29, 30) if name.startswith("nf3:") else (21, 22, 23, 24, 25) if n400 else (11, 12, 13, 14, 15)):
            for c in json.load(open(name.split(":", 1)[1])):
                rule, ep, ratio, eh = int(c[0]), float(c[1]), float(c[2]), float(c[3])
                T.append((rule, ep, ratio, eh, seed, 400 if n400 else 100, 20000, len(early), 32, 0, {**(c[4] if len(c) > 4 else {}), **ev}))
    elif name.startswith(("ns:", "nf:")):
        # configurations from a JSON file [[rule, ep, ratio, eh] or [rule, ep, ratio, eh, {overrides}], ...] at N=400, 50k samples.
        # ns: screen, seed 21, validation only. nf: final, seeds 21 to 25, validation and the 10k test images.
        final = name.startswith("nf:")
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 10000 if final else 0}
        for seed in ((21, 22, 23, 24, 25) if final else (21,)):
            for c in json.load(open(name[3:])):
                rule, ep, ratio, eh = int(c[0]), float(c[1]), float(c[2]), float(c[3])
                T.append((rule, ep, ratio, eh, seed, 400, 50000, 10, 32, 0, {**(c[4] if len(c) > 4 else {}), **ev}))
    elif name == "m1":
        # N=100 screen on held-out validation images only (the test set is not scored), dense early schedule, one seed (21), 20,000 samples.
        # Same rule families as the N=400 screens n1 and n1b, with one lower rate (0.00125): 74 runs.
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 0, "ckpts": EARLY_CKPTS}
        for rule in (1, 2, 3):
            for ep in (0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08):
                for ratio in ((0.0, 0.25, 0.5, 1.0) if rule == 1 else (0.0, 0.25, 0.5)):
                    T.append((rule, ep, ratio, 0.0, 21, 100, 20000, len(EARLY_CKPTS), 32, 0, dict(ev)))
        for eh in (0.000125, 0.00025, 0.0005, 0.001):
            T.append((4, 0.0, 0.0, eh, 21, 100, 20000, len(EARLY_CKPTS), 32, 0, dict(ev)))
    elif name.startswith("mf:"):
        # N=100, seeds 21 to 25, dense early schedule, 20,000 samples, 5,000 labelling, 5,000 validation and 10,000 test images.
        # Configurations from a JSON file [[rule, ep, ratio, eh], ...] chosen from the m1 screen on validation accuracy only.
        ev = {"n_lab": 5000, "n_val": 5000, "n_test": 10000, "ckpts": EARLY_CKPTS}
        for seed in (21, 22, 23, 24, 25):
            for c in json.load(open(name[3:])):
                rule, ep, ratio, eh = int(c[0]), float(c[1]), float(c[2]), float(c[3])
                T.append((rule, ep, ratio, eh, seed, 100, 20000, len(EARLY_CKPTS), 32, 0, {**(c[4] if len(c) > 4 else {}), **ev}))
    else:
        raise SystemExit("unknown grid")
    return [t if len(t) == 11 else t + ({},) for t in T]  # the 11th element holds per-task network parameters


def main():
    ddir, out, g = sys.argv[1], sys.argv[2], sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    dev_path = sys.argv[5] if len(sys.argv) > 5 else None
    tasks = [t + (dev_path,) for t in grid(g)]
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            code = sim_rule(r["rule"]) + (10 if r.get("enc") and r["rule"] != "vdsp" else 0)  # 11 to 14: lif-driven baselines
            done.add((code, r["ep"], r["em_ratio"], r["eh"], r["seed"], r.get("variant")))  # eh must match the grid exactly
    tasks = [t for t in tasks if (t[0], t[1], t[2], t[3], t[4], variant(t[10])) not in done]
    print(f"{len(tasks)} tasks", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(ddir,)) as ex, open(out, "a") as fh:
        futs = [ex.submit(work, t) for t in tasks]
        for n, f in enumerate(as_completed(futs), 1):
            for r in f.result():
                fh.write(json.dumps({k: (round(v, 4) if isinstance(v, float) and k not in ("ep", "em_ratio", "eh") else v)
                                     for k, v in r.items()}) + "\n")  # config values stay exact: 0.00025 must not become 0.0003
            fh.flush()
            print(f"{n}/{len(tasks)} done, {time.time() - t0:.0f}s", flush=True)


def sim_rule(name):
    return {v: k for k, v in sim.RULE_NAMES.items()}[name]


if __name__ == "__main__":
    main()
