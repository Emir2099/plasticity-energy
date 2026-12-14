"""Regression on an anchor device: rerun the first two checkpoints of selected stored runs and compare every field.
python3 -I tests/regress_stored.py DATA_DIR STORED.jsonl anchor:NAME[:sf[:sf_pd]] [n_runs]
The stored file must come from sweep.py with the same device spec. N (100 or 400) and the validation-split sizes are read from the records. Runs are spread over the rules, networks parameter
overrides ("variant") and input encodings found in the file; seeds and rates are taken from the file. Timing is ignored."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import anchors  # noqa: E402
import exp  # noqa: E402
import sim  # noqa: E402

IGNORE = {"secs", "g_disp"}


def variant_params(v):
    """'P_VBG0.99_P_VTH16' -> {'P_VBG': 0.99, 'P_VTH': 16.0}"""
    return {"P_" + k: float(x) for k, x in re.findall(r"P_([A-Z]+)(-?[0-9.]+(?:e[-+]?[0-9]+)?)", v or "")}


def main():
    ddir, stored, spec = sys.argv[1:4]
    n_runs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    by = {}
    for line in open(stored):
        r = json.loads(line)
        key = (r["rule"], r["ep"], r["em_ratio"], r["eh"], r["seed"], r.get("variant"), r.get("enc", 0))
        by.setdefault(key, []).append(r)
    groups = {}
    for k in sorted(by, key=lambda k: (k[0], k[6], str(k[5]), k[1], k[2], k[3], k[4])):
        groups.setdefault((k[0], k[5], k[6]), []).append(k)
    keys = []
    for g in groups.values():  # first and last run of every (rule, variant, encoding) group
        keys += [g[0], g[-1]] if len(g) > 1 else g
    keys = sorted(set(keys), key=lambda k: tuple(map(str, k)))  # a variant is None for some runs and a string for others
    step = max(1, len(keys) // n_runs)
    keys = keys[::step][:n_runs] if len(keys) > n_runs else keys
    device = anchors.resolve(spec)
    data = sim.load_mnist(ddir)
    rule_id = {v: k for k, v in sim.RULE_NAMES.items()}
    bad = 0
    for key in keys:
        rule, ep, ratio, eh, seed, var, enc = key
        old = sorted(by[key], key=lambda r: r["samples"])[:2]
        ck = [r["samples"] for r in old]
        N = old[0]["N"]  # 100 or 400, as sweep.py ran it (the network time constant of the thresholds depends on N)
        pkw = dict(P_VTH=8, P_THP=0.1, P_THDEC=0.999 if N <= 100 else 0.9997, P_EP=ep, P_EM=ep * ratio, P_EH=eh, P_ENC=enc)
        pkw.update(variant_params(var))
        # runs with a held-out validation split (N=400) store their evaluation sizes; older runs have none of these fields
        ev = {k: old[0][k] for k in ("n_lab", "n_val", "n_test") if "n_val" in old[0]}
        new, _, _ = exp.run(data, rule_id[rule], seed, N=N, n_train=ck[-1], ckpts=ck, n_states=32, device=device, **ev, **pkw)
        for o, n in zip(old, new):
            n = {k: (round(v, 4) if isinstance(v, float) and k not in ("ep", "em_ratio", "eh") else v) for k, v in n.items()}
            n.update(ep=ep, em_ratio=ratio, eh=eh, variant=var)
            diffs = [k for k in o if k not in IGNORE and o[k] != n.get(k)]
            bad += bool(diffs)
            print(f"{rule:8s} enc={enc} ep={ep} ratio={ratio} eh={eh} seed={seed} variant={var} samples={o['samples']}: "
                  + ("identical" if not diffs else f"DIFFERENT in {diffs}"), flush=True)
    print("RESULT:", "all identical" if not bad else f"{bad} record(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
