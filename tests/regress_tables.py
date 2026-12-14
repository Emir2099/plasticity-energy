"""Regression: the table-driven simulator must reproduce stored results bit for bit on the legacy linear device.
python3 -I tests/regress_tables.py DATA_DIR STORED.jsonl [n_configs]"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import exp  # noqa: E402
import sim  # noqa: E402

IGNORE = {"secs", "dev_tag", "g_disp", "ep", "em_ratio", "eh"}  # last three are labels added by sweep.py


def main():
    ddir, stored = sys.argv[1], sys.argv[2]
    n_cfg = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    recs = [json.loads(l) for l in open(stored)]
    by = {}
    for r in recs:
        by.setdefault((r["rule"], r["ep"], r["em_ratio"], r["eh"], r["seed"]), []).append(r)
    picks = []
    for rule in ("postwin", "nearest", "all2all", "oja"):  # first and last configuration of each rule, seed 1
        keys = sorted(k for k in by if k[0] == rule and k[4] == 1)
        picks += [keys[0], keys[-1]]
    picks.append(sorted(k for k in by if k[0] == "postwin" and k[4] == 2)[-1])  # one seed-2 run
    picks = picks[:n_cfg]
    if len(sys.argv) > 4:
        picks = [k for k in picks if k[0] == sys.argv[4]]
    data = sim.load_mnist(ddir)
    rule_id = {v: k for k, v in sim.RULE_NAMES.items()}
    bad = 0
    for key in picks:
        rule, ep, ratio, eh, seed = key
        eh = min((0.0, 0.00025, 0.0005, 0.001), key=lambda g: abs(g - eh))  # sweep.py stores eh rounded to 4 decimals
        old = sorted(by[key], key=lambda r: r["samples"])[:2]
        ck = [r["samples"] for r in old]
        pkw = dict(P_VTH=8, P_THP=0.1, P_THDEC=0.999, P_EP=ep, P_EM=ep * ratio, P_EH=eh)
        new, _, _ = exp.run(data, rule_id[rule], seed, N=100, n_train=ck[-1], ckpts=ck, n_states=32, **pkw)
        for o, n in zip(old, new):
            n = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in n.items()}
            diffs = [k for k in o if k not in IGNORE and o[k] != n.get(k)]
            status = "identical" if not diffs else f"DIFFERENT in {diffs}"
            bad += bool(diffs)
            print(f"{rule:8s} ep={ep} ratio={ratio} eh={eh} seed={seed} samples={o['samples']}: {status}", flush=True)
    print("RESULT:", "all identical" if not bad else f"{bad} record(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
