"""Rate-locked runs that duplicate runs of the ten-seed files must agree with them exactly (the simulator is deterministic).

    python3 -I src/check_fixed_overlap.py

For every device and gate level, every (configuration, seed) that is in both results/gated/ten_<device>_pg<p>.jsonl and
results/fixed/fixed_<device>_pg<p>.jsonl is compared record by record on all fields except the run time 'secs'. (The rate-locked run of TiO2 at
pg = 0.3 and eta_plus 0.01 is one of the configurations that the one-seed screen had already put into the ten-seed file.) Exits 1 on a difference."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
GATES = ("0.3", "0.1", "0.03", "0")


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["rule"], r["ep"], r["em_ratio"], r["eh"], r.get("variant"), r["seed"], r["samples"])
        out[key] = {k: v for k, v in r.items() if k != "secs"}
    return out


def main():
    bad = n = pairs = 0
    for d in ("HZO", "CMO-HfO2", "TiO2"):
        for pg in GATES:
            a = os.path.join(ROOT, "results", "gated", f"ten_{d}_pg{pg}.jsonl")
            b = os.path.join(ROOT, "results", "fixed", f"fixed_{d}_pg{pg}.jsonl")
            if not (os.path.exists(a) and os.path.exists(b)):
                continue
            ra, rb = load(a), load(b)
            common = set(ra) & set(rb)
            if common:
                pairs += 1
            for k in common:
                n += 1
                if ra[k] != rb[k]:
                    bad += 1
                    print("DIFFERENT", d, pg, k)
    print(f"{n} records in {pairs} files appear in both the ten-seed and the rate-locked files; {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
