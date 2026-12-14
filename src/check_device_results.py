"""Invariants of a results file simulated on an anchor device. python3 -I src/check_device_results.py RESULTS.jsonl anchor:NAME[:sf]
Every run must have the same number of distinct checkpoints (the largest number found), else the file counts as incomplete."""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchors  # noqa: E402


def main():
    rs = [json.loads(l) for l in open(sys.argv[1])]
    d = anchors.resolve(sys.argv[2])
    g = d["meta"]["gmin_ratio"]
    by = collections.defaultdict(list)
    for r in rs:
        by[(r["rule"], r["ep"], r["em_ratio"], r["eh"], r["seed"], r.get("variant"))].append(r)
    n_cp = max(len(v) for v in by.values())  # checkpoints per run: 12 for the 60k grids, 10 for the wide screen
    complete = all(len(v) == n_cp and len({x["samples"] for x in v}) == n_cp for v in by.values())
    bad = 0
    for v in by.values():
        v.sort(key=lambda r: r["samples"])
        prev = None
        for r in v:
            n = r["N"]
            ok = (r["dev_tag"] == d["tag"] and g * r["int_events"] * n - 1e-2 <= r["read_g_sum"] <= r["int_events"] * n + 1e-2
                  and r["steps_ltp"] <= r["pulses_ltp"] and r["steps_ltd"] <= r["pulses_ltd"]
                  and r["write_ops"] <= r["pulses_ltp"] + r["pulses_ltd"] and r["int_events"] <= r["in_spikes"])
            for s in ("ltp", "ltd"):
                ok &= g * r["pulses_" + s] - 1e-2 <= r["write_g_sum_" + s] <= r["pulses_" + s] + 1e-2
                if "write_ag_sum_" + s in r:  # amplitude-weighted sum: equal to the plain sum for a full-amplitude pulse
                    ag = r["write_ag_sum_" + s]
                    ok &= (abs(ag - r["write_g_sum_" + s]) <= 1e-6 * (1 + ag)) if r["rule"] != "vdsp" else (0.0 <= ag <= r["write_g_sum_" + s] + 1e-6)
                    sub = r["write_sub_g_sum_" + s]
                    ok &= sub >= 0.0 and (sub == 0.0 or r["rule"] == "vdsp")
            if r["rule"] == "gated":  # three-factor counters: 0 <= wrong-class winners <= gate openings <= output spikes
                e, o, s, p = r["err_events"], r["gate_open"], r["out_spikes"], r["p_gate"]
                ok &= 0 <= e <= o <= s
                ok &= o == s if p >= 1.0 else True  # an always-open gate opens on every output spike
                ok &= o == e if p <= 0.0 else True  # a closed gate opens only on a wrong-class winner
            if prev:
                ok &= all(r[x] >= prev[x] for x in ("in_spikes", "pulses_ltp", "pulses_ltd", "rule_evals", "int_events", "read_g_sum"))
                if r["rule"] == "gated":
                    ok &= r["err_events"] >= prev["err_events"] and r["gate_open"] >= prev["gate_open"]
            bad += not ok
            prev = r
    print(f"{sys.argv[1]}: {len(rs)} records, {len(by)} runs, complete={complete}, invariant violations={bad}")
    return 0 if complete and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
