"""N = 100 comparison under the same protocol as N = 400: selection on validation energy, report on the test images.
Reads results/n100v/final_{device}.jsonl (five seeds, dense schedule) and writes n100v.json. Check at the end that the same
function reproduces the published N = 400 table (data.json)."""
import json, math, statistics as st, sys, os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, B + "/src")
import energy_model as em

DEVS = ["HZO", "CMO-HfO2", "TiO2"]
RULES = ["postwin", "nearest", "all2all", "oja"]


def report(path, device_json, rules, targets, min_seeds=5):
    dev = em.load_device(json.load(open(device_json)))
    runs = em.load_runs(path)
    out = {}
    for rule in rules:
        out[rule] = {}
        for t in targets:
            best = None
            for cfg, by in runs.items():
                if cfg[0] != rule or len(by) < min_seeds:
                    continue
                v = []
                for ser in by.values():
                    r = em.reach(ser, t, dev, False, "acc_val")
                    v.append(None if r is None else sum(r[c] for c in em.COMPONENTS))
                if any(x is None for x in v):
                    continue
                m = sum(v) / len(v)
                if best is None or m < best[0]:
                    best = (m, cfg)
            key = str(int(round(t * 100)))
            if best is None:
                out[rule][key] = None
                continue
            m, cfg = best
            tt = []
            for ser in runs[cfg].values():
                r = em.reach(ser, t, dev, False, "acc")
                tt.append(None if r is None else (sum(r[c] for c in em.COMPONENTS), r["read"]))
            nreach = sum(x is not None for x in tt)
            if nreach < len(tt):
                out[rule][key] = {"val": m, "test": None, "nreach": nreach, "cfg": list(cfg)}
                continue
            tot = [a for a, _ in tt]
            mean = sum(tot) / len(tot)
            se = 100 * st.stdev(tot) / math.sqrt(len(tot)) / mean
            out[rule][key] = {"val": m, "test": mean, "se": se, "nreach": nreach, "cfg": list(cfg),
                              "read_share": 100 * sum(r for _, r in tt) / len(tt) / mean}
    return out


def ceilings(pk):
    """per rule: test peak of the configuration with the highest validation peak (percent), tuple (test, validation, number of configurations)"""
    out = {}
    for rule in RULES:
        c = sorted([(v, t, k) for k, (v, t, m) in pk.items() if json.loads(k)[0] == rule and m == 5], reverse=True)
        out[rule] = (100 * c[0][1], 100 * c[0][0], len(c))
    return out


def peaks(path):
    """per configuration: peak of the five-seed mean validation and test curves"""
    runs = em.load_runs(path)
    res = {}
    for cfg, by in runs.items():
        cur = {}
        for ser in by.values():
            for x in ser:
                cur.setdefault(x["samples"], []).append((x["acc_val"], x["acc"]))
        vp = max(st.mean(a for a, _ in v) for v in cur.values())
        tp = max(st.mean(b for _, b in v) for v in cur.values())
        res[json.dumps(list(cfg))] = (vp, tp, len(by))
    return res


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "table"  # "check400" reproduces the 400-neuron table instead
    if mode == "check400":
        D = json.load(open("data.json"))
        bad = 0
        for d in DEVS:
            r = report(f"{B}/results/n400/early_{d}.jsonl", f"{B}/results/dev_{d}_sf1.05.json", RULES, [0.70, 0.75, 0.80, 0.85])
            for rule in RULES:
                for t, x in r[rule].items():
                    pub = D["unl"][d][rule][t]
                    if (x is None or x["test"] is None) != (pub is None):
                        bad += 1; print("reach mismatch", d, rule, t)
                    elif pub is not None and abs(x["test"] / pub["test"] - 1) > 5e-3:
                        bad += 1; print("energy mismatch", d, rule, t)
        print("check400 mismatches:", bad)
    else:
        res = {"table": {}, "peaks": {}, "ceiling": {}}
        for d in DEVS:
            p = f"{B}/results/n100v/final_{d}.jsonl"
            res["table"][d] = report(p, f"{B}/results/dev_{d}_sf1.05.json", RULES, [0.70, 0.75, 0.80])
            res["peaks"][d] = peaks(p)
            res["ceiling"][d] = ceilings(res["peaks"][d])
        json.dump(res, open("n100v.json", "w"))
        print("wrote n100v.json")
