"""Read-energy sensitivity: reprice the stored dense 400-neuron runs with the read energy multiplied by k.

Nothing is simulated again. The accuracy curves, the pulse counts and the write energies do not depend on the read
pulse. The energy to reach a target is a linear interpolation of cumulative components, so E_total(k) = E_write + k E_read
holds for the interpolated value too. What does depend on k is which shortlisted configuration is cheapest, so the
selection (lowest mean validation energy, all five seeds must reach the target on validation, report on test) is redone
for every k, exactly as n400_report.py does it. At k = 1 the output must equal the published table, which this script checks.

k = (V_read / 0.1 V)^2 * (t_read / 200 ns). Output: sens_read.json
"""
import json, os, sys, statistics as st, math
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, B + "/src")
import energy_model as em

DEVS = ["HZO", "CMO-HfO2", "TiO2"]
RULES = ["postwin", "nearest", "all2all", "oja"]
TARGETS = [0.70, 0.75, 0.80, 0.85]
KS = [0.0] + [10 ** (e / 4) for e in range(-16, 17)]  # 1e-4 ... 1e4, four points per decade, plus pure write energy


def split(by_seed, target, dev, field):
    """per seed: (read, write) at the target, or None"""
    out = []
    for ser in by_seed.values():
        r = em.reach(ser, target, dev, False, field)
        out.append(None if r is None else (r["read"], sum(r[c] for c in em.COMPONENTS if c != "read")))
    return out


def sweep_file(path, device_json, rules, targets=TARGETS):
    dev = em.load_device(json.load(open(device_json)))
    runs = em.load_runs(path)
    out = {}
    for rule in rules:
        out[rule] = {}
        for t in targets:
            val, tst = {}, {}
            for cfg, by in runs.items():
                if cfg[0] != rule or len(by) < 5:
                    continue
                v = split(by, t, dev, "acc_val")
                if any(x is None for x in v):
                    continue
                val[cfg] = v
                tst[cfg] = split(by, t, dev, "acc")
            rows = []
            for k in KS:
                best = None
                for cfg, v in val.items():
                    m = sum(w + k * r for r, w in v) / len(v)
                    if best is None or m < best[0]:
                        best = (m, cfg)
                if best is None:
                    rows.append(None)
                    continue
                cfg = best[1]
                tt = tst[cfg]
                if any(x is None for x in tt):
                    rows.append({"k": k, "reached": False, "cfg": list(cfg)})
                    continue
                tot = [w + k * r for r, w in tt]
                mean = sum(tot) / len(tot)
                se = 100 * st.stdev(tot) / math.sqrt(len(tot)) / mean if mean > 0 else 0.0
                rows.append({"k": k, "reached": True, "cfg": list(cfg), "E": mean, "se": se,
                             "E_write": sum(w for r, w in tt) / len(tt), "E_read_unit": sum(r for r, w in tt) / len(tt)})
            out[rule][str(int(round(t * 100)))] = rows
    return out


def main():
    import subprocess, tempfile
    tmp = tempfile.TemporaryDirectory()  # voltage-dependent plasticity runs split by scheme (paper, hold), as in pipelines/make_expected.py
    VS = tmp.name
    for d in DEVS:
        subprocess.run([sys.executable, "-I", f"{B}/src/split_vdsp.py", f"{B}/results/vdsp_dense/vdsp400_{d}.jsonl", f"{VS}/v400_{d}"],
                       check=True, stdout=subprocess.DEVNULL)
    res = {"main": {}, "lif": {}, "vdsp_paper": {}, "vdsp_hold": {}}
    for d in DEVS:
        dj = f"{B}/results/dev_{d}_sf1.05.json"
        res["main"][d] = sweep_file(f"{B}/results/n400/early_{d}.jsonl", dj, RULES)
        res["lif"][d] = sweep_file(f"{B}/results/vdsp_dense/lif400_{d}.jsonl", dj, ["postwin"], [0.70, 0.75, 0.80, 0.85])
        res["vdsp_paper"][d] = sweep_file(f"{VS}/v400_{d}_paper.jsonl", dj, ["vdsp"], [0.70, 0.75, 0.80, 0.85])
        res["vdsp_hold"][d] = sweep_file(f"{VS}/v400_{d}_hold.jsonl", dj, ["vdsp"], [0.70, 0.75, 0.80, 0.85])
    json.dump({"ks": KS, "res": res}, open("sens_read.json", "w"))


if __name__ == "__main__":
    main()
