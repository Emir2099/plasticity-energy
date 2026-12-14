"""Mean training samples to reach each target (test accuracy, same configuration choice as n400_report.py)."""
import sys, json, statistics as st
import os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, B + "/src")
import energy_model as em
out = {}
for d in ["HZO", "CMO-HfO2", "TiO2"]:
    dev = em.load_device(json.load(open(f"{B}/results/dev_{d}_sf1.05.json")))
    runs = em.load_runs(f"{B}/results/n400/early_{d}.jsonl")
    for rule in sorted({c[0] for c in runs}):
        for t in (0.7, 0.75, 0.8, 0.85):
            best = None
            for cfg, by in runs.items():
                if cfg[0] != rule or len(by) < 5: continue
                v = []
                for ser in by.values():
                    r = em.reach(ser, t, dev, False, "acc_val")
                    v.append(None if r is None else sum(r[k] for k in em.COMPONENTS))
                if any(x is None for x in v): continue
                m = sum(v) / len(v)
                if best is None or m < best[0]: best = (m, cfg)
            if best is None: continue
            by = runs[best[1]]
            s = []
            for ser in by.values():
                r = em.reach(ser, t, dev, False, "acc")
                if r is None: s = None; break
                s.append(r["samples"])
            if s: out.setdefault(d, {}).setdefault(rule, {})[str(int(round(t * 100)))] = st.mean(s)
json.dump(out, open("samples.json", "w"), indent=1)
for d in out:
    print(d, {r: {t: round(v) for t, v in tt.items()} for r, tt in out[d].items()})
