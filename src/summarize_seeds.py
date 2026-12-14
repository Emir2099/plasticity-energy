"""Per device: best configuration per rule at each target with the per-seed spread (5 seeds)."""
import json, sys, math
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em
res, devjson = sys.argv[1:3]
targets = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0.6,0.7,0.75,0.8").split(",")]
sub = "--subthreshold" in sys.argv
dev = em.load_device(json.load(open(devjson)))
runs = em.load_runs(res)
def fmt(e):
    return em.fmt_energy(e)
for t in targets:
    best = {}
    for cfg, by in runs.items():
        per = [em.reach(s, t, dev, sub) for s in by.values()]
        if any(p is None for p in per) or len(per) < 5:
            continue
        tot = [sum(p[k] for k in em.COMPONENTS) for p in per]
        m = sum(tot) / len(tot)
        if cfg[0] not in best or m < best[cfg[0]][0]:
            sd = math.sqrt(sum((x - m) ** 2 for x in tot) / (len(tot) - 1))
            best[cfg[0]] = (m, sd / math.sqrt(len(tot)), cfg, [p["samples"] for p in per])
    print(f"target {int(t*100)}%")
    for rule in ("postwin", "nearest", "all2all", "oja", "vdsp"):
        if rule in best:
            m, sem, cfg, smp = best[rule]
            print(f"   {rule:8s} {fmt(m):>9} +- {100*sem/m:4.1f}%  {em.cfg_text(cfg):34s} samples {sum(smp)/len(smp):6.0f}")
        elif any(c[0] == rule for c in runs):
            print(f"   {rule:8s} not reached by all 5 seeds")
