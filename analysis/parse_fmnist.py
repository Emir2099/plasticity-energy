"""Parse the Fashion-MNIST expected outputs of the repository (fmnist_<device>.txt, thermo_fmnist_<device>.txt, fmnist_screen_<device>.txt) into fmnist.json,
so that the table, the figure and every number in the text come from the shipped files. Only unit conversion is done here.
python3 -I analysis/parse_fmnist.py [EXPECTED_OUTPUTS_DIR] [PREFIX_ENERGY] [PREFIX_THERMO]"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
EO = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/expected_outputs"
P_E = sys.argv[2] if len(sys.argv) > 2 else "fmnist_{}.txt"
P_T = sys.argv[3] if len(sys.argv) > 3 else "thermo_fmnist_{}.txt"
OUTNAME = sys.argv[4] if len(sys.argv) > 4 else "fmnist.json"
DEVS = ["HZO", "CMO-HfO2", "TiO2"]
UNIT = {"pJ": 1e-12, "nJ": 1e-9, "uJ": 1e-6, "µJ": 1e-6, "mJ": 1e-3, "J": 1.0, "fJ": 1e-15}
def energy(tok):
    v, u = tok.split(); return float(v) * UNIT[u]
def rd(p): return open(p, encoding="utf-8").read().splitlines()
ROW = re.compile(r"^(\w+)\s+(\d+)%\s+(\S+ \S+)\s+(\S+ \S+) \(\+-([\d.]+)%\)\s+(\d+)/(\d+)\s+(.*)$")
PEAK = re.compile(r"^(.+?)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)$")
TH = re.compile(r"^(\w+)\s+(\d+)%\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+ \S+)\s+(\S+)\s+(\S+ \S+)\s+(\S+ \S+)\s+(\S+) \(([\d.]+)\)\s+(\S+) \(([\d.]+)\)")
SC = re.compile(r"^(\w+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S*)\s*(\d+)\s+([\d.]+)%\s+([\d.]+)%\s*$")
out = {"energy": {}, "peaks": {}, "thermo": {}, "screen": {}}
for d in DEVS:
    res, peaks, sect = {}, [], 0
    for ln in rd(f"{EO}/{P_E.format(d)}"):
        if ln.startswith("Accuracy of every configuration"): sect = 1; continue
        if sect == 0:
            m = ROW.match(ln)
            if m:
                rule, tg, ev, et, se, k, n, cfg = m.groups()
                res.setdefault(rule, {})[int(tg)] = dict(val=energy(ev), test=energy(et), se=float(se), seeds=f"{k}/{n}", cfg=cfg.strip())
            else:
                m2 = re.match(r"^(\w+)\s+(\d+)%\s+not reached", ln)
                if m2: res.setdefault(m2.group(1), {})[int(m2.group(2))] = None
                else:
                    m3 = re.match(r"^(\w+)\s+(\d+)%\s+(\S+ \S+)\s+not reached\s+(\d+)/(\d+)\s+(.*)$", ln)
                    if m3: res.setdefault(m3.group(1), {})[int(m3.group(2))] = dict(val=energy(m3.group(3)), test=None, se=None, seeds=f"{m3.group(4)}/{m3.group(5)}", cfg=m3.group(6).strip())
        else:
            m = PEAK.match(ln)
            if m and not ln.startswith("configuration"):
                c, n, vp, tp, tf, se = m.groups()
                peaks.append(dict(cfg=c.strip(), seeds=int(n), val_peak=float(vp), test_peak=float(tp), test_final=float(tf), se=float(se)))
    out["energy"][d] = res; out["peaks"][d] = peaks
    th = {}
    for ln in rd(f"{EO}/{P_T.format(d)}"):
        m = TH.match(ln)
        if m:
            g = m.groups()
            th.setdefault(g[0], {})[int(g[1])] = dict(M=int(g[2]), pulses=float(g[3]), ops=float(g[4]), steps=float(g[5]), reads=float(g[6]),
                E_write=energy(g[7]), Jpp=float(g[8]), E_total=energy(g[9]), E_ref=energy(g[10]), wgap=float(g[11]), wgap_se=float(g[12]), tgap=float(g[13]), tgap_se=float(g[14]))
        else:
            m2 = re.match(r"^(\w+)\s+(\d+)%\s+not reached", ln)
            if m2: th.setdefault(m2.group(1), {})[int(m2.group(2))] = None
    out["thermo"][d] = th
    try:
        sc = []
        for ln in rd(f"{EO}/fmnist_screen_{d}.txt"):
            m = SC.match(ln)
            if m and m.group(1) in ("postwin", "nearest", "all2all", "oja"):
                rule, ep, ratio, eh, var, smp, vp, vl = m.groups()
                sc.append(dict(rule=rule, ep=float(ep), ratio=float(ratio), eh=float(eh), variant=var, samples=int(smp), val_peak=float(vp), val_last=float(vl)))
        out["screen"][d] = sc
    except FileNotFoundError:
        pass
json.dump(out, open(OUTNAME, "w"), indent=1)
print("wrote", OUTNAME, {k: list(v) for k, v in out.items()})
