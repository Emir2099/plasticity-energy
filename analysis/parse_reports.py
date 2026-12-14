"""Parse the text reports in expected_outputs/ into data.json, so that every table and figure of the paper comes from the same files.
Nothing is recomputed here except unit conversion. Run from the output folder (build_paper_outputs.py does this)."""
import json, re, sys, glob, os, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
EO = ROOT + "/expected_outputs"
DEVS = ["HZO", "CMO-HfO2", "TiO2"]
UNIT = {"pJ": 1e-12, "nJ": 1e-9, "uJ": 1e-6, "µJ": 1e-6, "mJ": 1e-3, "J": 1.0, "fJ": 1e-15}

def energy(tok):
    """'6.21 nJ' -> joules"""
    v, u = tok.split()
    return float(v) * UNIT[u]

def rd(path):
    return open(path, encoding="utf-8").read().splitlines()

out = {"unl": {}, "peak_cfg": {}, "lif": {}, "vdsp_paper": {}, "vdsp_hold": {}, "thermo": {}, "gated": {}, "gated_ratio": {}, "gated_unl": {}}

ROW = re.compile(r"^(\w+)\s+(\d+)%\s+(\S+ \S+)\s+(\S+ \S+) \(\+-([\d.]+)%\)\s+(\d+)/(\d+)\s+(.*)$")
PEAK = re.compile(r"^(.+?)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)$")
def parse_n400(path):
    res, peaks, sect = {}, [], 0
    for ln in rd(path):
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
            m = PEAK.match(ln)
            if m and not ln.startswith("configuration"):
                c, n, vp, tp, tf, se = m.groups()
                peaks.append(dict(cfg=c.strip(), seeds=int(n), val_peak=float(vp), test_peak=float(tp), test_final=float(tf), se=float(se)))
    return res, peaks

for tag, pat in (("unl", "n400_early_{}.txt"), ("lif", "lif400_{}.txt"), ("vdsp_paper", "vdsp400_paper_{}.txt"), ("vdsp_hold", "vdsp400_hold_{}.txt")):
    for d in DEVS:
        r, p = parse_n400(EO + "/" + pat.format(d))
        out[tag][d] = r
        out["peak_cfg"][tag + ":" + d] = p

TH = re.compile(r"^(\w+)\s+(\d+)%\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+ \S+)\s+(\S+)\s+(\S+ \S+)\s+(\S+ \S+)\s+(\S+) \(([\d.]+)\)\s+(\S+) \(([\d.]+)\)")
for d in DEVS:
    res = {}
    for ln in rd(EO + f"/thermo_n400_{d}.txt"):
        m = TH.match(ln)
        if m:
            g = m.groups()
            res.setdefault(g[0], {})[int(g[1])] = dict(M=int(g[2]), pulses=float(g[3]), ops=float(g[4]), steps=float(g[5]), reads=float(g[6]),
                E_write=energy(g[7]), Jpp=float(g[8]), E_total=energy(g[9]), E_ref=energy(g[10]),
                wgap=float(g[11]), wgap_se=float(g[12]), tgap=float(g[13]), tgap_se=float(g[14]))
        else:
            m2 = re.match(r"^(\w+)\s+(\d+)%\s+not reached", ln)
            if m2: res.setdefault(m2.group(1), {})[int(m2.group(2))] = None
    out["thermo"][d] = res

G1 = re.compile(r"^\s*(\S+)\s+(\d+)%\s+(\d+)/(\d+)\s+(\d+)\s+(\S+)\s+(\S+ \S+) \(([\d.]+)\)\s+(\S+ \S+)\s+(\S+ \S+) \(([\d.]+)\)\s+(.*)$")
G2 = re.compile(r"^\s*(\S+)\s+(\d+)%\s+([\d.]+)(\*?)\s+([\d.]+)(\*?)\s+([\d.]+)(\*?)\s+([\d.]+)(\*?)\s*$")
G3 = re.compile(r"^(\w+)\s+(\d+)%\s+(\S+)\s+(\S+ \S+)\s+(\S+ \S+)\s+([\d.]+)\s*$")
for d in DEVS:
    sect = 0; t1 = {}; t2 = {}; t3 = {}
    for ln in rd(EO + f"/gated_ten_{d}.txt"):
        if ln.startswith("Table 1."): sect = 1; continue
        if ln.startswith("Table 2."): sect = 2; continue
        if ln.startswith("Table 3."): sect = 3; continue
        if sect == 1:
            m = G1.match(ln)
            if m:
                g = m.groups()
                t1.setdefault(g[0], {})[int(g[1])] = dict(seeds=f"{g[2]}/{g[3]}", samples=int(g[4]), pulses=float(g[5]), E_write=energy(g[6]), E_write_se=float(g[7]),
                                                            E_rest=energy(g[8]), E_total=energy(g[9]), E_total_se=float(g[10]), cfg=g[11].strip())
        elif sect == 2:
            m = G2.match(ln)
            if m:
                g = m.groups()
                t2.setdefault(g[0], {})[int(g[1])] = dict(samples=float(g[2]), samples_s=bool(g[3]), pulses=float(g[4]), pulses_s=bool(g[5]),
                                                            E_write=float(g[6]), E_write_s=bool(g[7]), E_total=float(g[8]), E_total_s=bool(g[9]))
        elif sect == 3:
            m = G3.match(ln)
            if m:
                g = m.groups()
                t3.setdefault(g[0], {})[int(g[1])] = dict(pulses=float(g[2]), E_write=energy(g[3]), E_total=energy(g[4]), ratio=float(g[5]))
            else:
                m2 = re.match(r"^(\w+)\s+(\d+)%\s+not reached", ln)
                if m2: t3.setdefault(m2.group(1), {})[int(m2.group(2))] = None
    out["gated"][d] = t1; out["gated_ratio"][d] = t2; out["gated_unl"][d] = t3

json.dump(out, open("data.json", "w"), indent=1)
# quick report
for d in DEVS:
    print(d, "unl rules", {r: sorted(k for k, v in v_.items() if v) for r, v_ in out["unl"][d].items()})
    print("   gated pgs", list(out["gated"][d]), "targets", sorted(out["gated"][d]["1"]), " ratio rows", sum(len(v) for v in out["gated_ratio"][d].values()),
          " thermo rows", {r: sorted(k for k, v in v_.items() if v) for r, v_ in out["thermo"][d].items()})
    print("   lif", {r: sorted(k for k, v in v_.items() if v) for r, v_ in out["lif"][d].items()}, "vdsp", {r: sorted(k for k, v in v_.items() if v) for r, v_ in out["vdsp_paper"][d].items()},
          {r: sorted(k for k, v in v_.items() if v) for r, v_ in out["vdsp_hold"][d].items()})
