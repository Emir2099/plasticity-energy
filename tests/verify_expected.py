"""Price the saved results and compare them with the numbers reported in the paper.
python3 -I tests/verify_expected.py          # prints one line per check and ends with ALL MATCH or MISMATCH
Energies are compared as printed (3 significant digits: 1% tolerance, 2 digits: 5%); accuracies to 0.1 point."""
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(HERE, "src"))
import energy_model as em  # noqa: E402
import thermo_ref as tr  # noqa: E402

R = os.path.join(HERE, "results")
UNIT = {"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3}
bad = 0


def parse(s):
    num, unit = s.split()
    return float(num), UNIT[unit], len(re.sub(r"[^0-9]", "", num.lstrip("0.").replace(".", "")))


def best(path, devfile, target, min_seeds, sub=False):
    dev = devfile if isinstance(devfile, dict) else json.load(open(os.path.join(R, devfile)))
    dev = em.load_device(dev)
    runs = em.load_runs(os.path.join(R, path))
    rows = [r for r in em.evaluate(runs, dev, [target], min_seeds, sub)]
    out = {}
    for r in rows:
        rule = r["config"][0]
        if rule not in out or r["total"] < out[rule]:
            out[rule] = r["total"]
    return out


def check_energy(label, got, expect):
    global bad
    if expect is None:
        ok = got is None
        print(f"{'ok ' if ok else 'BAD'} {label}: expected not reached, got {em.fmt_energy(got) if got else 'not reached'}")
    else:
        num, unit, digits = parse(expect)
        want = num * unit
        tol = 0.01 if digits >= 3 else 0.05
        ok = got is not None and abs(got - want) <= tol * want
        print(f"{'ok ' if ok else 'BAD'} {label}: expected {expect}, got {em.fmt_energy(got) if got else 'not reached'}")
    bad += not ok


def peak_of_mean(path, min_seeds, rules=("postwin", "nearest", "all2all", "oja", "vdsp")):
    g = defaultdict(lambda: defaultdict(dict))
    for line in open(os.path.join(R, path)):
        r = json.loads(line)
        g[(r["rule"], r["ep"], r["em_ratio"], r["eh"], r.get("variant"))][r["samples"]][r["seed"]] = r["acc"]
    out = {}
    for k, cp in g.items():
        curve = [st.mean(v.values()) for s, v in sorted(cp.items()) if len(v) >= min_seeds]
        if curve and len(cp[max(cp)]) >= min_seeds:
            out[k[0]] = max(out.get(k[0], 0.0), max(curve))
    return {r: out[r] for r in rules if r in out}


def check_peak(label, got, expect):
    global bad
    ok = got is not None and abs(100 * got - expect) < 0.051
    print(f"{'ok ' if ok else 'BAD'} {label}: expected {expect}%, got {100 * got:.1f}%" if got is not None else f"BAD {label}: missing")
    bad += not ok


DEVS = ["HZO", "CMO-HfO2", "TiO2"]

# ---------------------------------------------------------------------------------------------------------------------------
# 9 and 10 Nov 2026: dense early checkpoints, the 400-neuron run with a held-out validation split, and VDSP rerun
import contextlib  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402

import n400_report  # noqa: E402
import split_vdsp  # noqa: E402

TMP = tempfile.TemporaryDirectory()


def to_joules(s):
    num, unit = s.split()
    return float(num) * UNIT[unit]


def best_dense(path, devfile, target, min_seeds, rules=None):
    got = best(path, devfile, target, min_seeds)
    return {r: v for r, v in got.items() if rules is None or r in rules}


def report_rows(path, device_json, targets):
    """Rows of n400_report.py (selection on validation, energy on test): {(rule, target): 'x unit' or None}."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        n400_report.main([os.path.join(R, path), os.path.join(R, device_json), "--targets", ",".join(str(t) for t in targets)])
    out = {}
    for line in buf.getvalue().splitlines():
        m = re.match(r"^(\w+)\s+(\d+)%\s+(\S+ \S+)\s+(\S+ \S+) \(\+-([\d.]+)%\)\s+5/5", line)
        if m:
            out[(m.group(1), int(m.group(2)))] = m.group(4)
        else:
            m = re.match(r"^(\w+)\s+(\d+)%\s+not reached", line)
            if m:
                out[(m.group(1), int(m.group(2)))] = None
    return out


def check_report(label, rows, expect):
    for key, e in expect.items():
        check_energy(f"{label} {key[0]} {key[1]}%", to_joules(rows[key]) if rows.get(key) else None, e)


# N=400, validation selection, test energy, five seeds, dense schedule (Poisson inputs): the 9 Nov table
N400 = {
    "HZO": {("postwin", 70): "9.2 nJ", ("nearest", 70): "7.93 nJ", ("all2all", 70): "6.21 nJ", ("oja", 70): "95.4 nJ",
            ("postwin", 80): "31.9 nJ", ("nearest", 80): "29.2 nJ", ("all2all", 80): "23.3 nJ", ("oja", 80): None,
            ("postwin", 85): "99.8 nJ", ("nearest", 85): None, ("all2all", 85): None, ("oja", 85): None},
    "CMO-HfO2": {("postwin", 70): "124 uJ", ("nearest", 70): "121 uJ", ("all2all", 70): "155 uJ", ("oja", 70): "1.12 mJ",
                 ("postwin", 80): "345 uJ", ("nearest", 80): "436 uJ", ("all2all", 80): "541 uJ", ("oja", 80): None,
                 ("postwin", 85): "964 uJ", ("nearest", 85): None, ("all2all", 85): None, ("oja", 85): None},
    "TiO2": {("postwin", 70): "87.6 uJ", ("nearest", 70): "88.1 uJ", ("all2all", 70): "85.1 uJ", ("oja", 70): "229 uJ",
             ("postwin", 80): "307 uJ", ("nearest", 80): "293 uJ", ("all2all", 80): "315 uJ", ("oja", 80): "761 uJ",
             ("postwin", 85): None, ("nearest", 85): None, ("all2all", 85): None, ("oja", 85): None},
}
for d in DEVS:
    check_report(f"N=400 {d}", report_rows(f"n400/early_{d}.jsonl", f"dev_{d}_sf1.05.json", (0.7, 0.8, 0.85)), N400[d])

# 11 Dec 2026: second data set (Fashion-MNIST), N=400, validation selection, test energy, five seeds, dense schedule; targets 55, 60, 65, 68%
FMNIST = {
    "HZO": {
        ("postwin", 55): "9.09 nJ", ("postwin", 60): "16.2 nJ", ("postwin", 65): "28.3 nJ", ("postwin", 68): "59 nJ",
        ("nearest", 55): "10.3 nJ", ("nearest", 60): "19 nJ", ("nearest", 65): "39.9 nJ", ("nearest", 68): "100 nJ",
        ("all2all", 55): "9.41 nJ", ("all2all", 60): "15.8 nJ", ("all2all", 65): "34.3 nJ", ("all2all", 68): "88.1 nJ",
        ("oja", 55): "32 nJ", ("oja", 60): "53.1 nJ", ("oja", 65): None, ("oja", 68): None,
    },
    "CMO-HfO2": {
        ("postwin", 55): "214 uJ", ("postwin", 60): "332 uJ", ("postwin", 65): "742 uJ", ("postwin", 68): "1.63 mJ",
        ("nearest", 55): "228 uJ", ("nearest", 60): "405 uJ", ("nearest", 65): "936 uJ", ("nearest", 68): "1.93 mJ",
        ("all2all", 55): "203 uJ", ("all2all", 60): "366 uJ", ("all2all", 65): "838 uJ", ("all2all", 68): "1.57 mJ",
        ("oja", 55): "537 uJ", ("oja", 60): "1.04 mJ", ("oja", 65): None, ("oja", 68): None,
    },
    "TiO2": {
        ("postwin", 55): "136 uJ", ("postwin", 60): "261 uJ", ("postwin", 65): "600 uJ", ("postwin", 68): "1.48 mJ",
        ("nearest", 55): "168 uJ", ("nearest", 60): "311 uJ", ("nearest", 65): "614 uJ", ("nearest", 68): "1.5 mJ",
        ("all2all", 55): "153 uJ", ("all2all", 60): "274 uJ", ("all2all", 65): "636 uJ", ("all2all", 68): "1.54 mJ",
        ("oja", 55): "175 uJ", ("oja", 60): "316 uJ", ("oja", 65): None, ("oja", 68): None,
    },
}
for d in DEVS:
    check_report(f"Fashion-MNIST N=400 {d}", report_rows(f"fmnist/early_{d}.jsonl", f"dev_{d}_sf1.05.json", (0.55, 0.6, 0.65, 0.68)), FMNIST[d])



def ceilings(path, by_variant=False):
    """Per rule (or per variant): the configuration with the highest validation peak (mean over seeds); its test accuracy at that
    checkpoint and its peak test accuracy."""
    g = defaultdict(lambda: defaultdict(list))
    for line in open(os.path.join(R, path)):
        r = json.loads(line)
        g[(r["rule"], r["ep"], r["em_ratio"], r["eh"], r.get("variant"))][r["samples"]].append((r["acc_val"], r["acc"]))
    out = {}
    for k, cp in g.items():
        ss = sorted(cp)
        mv = {s: st.mean(a for a, _ in cp[s]) for s in ss}
        mt = {s: st.mean(b for _, b in cp[s]) for s in ss}
        pv = max(mv, key=mv.get)
        name = k[4] if by_variant else k[0]
        if name not in out or mv[pv] > out[name][0]:
            out[name] = (mv[pv], mt[pv], max(mt.values()))
    return out


# accuracy ceiling at N=400 (50,000 samples): test peak of the configuration with the highest validation peak
CEIL = {"HZO": (87.4, 84.5, 85.0, 82.3), "CMO-HfO2": (88.7, 84.9, 84.6, 81.6), "TiO2": (87.6, 85.7, 85.2, 81.6)}
for d in DEVS:
    c = ceilings(f"n400/final_{d}.jsonl")
    for rule, e in zip(("postwin", "nearest", "all2all", "oja"), CEIL[d]):
        check_peak(f"N=400 ceiling {d} {rule} (test peak)", c[rule][2], e)

# VDSP and postwin on leaky inputs: split the mixed files by scheme
SCHEMES = ("lif", "paper", "hold")
for d in DEVS:
    for tag, src in (("e100", f"vdsp_dense/e100_{d}.jsonl"), ("v400", f"vdsp_dense/vdsp400_{d}.jsonl"), ("lif400", f"vdsp_dense/lif400_{d}.jsonl")):
        split_vdsp.split(os.path.join(R, src), os.path.join(TMP.name, f"{tag}_{d}"))
V100 = {  # N=100 energy to 70% / 75% (test selection, five seeds) and peak accuracy: lif, paper scheme, silent inputs held
    "HZO": {0.7: ("3.3 nJ", "8.8 nJ", "10.9 nJ"), 0.75: ("14.3 nJ", None, "40.3 nJ"), "peak": (76.5, 72.3, 77.2)},
    "CMO-HfO2": {0.7: ("85.5 uJ", "148 uJ", "227 uJ"), 0.75: ("178 uJ", None, None), "peak": (79.0, 73.7, 71.7)},
    "TiO2": {0.7: ("88.5 uJ", "154 uJ", "227 uJ"), 0.75: ("156 uJ", None, "862 uJ"), "peak": (77.9, 72.7, 75.8)},
}
for d in DEVS:
    for sch, i in zip(SCHEMES, range(3)):
        f = os.path.relpath(os.path.join(TMP.name, f"e100_{d}_{sch}.jsonl"), R)
        rule = "postwin" if sch == "lif" else "vdsp"
        for t in (0.7, 0.75):
            check_energy(f"dense N=100 {d} {sch} {int(t * 100)}%", best(f, f"dev_{d}_sf1.05.json", t, 5).get(rule), V100[d][t][i])
        check_peak(f"dense N=100 {d} {sch} peak", peak_of_mean(f, 5).get(rule), V100[d]["peak"][i])
V400 = {  # N=400 test energy at 70, 80, 85% (validation selection): lif, paper scheme, silent inputs held
    "HZO": ("5.24 nJ", "15.0 nJ", "15.4 nJ", "15.6 nJ", "53.9 nJ", "44.0 nJ", "74.2 nJ", None, "128 nJ"),
    "CMO-HfO2": ("106 uJ", "159 uJ", "172 uJ", "313 uJ", "753 uJ", "439 uJ", "926 uJ", None, None),
    "TiO2": ("89.6 uJ", "122 uJ", "230 uJ", "254 uJ", "546 uJ", "607 uJ", "686 uJ", None, "3.31 mJ"),
}
for d in DEVS:
    exps = iter(V400[d])
    for t in (70, 80, 85):
        for sch in SCHEMES:
            src = "lif400" if sch == "lif" else "v400"
            rows = report_rows(os.path.relpath(os.path.join(TMP.name, f"{src}_{d}_{sch}.jsonl"), R), f"dev_{d}_sf1.05.json", (0.7, 0.8, 0.85))
            rule = "postwin" if sch == "lif" else "vdsp"
            e = next(exps)
            check_energy(f"N=400 {d} {sch} {t}%", to_joules(rows[(rule, t)]) if rows.get((rule, t)) else None, e)
# VDSP accuracy ceiling at N=400: test accuracy at the checkpoint where the mean validation accuracy peaks (one threshold per scheme)
VC = {"HZO": (85.7, 87.9), "CMO-HfO2": (83.7, 84.2), "TiO2": (82.8, 86.9)}
for d in DEVS:
    c = ceilings(f"vdsp_dense/vdsp400L_{d}.jsonl", by_variant=True)
    paper = [v for k, v in c.items() if "P_VBG" not in k][0]
    hold = [v for k, v in c.items() if "P_VBG" in k][0]
    check_peak(f"VDSP N=400 ceiling {d} paper scheme", paper[1], VC[d][0])
    check_peak(f"VDSP N=400 ceiling {d} silent inputs held", hold[1], VC[d][1])

# 11 Nov 2026: reference scale (thermo_ref.py), N=400 (validation selection, test counts) and N=100 dense (selection and report on test)
def g2(x):
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


def span(vals, f):
    a, b = f(min(vals)), f(max(vals))
    return a if a == b else f"{a} to {b}"


def check_str(label, got, want):
    global bad
    ok = got == want
    print(f"{'ok ' if ok else 'BAD'} {label}: expected {want}, got {got}")
    bad += not ok


def floor_rows(d, path, sel, targets):
    dev = em.load_device(json.load(open(os.path.join(R, f"dev_{d}_sf1.05.json"))))
    return tr.report(em.load_runs(os.path.join(R, path)), dev, targets, 5, sel, "acc", 300.0, 0.5, 0)


# write gap (pulses), total gap, joules per pulse, share of E_ref from the stored parameters M, write gap counting operations, share of energy that is read
FLOOR = {
    ("HZO", 0.7): ("4.3e4 to 5.2e4", "2.9e5 to 4.4e6", "1.1e-15 to 1.2e-15", "25 to 34%", "4.3e4 to 6.9e4", "82 to 99%"),
    ("HZO", 0.8): ("6.1e4 to 6.9e4", "4.7e5 to 9.3e5", "1.2e-15 to 1.3e-15", "11 to 16%", "6.1e4 to 8.9e4", "85 to 93%"),
    ("HZO", 0.85): ("7.7e4", "2.7e5", "1.3e-15", "1%", "7.7e4", "71%"),
    ("CMO-HfO2", 0.7): ("2.4e9 to 2.7e9", "1.0e10 to 9.3e10", "6.0e-11 to 6.5e-11", "37 to 42%", "2.4e9 to 2.8e9", "74 to 97%"),
    ("CMO-HfO2", 0.8): ("3.9e9 to 4.1e9", "6.7e9 to 2.4e10", "6.1e-11 to 7.3e-11", "9 to 20%", "4.0e9 to 4.1e9", "42 to 83%"),
    ("CMO-HfO2", 0.85): ("4.2e9", "7.9e9", "6.2e-11", "4%", "4.3e9", "47%"),
    ("TiO2", 0.7): ("2.9e9 to 3.5e9", "7.9e9 to 2.2e10", "7.5e-11 to 8.8e-11", "41 to 47%", "2.9e9 to 3.5e9", "58 to 87%"),
    ("TiO2", 0.8): ("4.9e9 to 5.4e9", "1.3e10 to 3.9e10", "9.1e-11 to 1.0e-10", "19 to 24%", "4.9e9 to 5.4e9", "61 to 87%"),
}
def pspan(vals):
    a, b = f"{min(vals):.0f}", f"{max(vals):.0f}"
    return f"{a}%" if a == b else f"{a} to {b}%"


for d in DEVS:
    rows = floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.7, 0.75, 0.8, 0.85))
    for t in (0.7, 0.8, 0.85):
        rs = [r for r in rows if r["target"] == t and r.get("reached")]
        if (d, t) not in FLOOR:
            check_str(f"reference scale N=400 {d} {int(t * 100)}% has no rule reaching it", str(len(rs)), "0")
            continue
        got = (span([r["gw_pulses"] for r in rs], g2), span([r["gt_pulses"] for r in rs], g2),
               span([r["e_write"] / r["pulses"] for r in rs], g2), pspan([100 * r["M"] / (r["pulses"] + r["M"]) for r in rs]),
               span([r["gw_ops"] for r in rs], g2), pspan([100 * (1 - r["e_write"] / r["e_total"]) for r in rs]))
        for name, g, w in zip(("write gap", "total gap", "J per pulse", "M share", "write gap per op", "read share"), got, FLOOR[(d, t)]):
            check_str(f"reference scale N=400 {d} {int(t * 100)}% {name}", g, w)
# largest ratio between rules of the write gap at one target (70, 75 and 80%), pulses and operations
RATIO = {"HZO": (1.21, 1.59), "CMO-HfO2": (1.13, 1.15), "TiO2": (1.21, 1.21)}
for d in DEVS:
    rows = floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.7, 0.75, 0.8))
    for k, want in zip(("gw_pulses", "gw_ops"), RATIO[d]):
        worst = max(max(r[k] for r in rows if r["target"] == t and r.get("reached")) / min(r[k] for r in rows if r["target"] == t and r.get("reached")) for t in (0.7, 0.75, 0.8))
        check_str(f"reference scale N=400 {d} largest ratio of {k} between rules", f"{worst:.2f}", f"{want:.2f}")
rows = floor_rows("HZO", "n400/early_HZO.jsonl", "acc_val", (0.7,))
by_rule = {r["rule"]: r for r in rows if r.get("reached")}
check_str("reference scale HZO 70% reads, oja", g2(by_rule["oja"]["reads"]), "1.6e9")
check_str("reference scale HZO 70% reads, all2all", g2(by_rule["all2all"]["reads"]), "8.3e7")
check_str("reference scale HZO postwin write gap 70% then 85%", f"{g2(floor_rows('HZO', 'n400/early_HZO.jsonl', 'acc_val', (0.7,))[-1]['gw_pulses'])} then {g2(floor_rows('HZO', 'n400/early_HZO.jsonl', 'acc_val', (0.85,))[-1]['gw_pulses'])}", "4.3e4 then 7.7e4")
check_str("Landauer value kT ln 2 at 300 K", g2(tr.e_bit(300.0, 0.5)), "2.9e-21")
check_str("reference scale per pulse b kT ln 2, HZO (6 bits) and CMO-HfO2 (5 bits)", f"{g2(6 * tr.e_bit(300.0, 0.5))} and {g2(5 * tr.e_bit(300.0, 0.5))}", "1.7e-20 and 1.4e-20")
# 11 Nov 2026: statements in the reference-scale section of the paper that are not in the table above
STATES = {"HZO": (57, 6), "CMO-HfO2": (26, 5), "TiO2": (22, 5)}
for d in DEVS:
    recs = em.load_runs(os.path.join(R, f"n400/early_{d}.jsonl"))
    ns = {cfg[2] for cfg in recs}  # CONFIG_KEYS = rule, N, n_states, ...
    check_str(f"reference scale {d} states and bits", f"{sorted(ns)[0]} and {tr.bits_for(sorted(ns)[0])}" if len(ns) == 1 else "mixed", f"{STATES[d][0]} and {STATES[d][1]}")
    rows70 = floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.7,))
    check_str(f"reference scale {d} N=400 M", str({r["M"] for r in rows70 if r.get("reached")}), "{313600}")
NRULES = {("HZO", 0.7): 4, ("HZO", 0.8): 3, ("HZO", 0.85): 1, ("CMO-HfO2", 0.7): 4, ("CMO-HfO2", 0.8): 3, ("CMO-HfO2", 0.85): 1, ("TiO2", 0.7): 4, ("TiO2", 0.8): 4}
for d in DEVS:
    rs_all = floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.7, 0.8, 0.85))
    for t in (0.7, 0.8, 0.85):
        n = len([r for r in rs_all if r["target"] == t and r.get("reached")])
        check_str(f"reference scale {d} {int(t * 100)}% number of rules reaching it", str(n), str(NRULES.get((d, t), 0)))
rows = {d: [r for r in floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.7,)) if r.get("reached")] for d in DEVS}
check_str("reference scale HZO 70% write energy, largest ratio between rules", f"{max(r['e_write'] for r in rows['HZO']) / min(r['e_write'] for r in rows['HZO']):.1f}", "1.6")
check_str("reference scale HZO 70% write gap, largest ratio between rules", f"{max(r['gw_pulses'] for r in rows['HZO']) / min(r['gw_pulses'] for r in rows['HZO']):.2f}", "1.21")
for d in DEVS:
    top = max(rows[d], key=lambda r: r["gt_pulses"])["rule"]
    check_str(f"reference scale {d} 70% rule with the largest total gap", top, "oja")
check_str("reference scale read share at 70% over all devices", pspan([100 * (1 - r["e_write"] / r["e_total"]) for d in DEVS for r in rows[d]]), "58 to 99%")
check_str("reference scale stored-weight share at 70% over all devices", pspan([100 * r["M"] / (r["pulses"] + r["M"]) for d in DEVS for r in rows[d]]), "25 to 47%")
c80 = {r["rule"]: r for r in floor_rows("CMO-HfO2", "n400/early_CMO-HfO2.jsonl", "acc_val", (0.8,)) if r.get("reached")}
check_str("reference scale CMO-HfO2 80% postwin over all2all write energy", f"{c80['postwin']['e_write'] / c80['all2all']['e_write']:.1f}", "2.2")
check_str("reference scale CMO-HfO2 80% write energy postwin and all2all in uJ", f"{c80['postwin']['e_write'] * 1e6:.0f} and {c80['all2all']['e_write'] * 1e6:.0f}", "199 and 91")
check_str("reference scale CMO-HfO2 80% write gap postwin and all2all", f"{g2(c80['postwin']['gw_pulses'])} and {g2(c80['all2all']['gw_pulses'])}", "3.9e9 and 4.0e9")
check_str("reference scale CMO-HfO2 80% postwin has the lower write gap", str(c80["postwin"]["gw_pulses"] < c80["all2all"]["gw_pulses"]), "True")
kt2 = tr.e_bit(300.0, 0.5)
check_str("reference scale 1 fJ and 1 pJ over kT ln 2", f"{g2(1e-15 / kt2)} and {g2(1e-12 / kt2)}", "3.5e5 and 3.5e8")
for E, want_hzo, want_other in ((1e-15, "0.12 to 0.15", "7e3 to 1e4"), (1e-12, "1.2e-4 to 1.5e-4", "7 to 10")):
    hz = [r["gw_pulses"] * kt2 / E for r in rows["HZO"]]
    ot = [r["gw_pulses"] * kt2 / E for d in ("CMO-HfO2", "TiO2") for r in rows[d]]
    if E == 1e-15:
        got_hzo = f"{min(hz):.2f} to {max(hz):.2f}"
        got_other = f"{min(ot):.0e} to {max(ot):.0e}".replace("e+0", "e").replace("e+", "e")
    else:
        got_hzo = f"{g2(min(hz))} to {g2(max(hz))}"
        got_other = f"{min(ot):.0f} to {max(ot):.0f}"
    check_str(f"reference scale 70% write gap at E_bit = {E:g} J, HZO", got_hzo, want_hzo)
    check_str(f"reference scale 70% write gap at E_bit = {E:g} J, CMO-HfO2 and TiO2", got_other, want_other)
check_str("reference scale HZO 70% energy per pulse below 6 x 1 fJ", str(max(r["e_write"] / r["pulses"] for r in rows["HZO"]) < 6e-15), "True")
check_str("reference scale delta = 1e-3 divides every gap by", f"{tr.e_bit(300.0, 1e-3) / kt2:.2f}", "9.97")
# further statements of the reference-scale section
spread = []
for d in DEVS:
    rs3 = floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.7, 0.75, 0.8))
    for t in (0.7, 0.75, 0.8):
        j = [r["e_write"] / r["pulses"] for r in rs3 if r["target"] == t and r.get("reached")]
        spread.append(max(j) / min(j))
check_str("reference scale largest ratio of joules per pulse between rules at one target", f"{max(spread):.2f}", "1.19")
ncfg = {}
for d in DEVS:
    cfgs = em.load_runs(os.path.join(R, f"n400/early_{d}.jsonl"))
    for rule in ("all2all", "nearest", "postwin", "oja"):
        ncfg[(d, rule)] = len([c for c in cfgs if c[0] == rule])
check_str("reference scale configurations per rule and device, smallest and largest", f"{min(ncfg.values())} to {max(ncfg.values())}", "1 to 3")
check_str("reference scale configurations of oja per device", str(sorted({v for (d, r), v in ncfg.items() if r == "oja"})), "[1]")
check_str("reference scale CMO-HfO2 80% postwin over all2all pulses", f"{c80['postwin']['pulses'] / c80['all2all']['pulses']:.1f}", "2.6")
check_str("reference scale CMO-HfO2 80% total energy postwin and all2all in uJ", f"{c80['postwin']['e_total'] * 1e6:.0f} and {c80['all2all']['e_total'] * 1e6:.0f}", "345 and 541")
check_str("reference scale CMO-HfO2 80% write gap of postwin within 3% of all2all", str(abs(1 - c80["postwin"]["gw_pulses"] / c80["all2all"]["gw_pulses"]) < 0.03), "True")
r80 = [r for d in DEVS for r in floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", (0.8,)) if r.get("reached")]
check_str("reference scale read share at 80% over all devices", pspan([100 * (1 - r["e_write"] / r["e_total"]) for r in r80]), "42 to 93%")
check_str("reference scale delta = 1e-9 gives E_bit over kT ln 2", f"{tr.e_bit(300.0, 1e-9) / kt2:.0f}", "30")
etr = [max(r["e_total"] for r in rows[d]) / min(r["e_total"] for r in rows[d]) for d in DEVS]
check_str("reference scale total energy, largest ratio between rules at 70%, smallest and largest over devices", f"{min(etr):.1f} to {max(etr):.0f}", "2.7 to 15")

# ---- 13 Nov 2026: three-factor (gated, labelled) arm, rule 6. The numbers are typed in below as the paper states them; the computation reads the raw
# results through n400_report.py and thermo_ref.py and forms the ratios here, independently of gated_report.py.
import math  # noqa: E402

GPG = ("1", "0.3", "0.1", "0.03", "0")
GT = (0.7, 0.75, 0.8, 0.85, 0.88)
GT1 = {("HZO", 70): ("3.66 nJ", "6.21 nJ (all2all)", "0.59"), ("HZO", 80): ("6.39 nJ", "23.3 nJ (all2all)", "0.27"),
       ("HZO", 85): ("9.91 nJ", "99.8 nJ (postwin)", "0.10"), ("CMO-HfO2", 70): ("61.1 uJ", "121 uJ (nearest)", "0.50"),
       ("CMO-HfO2", 80): ("118 uJ", "345 uJ (postwin)", "0.34"), ("CMO-HfO2", 85): ("214 uJ", "964 uJ (postwin)", "0.22"),
       ("TiO2", 70): ("33.1 uJ", "85.1 uJ (all2all)", "0.39"), ("TiO2", 80): ("70.4 uJ", "293 uJ (nearest)", "0.24"),
       ("TiO2", 85): ("138 uJ", "none reaches it", "not comparable")}
GT2 = {("HZO", "0.3"): ("**1.32**", "0.90", "**0.82**", "1.22", "1.16"), ("HZO", "0.1"): ("**1.26**", "**0.80**", "**0.83**", "1.16", "**1.37**"),
       ("HZO", "0.03"): ("**1.28**", "**1.26**", "**1.28**", "**1.37**", "**1.50**"), ("HZO", "0"): ("**1.65**", "**0.84**", "**0.84**", "**1.30**", "**1.51**"),
       ("CMO-HfO2", "0.3"): ("**1.17**", "1.07", "1.04", "0.98", "0.96"), ("CMO-HfO2", "0.1"): ("0.98", "1.02", "0.96", "1.10", "1.09"),
       ("CMO-HfO2", "0.03"): ("1.06", "0.96", "0.93", "1.09", "**1.15**"), ("CMO-HfO2", "0"): ("1.04", "0.88", "**0.93**", "1.01", "**1.20**"),
       ("TiO2", "0.3"): ("**1.14**", "1.02", "1.03", "0.97", "0.99"), ("TiO2", "0.1"): ("0.96", "0.89", "**0.87**", "0.99", "1.02"),
       ("TiO2", "0.03"): ("1.12", "0.90", "**0.85**", "1.08", "1.09"), ("TiO2", "0"): ("**1.41**", "**0.87**", "**0.85**", "1.08", "1.13")}


def grow(d, pg):
    return {round(r["target"], 2): r for r in floor_rows(d, f"gated/final_{d}_pg{pg}.jsonl", "acc_val", GT)}


GR = {(d, pg): grow(d, pg) for d in DEVS for pg in GPG}
BR = {d: floor_rows(d, f"n400/early_{d}.jsonl", "acc_val", GT) for d in DEVS}

# completeness: 25 configurations x five seeds x 14 checkpoints = 1,750 records, and every counter invariant holds
nrec = 0
for d in DEVS:
    for pg in GPG:
        recs = [json.loads(x) for x in open(os.path.join(R, f"gated/final_{d}_pg{pg}.jsonl"))]
        nrec += len(recs)
        per = defaultdict(set)
        for r in recs:
            per[(r["ep"], r["em_ratio"], r["seed"])].add(r["samples"])
        assert all(len(v) == 14 for v in per.values()), (d, pg)
        assert {k[2] for k in per} == {21, 22, 23, 24, 25}
check_str("gated final records (25 configurations x 5 seeds x 14 checkpoints)", str(nrec), "1750")
check_str("gated final runs", str(nrec // 14), "125")
scr = sum(1 for d in DEVS for x in open(os.path.join(R, f"gated/screen_{d}.jsonl")))
check_str("gated one-seed screen runs (stages A, B, B2) over three devices", str(scr // 14), "66")

# Table 1: ungated labelled arm against the cheapest unlabelled rule that reaches the target (selection on validation, energy on test)
for d in DEVS:
    lab = report_rows(f"gated/final_{d}_pg1.jsonl", f"dev_{d}_sf1.05.json", (0.7, 0.8, 0.85))
    unl = report_rows(f"n400/early_{d}.jsonl", f"dev_{d}_sf1.05.json", (0.7, 0.8, 0.85))
    for t in (70, 80, 85):
        e_lab = to_joules(lab[("gated", t)])
        reach = [(to_joules(v), k[0]) for k, v in unl.items() if k[1] == t and v]
        want = GT1[(d, t)]
        check_energy(f"gated Table 1 {d} {t}% labelled arm", e_lab, want[0])
        if reach:
            e, rule = min(reach)
            check_str(f"gated Table 1 {d} {t}% cheapest unlabelled rule", f"{em.fmt_energy(e)} ({rule})", want[1])
            check_str(f"gated Table 1 {d} {t}% ratio", f"{e_lab / e:.2f}", want[2])
        else:
            check_str(f"gated Table 1 {d} {t}% no unlabelled rule", "none reaches it", want[1])


def gratio(d, pg, t, k):
    a, b = GR[(d, pg)][t][k], GR[(d, "1")][t][k]
    q = a / b
    se = q * math.sqrt((GR[(d, pg)][t][k + "_se"] / 100.0) ** 2 + (GR[(d, "1")][t][k + "_se"] / 100.0) ** 2)
    return q, abs(q - 1.0) > 2.0 * se


def gcell(d, pg, t, k):
    q, flag = gratio(d, pg, t, k)
    return f"**{q:.2f}**" if flag else f"{q:.2f}"


for d in DEVS:
    for pg in GPG[1:]:
        got = (gcell(d, pg, 0.7, "e_write"), gcell(d, pg, 0.85, "e_write"), gcell(d, pg, 0.88, "e_write"), gcell(d, pg, 0.85, "e_total"), gcell(d, pg, 0.88, "e_total"))
        check_str(f"gated Table 2 {d} pg {pg} (write 70, 85, 88; total 85, 88)", " ".join(got), " ".join(GT2[(d, pg)]))


def gcount(t, k, below):
    cells = [gratio(d, pg, t, k) for d in DEVS for pg in GPG[1:]]
    sel = [c for c in cells if (c[0] < 1.0) == below]
    return f"{len(sel)} of {len(cells)} ({sum(c[1] for c in sel)} beyond two se)"


check_str("gated write energy below the ungated arm at 88%", gcount(0.88, "e_write", True), "9 of 12 (7 beyond two se)")
check_str("gated write energy below the ungated arm at 85%", gcount(0.85, "e_write", True), "8 of 12 (3 beyond two se)")
check_str("gated write energy above the ungated arm at 70%", gcount(0.7, "e_write", False), "10 of 12 (7 beyond two se)")
check_str("gated total energy below the ungated arm at 88%", gcount(0.88, "e_total", True).split(" (")[0], "2 of 12")
check_str("gated total energy above the ungated arm at 88%", gcount(0.88, "e_total", False), "10 of 12 (5 beyond two se)")
check_str("gated total energy below the ungated arm beyond two se, any of five targets",
          str(sum(1 for t in GT for d in DEVS for pg in GPG[1:] if gratio(d, pg, t, "e_total")[0] < 1.0 and gratio(d, pg, t, "e_total")[1])), "0")
check_str("gated write energy at 70%, largest ratio", f"{max(gratio(d, pg, 0.7, 'e_write')[0] for d in DEVS for pg in GPG[1:]):.2f}", "1.65")
check_str("gated total energy at 88%, largest ratio", f"{max(gratio(d, pg, 0.88, 'e_total')[0] for d in DEVS for pg in GPG[1:]):.2f}", "1.51")
for d, want in (("HZO", "1.16 to 1.51"), ("CMO-HfO2", "0.96 to 1.20"), ("TiO2", "0.99 to 1.13")):
    v = [gratio(d, pg, 0.88, "e_total")[0] for pg in GPG[1:]]
    check_str(f"gated total energy at 88% across gate levels, {d}", f"{min(v):.2f} to {max(v):.2f}", want)
v = [gratio("HZO", pg, 0.88, "e_write")[0] for pg in ("0.3", "0.1", "0")]
check_str("gated write energy at 88% on HZO, pg 0.3, 0.1, 0", f"{min(v):.2f} to {max(v):.2f}", "0.82 to 0.84")
v = [gratio("TiO2", pg, 0.88, "e_write")[0] for pg in ("0.1", "0.03", "0")]
check_str("gated write energy at 88% on TiO2, pg 0.1, 0.03, 0", f"{min(v):.2f} to {max(v):.2f}", "0.85 to 0.87")
v = [gratio("CMO-HfO2", pg, 0.88, "e_write")[0] for pg in GPG[1:]]
check_str("gated write energy at 88% on CMO-HfO2", f"{min(v):.2f} to {max(v):.2f}", "0.93 to 1.04")


def reductions(d):
    return [100 * (1 - gratio(d, pg, t, "e_write")[0]) for pg in GPG[1:] for t in (0.8, 0.85, 0.88) if gratio(d, pg, t, "e_write")[0] < 1 and gratio(d, pg, t, "e_write")[1]]


check_str("gated write reduction beyond two se, HZO at 80 to 88%", f"{min(reductions('HZO')):.0f} to {max(reductions('HZO')):.0f}%", "16 to 20%")
check_str("gated write reduction beyond two se, TiO2 at 80 to 88%", f"{min(reductions('TiO2')):.0f} to {max(reductions('TiO2')):.0f}%", "13 to 15%")
check_str("gated write reduction beyond two se, CMO-HfO2 at 80 to 88%", f"{max(reductions('CMO-HfO2')):.0f}%", "7%")


cells = [(d, pg, t) for d in DEVS for pg in GPG[1:] for t in GT if gratio(d, pg, t, "e_write")[0] < 1 and gratio(d, pg, t, "e_write")[1]]
check_str("gated write energy lower beyond two se, cells of 60", f"{len(cells)} of {len(DEVS) * len(GPG[1:]) * len(GT)}", "12 of 60")
check_str("gated write energy lower beyond two se, targets below 85% (device, gate, target)", str(sorted((d, pg, t) for d, pg, t in cells if t < 0.85)), "[('HZO', '0.1', 0.8), ('HZO', '0.3', 0.8)]")
check_str("gated write energy at 80% on HZO, pg 0.3 and 0.1", str([f"{gratio('HZO', pg, 0.8, 'e_write')[0]:.2f}" for pg in ("0.3", "0.1")]), "['0.83', '0.81']")


def gep(d, pg, t):
    return float(GR[(d, pg)][t]["config"].split("ep=")[1].split()[0])


check_str("gated learning rate at 80% on HZO, pg 1, 0.3, 0.1", str([gep("HZO", pg, 0.8) for pg in ("1", "0.3", "0.1")]), "[0.04, 0.04, 0.04]")


check_str("gated learning rate at 85 and 88%, HZO pg 1, 0.3, 0.1, 0", str([(gep("HZO", pg, 0.85), gep("HZO", pg, 0.88)) for pg in ("1", "0.3", "0.1", "0")]), "[(0.04, 0.04), (0.04, 0.04), (0.04, 0.04), (0.04, 0.04)]")
check_str("gated learning rate at 85 and 88%, CMO-HfO2 pg 1 then the four gated levels", str(sorted({(gep("CMO-HfO2", pg, 0.85), gep("CMO-HfO2", pg, 0.88)) for pg in GPG[1:]})) + str((gep("CMO-HfO2", "1", 0.85), gep("CMO-HfO2", "1", 0.88))), "[(0.04, 0.04)](0.02, 0.02)")
check_str("gated learning rate at 85 and 88%, TiO2 pg 1 then the four gated levels", str(sorted({(gep("TiO2", pg, 0.85), gep("TiO2", pg, 0.88)) for pg in GPG[1:]})) + str((gep("TiO2", "1", 0.85), gep("TiO2", "1", 0.88))), "[(0.02, 0.02)](0.01, 0.01)")

# text of the first comparison
r1 = {t: [GR[(d, "1")][t]["e_total"] / min(r["e_total"] for r in BR[d] if round(r["target"], 2) == t and r.get("reached")) for d in DEVS
          if any(round(r["target"], 2) == t and r.get("reached") for r in BR[d])] for t in (0.7, 0.8, 0.85)}
check_str("gated over cheapest unlabelled rule at 70%", f"{min(r1[0.7]):.2f} to {max(r1[0.7]):.2f}", "0.39 to 0.59")
check_str("gated over cheapest unlabelled rule at 80%", f"{min(r1[0.8]):.2f} to {max(r1[0.8]):.2f}", "0.24 to 0.34")
check_str("gated over postwin at 85%, HZO and CMO-HfO2", " and ".join(f"{x:.2f}" for x in r1[0.85]), "0.10 and 0.22")
lab70 = [GR[(d, "1")][0.7]["samples"] for d in DEVS]
stdp70 = [r["samples"] for d in DEVS for r in BR[d] if round(r["target"], 2) == 0.7 and r["rule"] in ("postwin", "nearest", "all2all") and r.get("reached")]
check_str("gated samples to 70% (ungated arm)", f"{min(lab70):,.0f} to {max(lab70):,.0f}", "506 to 539")
check_str("STDP-type rules samples to 70%", f"{min(stdp70):,.0f} to {max(stdp70):,.0f}", "799 to 1,376")
rs = [100 * (1 - GR[(d, "1")][t]["e_write"] / GR[(d, "1")][t]["e_total"]) for d in DEVS for t in GT]
check_str("gated read share of modelled energy, ungated arm, 70 to 88%", f"{min(rs):.0f} to {max(rs):.0f}%", "62 to 84%")
w70 = [GR[(d, "1")][0.7]["e_write"] / next(r["e_write"] for r in BR[d] if r["rule"] == "postwin" and round(r["target"], 2) == 0.7) for d in DEVS]
check_str("gated write energy at 70% over postwin", f"{min(w70):.2f} to {max(w70):.2f}", "0.34 to 0.83")
check_str("gated reaches 88% on every seed, all devices", str(all(GR[(d, "1")][0.88].get("reached") and GR[(d, "1")][0.88]["n"] == 5 for d in DEVS)), "True")
check_str("unlabelled rules reaching 88% or (TiO2) 85% in the dense runs", str(sum(1 for d in DEVS for r in BR[d] if (round(r["target"], 2) == 0.88 or (d == "TiO2" and round(r["target"], 2) == 0.85)) and r.get("reached"))), "0")


def final_mean(d, pg, ep, n, key):
    rs = [json.loads(x) for x in open(os.path.join(R, f"gated/final_{d}_pg{pg}.jsonl"))]
    rs = [r for r in rs if abs(r["ep"] - ep) < 1e-12 and r["samples"] == n]
    assert len(rs) == 5
    return sum(r[key] if isinstance(key, str) else key(r) for r in rs) / 5


acc20 = [final_mean(d, "1", gep(d, "1", 0.88), 20000, "acc") for d in DEVS]
check_str("gated mean test accuracy at 20,000 samples, ungated arm", f"{100 * min(acc20):.1f} to {100 * max(acc20):.1f}%", "90.2 to 92.0%")
dacc = [100 * (final_mean(d, "1", gep(d, "1", 0.88), 20000, "acc") - final_mean(d, "1", gep(d, "1", 0.88), 7500, "acc")) for d in DEVS]
check_str("gated accuracy change from 7,500 to 20,000 samples is below 1 point", str(all(abs(x) < 1.0 for x in dacc)), "True")

# mechanism on HZO at a fixed 20,000 samples, learning rate 0.04 for both
pul = lambda r: r["pulses_ltp"] + r["pulses_ltd"]
o1, g1, p1 = (final_mean("HZO", "1", 0.04, 20000, k) for k in ("out_spikes", "gate_open", pul))
o0, g0, p0 = (final_mean("HZO", "0", 0.04, 20000, k) for k in ("out_spikes", "gate_open", pul))
check_str("gated HZO pg 0 share of output spikes that write at 20,000 samples", f"{100 * g0 / o0:.0f}% against {100 * g1 / o1:.0f}%", "22% against 100%")
check_str("gated HZO pulses per write event, pg 0 against pg 1", f"{p0 / g0:.0f} against {p1 / g1:.0f}", "195 against 84")
check_str("gated HZO pulses over the run, pg 0 over pg 1", f"{p0 / p1:.2f}", "0.47")
h0, h1 = GR[("HZO", "0")][0.88], GR[("HZO", "1")][0.88]
check_str("gated HZO pulses at 88%, pg 0 over pg 1", f"{h0['pulses'] / h1['pulses']:.2f}", "0.87")
check_str("gated HZO samples at 88%, pg 0 over pg 1", f"{h0['samples'] / h1['samples']:.2f} ({h0['samples']:,.0f} against {h1['samples']:,.0f})", "1.61 (3,047 against 1,889)")

# reference scale at 70%
BG = {"HZO": ("4.3e4 to 5.2e4", "2.9e5 to 4.4e6"), "CMO-HfO2": ("2.4e9 to 2.7e9", "1.0e10 to 9.3e10"), "TiO2": ("2.9e9 to 3.5e9", "7.9e9 to 2.2e10")}
GG = {"HZO": ("4.2e4 to 5.2e4", "2.1e5 to 2.7e5", "1.23"), "CMO-HfO2": ("1.9e9 to 2.1e9", "7.2e9 to 7.7e9", "1.12"), "TiO2": ("1.8e9 to 2.3e9", "4.9e9 to 5.7e9", "1.31")}
GE = {"HZO": "1.65", "CMO-HfO2": "1.20", "TiO2": "1.47"}
for d in DEVS:
    wg = [GR[(d, pg)][0.7]["gw_pulses"] for pg in GPG]
    tg = [GR[(d, pg)][0.7]["gt_pulses"] for pg in GPG]
    ew = [GR[(d, pg)][0.7]["e_write"] for pg in GPG]
    check_str(f"gated write gap at 70% over the five gate levels, {d}", span(wg, g2), GG[d][0])
    check_str(f"gated total gap at 70% over the five gate levels, {d}", span(tg, g2), GG[d][1])
    check_str(f"gated largest ratio between gate levels in the write gap at 70%, {d}", f"{max(wg) / min(wg):.2f}", GG[d][2])
    check_str(f"gated largest ratio between gate levels in the write energy at 70%, {d}", f"{max(ew) / min(ew):.2f}", GE[d])
    base70 = [r for r in BR[d] if round(r["target"], 2) == 0.7 and r.get("reached")]
    check_str(f"baseline write gap at 70%, {d}", span([r["gw_pulses"] for r in base70], g2), BG[d][0])
    check_str(f"baseline total gap at 70%, {d}", span([r["gt_pulses"] for r in base70], g2), BG[d][1])

# 2 Dec 2026: ten seeds (21 to 30) on HZO. ten_HZO_pg*.jsonl = final (seeds 21 to 25) + ext (26 to 30; ext_HZO_pg1 was first produced on another machine).
TEN = {pg: {round(r["target"], 2): r for r in floor_rows("HZO", f"gated/ten_HZO_pg{pg}.jsonl", "acc_val", GT)} for pg in GPG}
EXT = {pg: {round(r["target"], 2): r for r in floor_rows("HZO", f"gated/ext_HZO_pg{pg}.jsonl", "acc_val", GT)} for pg in GPG}
tn = tr_ = 0
for pg in GPG:
    fin = [json.loads(x) for x in open(os.path.join(R, f"gated/final_HZO_pg{pg}.jsonl"))]
    ext = [json.loads(x) for x in open(os.path.join(R, f"gated/ext_HZO_pg{pg}.jsonl"))]
    ten = [json.loads(x) for x in open(os.path.join(R, f"gated/ten_HZO_pg{pg}.jsonl"))]
    assert ten == fin + ext, pg
    per = defaultdict(set)
    for r in ten:
        per[(r["ep"], r["em_ratio"], r["seed"])].add(r["samples"])
    assert all(len(v) == 14 for v in per.values()) and {k[2] for k in per} == set(range(21, 31)), pg
    assert {r["seed"] for r in ext} == {26, 27, 28, 29, 30} and {r["seed"] for r in fin} == {21, 22, 23, 24, 25}
    tn += len(ten)
    tr_ += len(per)
check_str("ten-seed HZO records and runs (ten = final + ext, seeds 21 to 30, 14 checkpoints)", f"{tn} records, {tr_} runs", "1260 records, 90 runs")
check_str("ten-seed HZO ungated labelled arm, total energy at 70, 75, 80, 85, 88%", " ".join(em.fmt_energy(TEN["1"][t]["e_total"]) for t in GT), "3.7 nJ 4.74 nJ 6.67 nJ 10.3 nJ 16.5 nJ")
check_str("ten-seed HZO ungated labelled arm, standard error of total energy (%)", " ".join(f"{TEN['1'][t]['e_total_se']:.1f}" for t in GT), "3.1 5.6 3.8 4.2 4.2")
check_str("five-seed HZO ungated labelled arm, total energy at 75% (moved by the extra seeds)", em.fmt_energy(GR[("HZO", "1")][0.75]["e_total"]), "4.5 nJ")


def tratio(pg, t, k):
    q = TEN[pg][t][k] / TEN["1"][t][k]
    se = q * math.sqrt((TEN[pg][t][k + "_se"] / 100.0) ** 2 + (TEN["1"][t][k + "_se"] / 100.0) ** 2)
    return q, abs(q - 1.0) > 2.0 * se


def tcell(pg, t, k):
    q, flag = tratio(pg, t, k)
    return f"**{q:.2f}**" if flag else f"{q:.2f}"


TT2 = {"0.3": ("**1.29** **0.80** **0.80** **0.83** **0.81**", "0.99 0.99 1.02 1.12 **1.13**"),
       "0.1": ("**1.28** **0.83** **0.79** **0.77** **0.79**", "1.04 1.11 1.08 **1.12** **1.28**"),
       "0.03": ("**1.25** 1.07 **1.10** **0.88** **0.86**", "1.03 1.08 **1.13** **1.39** **1.54**"),
       "0": ("**1.25** 1.03 **0.80** **0.84** **0.83**", "1.03 1.03 **1.12** **1.31** **1.49**")}
for pg in GPG[1:]:
    check_str(f"ten-seed HZO gated pg {pg}, write energy against pg 1 at 70, 75, 80, 85, 88%", " ".join(tcell(pg, t, "e_write") for t in GT), TT2[pg][0])
    check_str(f"ten-seed HZO gated pg {pg}, total energy against pg 1 at 70, 75, 80, 85, 88%", " ".join(tcell(pg, t, "e_total") for t in GT), TT2[pg][1])
wcells = [(pg, t) for pg in GPG[1:] for t in GT]
wlow = [tratio(pg, t, "e_write") for pg, t in wcells if tratio(pg, t, "e_write")[0] < 1 and tratio(pg, t, "e_write")[1]]
check_str("ten-seed HZO write energy lower beyond two se, cells of 20", f"{len(wlow)} of {len(wcells)}", "13 of 20")
check_str("ten-seed HZO write energy lower beyond two se, size of the reduction", f"{100 * (1 - max(q for q, f in wlow)):.0f} to {100 * (1 - min(q for q, f in wlow)):.0f}%", "12 to 23%")
check_str("ten-seed HZO write energy lower beyond two se, targets", str(sorted({t for pg, t in wcells if tratio(pg, t, 'e_write')[0] < 1 and tratio(pg, t, 'e_write')[1]})), "[0.75, 0.8, 0.85, 0.88]")
check_str("ten-seed HZO write energy higher beyond two se, cells of 20", str(sum(1 for pg, t in wcells if tratio(pg, t, "e_write")[0] > 1 and tratio(pg, t, "e_write")[1])), "5")
check_str("ten-seed HZO total energy lower beyond two se, cells of 20", str(sum(1 for pg, t in wcells if tratio(pg, t, "e_total")[0] < 1 and tratio(pg, t, "e_total")[1])), "0")
check_str("ten-seed HZO total energy higher beyond two se, cells of 20", str(sum(1 for pg, t in wcells if tratio(pg, t, "e_total")[0] > 1 and tratio(pg, t, "e_total")[1])), "9")
check_str("ten-seed HZO total energy against pg 1, smallest and largest ratio", f"{min(tratio(pg, t, 'e_total')[0] for pg, t in wcells):.2f} to {max(tratio(pg, t, 'e_total')[0] for pg, t in wcells):.2f}", "0.99 to 1.54")
# quoted in the paper: the five-seed HZO flags, the share of the write energy, the samples and total ratios at 85 and 88%
def fratio(pg, t, k):
    a, b = GR[("HZO", pg)][t], GR[("HZO", "1")][t]
    q = a[k] / b[k]
    se = q * math.sqrt((a[k + "_se"] / 100.0) ** 2 + (b[k + "_se"] / 100.0) ** 2)
    return q, abs(q - 1.0) > 2.0 * se


def fcount(k, lower):
    return sum(1 for pg, t in wcells if fratio(pg, t, k)[1] and (fratio(pg, t, k)[0] < 1) == lower)


check_str("five-seed HZO write energy lower, higher beyond two se (cells of 20)", f"{fcount('e_write', True)}, {fcount('e_write', False)}", "7, 6")
check_str("five-seed HZO total energy lower, higher beyond two se (cells of 20)", f"{fcount('e_total', True)}, {fcount('e_total', False)}", "0, 5")
shares = [TEN["1"][t]["e_write"] / TEN["1"][t]["e_total"] for t in GT]
check_str("ten-seed HZO ungated arm, write energy as a share of the total, smallest and largest (%)", f"{100 * min(shares):.0f} to {100 * max(shares):.0f}", "16 to 24")
check_str("ten-seed HZO gated, total energy ratio at 85 and 88%, smallest and largest", f"{min(tratio(pg, t, 'e_total')[0] for pg in GPG[1:] for t in (0.85, 0.88)):.2f} to {max(tratio(pg, t, 'e_total')[0] for pg in GPG[1:] for t in (0.85, 0.88)):.2f}", "1.12 to 1.54")
check_str("ten-seed HZO gated, samples ratio at 85 and 88%, smallest and largest", f"{min(tratio(pg, t, 'samples')[0] for pg in GPG[1:] for t in (0.85, 0.88)):.2f} to {max(tratio(pg, t, 'samples')[0] for pg in GPG[1:] for t in (0.85, 0.88)):.2f}", "1.18 to 1.64")
# ungated labelled arm against the cheapest unlabelled rule (five seeds) with ten seeds on the labelled side
unl_h = report_rows("n400/early_HZO.jsonl", "dev_HZO_sf1.05.json", (0.7, 0.75, 0.8, 0.85))
rat = []
for t in (70, 75, 80, 85):
    reach = [to_joules(v) for k, v in unl_h.items() if k[1] == t and v]
    rat.append(TEN["1"][t / 100]["e_total"] / min(reach))
check_str("ten-seed HZO ungated labelled arm against the cheapest unlabelled rule, 70, 75, 80, 85%", " ".join(f"{x:.2f}" for x in rat), "0.60 0.46 0.29 0.10")
# did the extra seeds move the ungated baseline? seeds 26 to 30 on their own against seeds 21 to 25 (each batch selects its configuration on validation)
bc = []
for pg in GPG:
    for t in GT:
        a, b = GR[("HZO", pg)][t], EXT[pg][t]
        q = b["e_total"] / a["e_total"]
        se = q * math.sqrt((a["e_total_se"] / 100.0) ** 2 + (b["e_total_se"] / 100.0) ** 2)
        bc.append((pg, t, q, abs(q - 1.0) > 2.0 * se))
check_str("HZO seeds 26 to 30 against 21 to 25, total energy: cells costlier, cells beyond two se", f"{sum(1 for c in bc if c[2] > 1)} of {len(bc)}, {sum(1 for c in bc if c[3])}", "16 of 25, 1")
check_str("HZO seeds 26 to 30 against 21 to 25, the cell beyond two se (pg, target, ratio)", str([(c[0], c[1], f"{c[2]:.2f}") for c in bc if c[3]]), "[('0.1', 0.88, '0.87')]")
check_str("HZO seeds 26 to 30 against 21 to 25, ungated labelled arm at 70, 75, 80, 85, 88%", " ".join(f"{c[2]:.2f}" for c in bc if c[0] == "1"), "1.02 1.11 1.09 1.07 1.00")
check_str("HZO seeds 26 to 30 against 21 to 25, mean ratio over the 25 cells", f"{sum(c[2] for c in bc) / len(bc):.2f}", "1.03")


DEV10 = {
    "CMO-HfO2": {
        "size": "840 records, 60 runs",
        "total": "61.6 uJ 89.2 uJ 126 uJ 205 uJ 333 uJ",
        "se": "4.0 8.3 5.0 4.6 2.0",
        "t2": {"0.3": ("**1.14** 1.04 **1.14** **1.12** **1.15**", "1.01 0.92 1.03 1.03 1.09"),
               "0.1": ("0.98 0.98 0.99 1.04 1.02", "0.95 0.97 1.00 1.13 **1.18**"),
               "0.03": ("1.03 1.01 0.96 1.01 0.95", "1.04 1.05 1.01 1.17 **1.18**"),
               "0": ("0.99 0.99 0.93 0.95 **0.93**", "1.01 1.04 1.00 1.11 **1.19**")},
        "wcount": "1, 4", "tcount": "0, 3", "wsize": "7 to 7%", "share": "22 to 25",
        "cross": "0.51 0.43 0.36 0.21", "batch": "17 of 25, 2", "batch1": "1.02 1.12 1.14 0.91 0.95", "batchcells": "[('0.3', 0.88, '1.22'), ('0.03', 0.8, '1.22')]", "batchmean": "1.06",
    },
    "TiO2": {
        "size": "1400 records, 100 runs",
        "total": "32.3 uJ 46.8 uJ 70.3 uJ 139 uJ 216 uJ",
        "se": "3.3 4.2 3.7 5.1 5.2",
        "t2": {"0.3": ("**1.16** **1.19** 1.12 1.04 1.00", "1.07 1.11 1.05 0.99 0.96"),
               "0.1": ("1.08 1.04 1.01 **0.89** **0.87**", "1.12 1.11 1.09 1.00 1.03"),
               "0.03": ("1.18 1.08 1.02 0.91 **1.20**", "**1.30** **1.19** **1.16** 1.11 1.06"),
               "0": ("1.03 1.06 1.02 **0.88** **0.86**", "1.13 **1.20** **1.19** 1.08 1.14")},
        "wcount": "4, 3", "tcount": "0, 5", "wsize": "11 to 14%", "share": "34 to 38",
        "cross": "0.38 0.33 0.24", "batch": "17 of 25, 1", "batch1": "0.95 0.87 1.00 1.01 1.02", "batchcells": "[('0.1', 0.7, '1.20')]", "batchmean": "1.02",
    },
}

# 3 Dec 2026: ten seeds (21 to 30) on CMO-HfO2 and TiO2 as well. ext_* for these two devices were first produced on another machine; here they were run again
# and their reports compared line by line with the ones produced there. The literals below are the table cells of those reports.
TEN_D = {}
for d in ("CMO-HfO2", "TiO2"):
    ten_d = {pg: {round(r["target"], 2): r for r in floor_rows(d, f"gated/ten_{d}_pg{pg}.jsonl", "acc_val", GT)} for pg in GPG}
    ext_d = {pg: {round(r["target"], 2): r for r in floor_rows(d, f"gated/ext_{d}_pg{pg}.jsonl", "acc_val", GT)} for pg in GPG}
    nrec = nruns = 0
    for pg in GPG:
        fin = [json.loads(x) for x in open(os.path.join(R, f"gated/final_{d}_pg{pg}.jsonl"))]
        ext = [json.loads(x) for x in open(os.path.join(R, f"gated/ext_{d}_pg{pg}.jsonl"))]
        ten = [json.loads(x) for x in open(os.path.join(R, f"gated/ten_{d}_pg{pg}.jsonl"))]
        assert ten == fin + ext, (d, pg)
        per = defaultdict(set)
        for r in ten:
            per[(r["ep"], r["em_ratio"], r["seed"])].add(r["samples"])
        assert all(len(v) == 14 for v in per.values()) and {k[2] for k in per} == set(range(21, 31)), (d, pg)
        assert {r["seed"] for r in ext} == {26, 27, 28, 29, 30} and {r["seed"] for r in fin} == {21, 22, 23, 24, 25}
        nrec += len(ten)
        nruns += len(per)
    check_str(f"ten-seed {d} records and runs (ten = final + ext, seeds 21 to 30, 14 checkpoints)", f"{nrec} records, {nruns} runs", DEV10[d]["size"])
    check_str(f"ten-seed {d} ungated labelled arm, total energy at 70, 75, 80, 85, 88%", " ".join(em.fmt_energy(ten_d["1"][t]["e_total"]) for t in GT), DEV10[d]["total"])
    check_str(f"ten-seed {d} ungated labelled arm, standard error of total energy (%)", " ".join(f"{ten_d['1'][t]['e_total_se']:.1f}" for t in GT), DEV10[d]["se"])

    def dratio(pg, t, k, ten_d=ten_d):
        q = ten_d[pg][t][k] / ten_d["1"][t][k]
        se = q * math.sqrt((ten_d[pg][t][k + "_se"] / 100.0) ** 2 + (ten_d["1"][t][k + "_se"] / 100.0) ** 2)
        return q, abs(q - 1.0) > 2.0 * se

    def dcell(pg, t, k, dratio=dratio):
        q, flag = dratio(pg, t, k)
        return f"**{q:.2f}**" if flag else f"{q:.2f}"

    for pg in GPG[1:]:
        check_str(f"ten-seed {d} gated pg {pg}, write energy against pg 1 at 70, 75, 80, 85, 88%", " ".join(dcell(pg, t, "e_write") for t in GT), DEV10[d]["t2"][pg][0])
        check_str(f"ten-seed {d} gated pg {pg}, total energy against pg 1 at 70, 75, 80, 85, 88%", " ".join(dcell(pg, t, "e_total") for t in GT), DEV10[d]["t2"][pg][1])
    cells = [(pg, t) for pg in GPG[1:] for t in GT]
    cnt = {}
    for k in ("e_write", "e_total"):
        cnt[k] = (sum(1 for pg, t in cells if dratio(pg, t, k)[1] and dratio(pg, t, k)[0] < 1), sum(1 for pg, t in cells if dratio(pg, t, k)[1] and dratio(pg, t, k)[0] > 1))
    TEN_D[d] = (ten_d, cnt)
    check_str(f"ten-seed {d} write energy beyond two se, lower and higher (cells of 20)", f"{cnt['e_write'][0]}, {cnt['e_write'][1]}", DEV10[d]["wcount"])
    check_str(f"ten-seed {d} total energy beyond two se, lower and higher (cells of 20)", f"{cnt['e_total'][0]}, {cnt['e_total'][1]}", DEV10[d]["tcount"])
    wl = [dratio(pg, t, "e_write")[0] for pg, t in cells if dratio(pg, t, "e_write")[1] and dratio(pg, t, "e_write")[0] < 1]
    check_str(f"ten-seed {d} write energy lower beyond two se, size of the reduction", f"{100 * (1 - max(wl)):.0f} to {100 * (1 - min(wl)):.0f}%", DEV10[d]["wsize"])
    sh = [ten_d["1"][t]["e_write"] / ten_d["1"][t]["e_total"] for t in GT]
    check_str(f"ten-seed {d} ungated arm, write energy as a share of the total, smallest and largest (%)", f"{100 * min(sh):.0f} to {100 * max(sh):.0f}", DEV10[d]["share"])
    unl = report_rows(f"n400/early_{d}.jsonl", f"dev_{d}_sf1.05.json", (0.7, 0.75, 0.8, 0.85))
    rat = []
    for t in (70, 75, 80, 85):
        reach = [to_joules(v) for k, v in unl.items() if k[1] == t and v]
        if reach:
            rat.append(f"{ten_d['1'][t / 100]['e_total'] / min(reach):.2f}")
    check_str(f"ten-seed {d} ungated labelled arm against the cheapest unlabelled rule that reaches the target, 70, 75, 80, 85%", " ".join(rat), DEV10[d]["cross"])
    bcd = []
    for pg in GPG:
        for t in GT:
            a, b = GR[(d, pg)][t], ext_d[pg][t]
            q = b["e_total"] / a["e_total"]
            se = q * math.sqrt((a["e_total_se"] / 100.0) ** 2 + (b["e_total_se"] / 100.0) ** 2)
            bcd.append((pg, t, q, abs(q - 1.0) > 2.0 * se))
    check_str(f"{d} seeds 26 to 30 against 21 to 25, total energy: cells costlier, cells beyond two se", f"{sum(1 for c in bcd if c[2] > 1)} of {len(bcd)}, {sum(1 for c in bcd if c[3])}", DEV10[d]["batch"])
    check_str(f"{d} seeds 26 to 30 against 21 to 25, ungated labelled arm at 70, 75, 80, 85, 88%", " ".join(f"{c[2]:.2f}" for c in bcd if c[0] == "1"), DEV10[d]["batch1"])
    check_str(f"{d} seeds 26 to 30 against 21 to 25, the cells beyond two se (pg, target, ratio)", str([(c[0], c[1], f"{c[2]:.2f}") for c in bcd if c[3]]), DEV10[d]["batchcells"])
    check_str(f"{d} seeds 26 to 30 against 21 to 25, mean ratio over the 25 cells", f"{sum(c[2] for c in bcd) / len(bcd):.2f}", DEV10[d]["batchmean"])
# all three devices together (HZO from the block above)
hz = {}
for k in ("e_write", "e_total"):
    hz[k] = (sum(1 for pg, t in wcells if tratio(pg, t, k)[1] and tratio(pg, t, k)[0] < 1), sum(1 for pg, t in wcells if tratio(pg, t, k)[1] and tratio(pg, t, k)[0] > 1))
allc = {k: (hz[k][0] + sum(TEN_D[d][1][k][0] for d in TEN_D), hz[k][1] + sum(TEN_D[d][1][k][1] for d in TEN_D)) for k in hz}
check_str("ten seeds on all three devices, write energy beyond two se: lower, higher (cells of 60)", f"{allc['e_write'][0]}, {allc['e_write'][1]}", "18, 12")
check_str("ten seeds on all three devices, total energy beyond two se: lower, higher (cells of 60)", f"{allc['e_total'][0]}, {allc['e_total'][1]}", "0, 17")

# ---- 10 Dec 2026: fixed-eta_plus ablation of the gated arm (gated_fixed_report.py): every gate level at the learning rate of the ungated labelled arm.
# The literals are the cells of the tables of the manuscript (bold = beyond two combined standard errors), typed in here; the computation reads the raw files.
import gated_fixed_report as _gf
FIXED_EXPECT = {
    "HZO": {
        "counts": "16, 2, 0, 14",
        "write0.3": "1.00 **0.80** **0.80** **0.83** **0.81**",
        "total0.3": "**1.18** 0.99 1.02 1.12 **1.13**",
        "write0.1": "1.08 **0.83** **0.79** **0.77** **0.79**",
        "total0.1": "**1.36** 1.11 1.08 **1.12** **1.28**",
        "write0.03": "**1.15** **0.81** **0.83** **0.88** **0.86**",
        "total0.03": "**1.49** 1.10 **1.17** **1.39** **1.54**",
        "write0": "**1.12** **0.83** **0.80** **0.84** **0.83**",
        "total0": "**1.45** **1.15** **1.12** **1.31** **1.49**",
        "samples": "1.05 to 1.64",
    },
    "CMO-HfO2": {
        "counts": "18, 0, 0, 16",
        "write0.3": "**0.84** **0.86** **0.85** **0.86** **0.83**",
        "total0.3": "1.07 1.13 **1.17** **1.26** **1.30**",
        "write0.1": "**0.88** **0.81** **0.80** **0.81** **0.79**",
        "total0.1": "**1.23** 1.16 **1.20** **1.37** **1.49**",
        "write0.03": "**0.86** **0.81** **0.83** **0.85** **0.81**",
        "total0.03": "**1.24** 1.19 **1.31** **1.55** **1.66**",
        "write0": "0.96 0.88 **0.84** **0.82** **0.82**",
        "total0": "**1.42** **1.33** **1.34** **1.51** **1.78**",
        "samples": "1.15 to 1.93",
    },
    "TiO2": {
        "counts": "14, 0, 0, 19",
        "write0.3": "**0.89** **0.85** **0.86** **0.75** **0.78**",
        "total0.3": "**1.19** **1.14** **1.20** 1.11 **1.22**",
        "write0.1": "0.95 **0.89** **0.89** **0.76** **0.74**",
        "total0.1": "**1.38** **1.33** **1.40** **1.32** **1.41**",
        "write0.03": "0.96 **0.89** 0.93 **0.78** **0.77**",
        "total0.03": "**1.42** **1.37** **1.54** **1.45** **1.61**",
        "write0": "0.97 0.91 0.95 **0.77** **0.77**",
        "total0": "**1.46** **1.42** **1.62** **1.48** **1.70**",
        "samples": "1.27 to 2.02",
    },
}

for _d in ("HZO", "CMO-HfO2", "TiO2"):
    _dev = em.load_device(json.load(open(os.path.join(R, f"dev_{_d}_sf1.05.json"))))
    _res = _gf.compute(_dev, os.path.join(R, "gated", f"ten_{_d}"), os.path.join(R, "fixed", f"fixed_{_d}"), [0.7, 0.75, 0.8, 0.85, 0.88], 10)
    _c = _gf.counts(_res, [0.7, 0.75, 0.8, 0.85, 0.88])["ratio_locked"]
    check_str(f"fixed-rate ablation {_d}, write lower and higher, total lower and higher beyond two se (cells of 20)",
              f"{_c['write_lower']}, {_c['write_higher']}, {_c['total_lower']}, {_c['total_higher']}", FIXED_EXPECT[_d]["counts"])
    for _pg in ("0.3", "0.1", "0.03", "0"):
        for _k, _nm in (("e_write", "write"), ("e_total", "total")):
            _cells = []
            for _t in (0.7, 0.75, 0.8, 0.85, 0.88):
                _r = _res[_pg][round(_t, 4)]["ratio_locked"][_k]
                _cells.append(f"**{_r['ratio']:.2f}**" if _r["sig"] else f"{_r['ratio']:.2f}")
            check_str(f"fixed-rate ablation {_d} pg {_pg}, {_nm} energy against pg 1 at the ungated rate at 70, 75, 80, 85, 88%", " ".join(_cells), FIXED_EXPECT[_d][f"{_nm}{_pg}"])
    _sam = [_res[_pg][round(_t, 4)]["ratio_locked"]["samples"]["ratio"] for _pg in ("0.3", "0.1", "0.03", "0") for _t in (0.7, 0.75, 0.8, 0.85, 0.88)]
    check_str(f"fixed-rate ablation {_d}, samples to the target against pg 1 at the ungated rate, smallest to largest ratio", f"{min(_sam):.2f} to {max(_sam):.2f}", FIXED_EXPECT[_d]["samples"])
    _wcounts = {"HZO": "13, 5, 0, 9", "CMO-HfO2": "1, 4, 0, 3", "TiO2": "4, 3, 0, 5"}
    _f = _gf.counts(_res, [0.7, 0.75, 0.8, 0.85, 0.88])["ratio_free"]
    check_str(f"fixed-rate ablation {_d}, the screened-rate counts of the ten-seed report are reproduced (write lower, higher, total lower, higher)",
              f"{_f['write_lower']}, {_f['write_higher']}, {_f['total_lower']}, {_f['total_higher']}", _wcounts[_d])

TMP.cleanup()

print("ALL MATCH" if not bad else f"MISMATCH: {bad} check(s) failed")
sys.exit(1 if bad else 0)
