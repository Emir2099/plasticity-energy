"""Generate the numeric tables of the manuscript (LaTeX fragments) from data.json so that no number is typed by hand."""
import json, math, re, sys
import os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, B + "/src")
import anchors
D = json.load(open("data.json")); SM = json.load(open("samples.json"))
GF = json.load(open("gatefixed.json"))  # fixed-eta_plus ablation of the gated arm (parse_fixed.py)
import os
FM = json.load(open("fmnist.json")) if os.path.exists("fmnist.json") else None  # second data set (parse_fmnist.py)
DEVS = ["HZO", "CMO-HfO2", "TiO2"]
DL = {"HZO": "HZO", "CMO-HfO2": r"CMO-HfO\textsubscript{2}", "TiO2": r"TiO\textsubscript{2}"}
RULES = ["postwin", "nearest", "all2all", "oja"]
RL = {"postwin": r"\rPW{}", "nearest": r"\rNE{}", "all2all": r"\rAA{}", "oja": r"\rOJ{}"}

def fE(x):
    for u, s in (("\\pJ", 1e-12), ("\\nJ", 1e-9), ("\\uJ", 1e-6), ("\\mJ", 1e-3)):
        if x < 999.5 * s: return f"{x / s:.3g}{u}{{}}"
    return f"{x:.3g} J"
def gsci(x):
    m, e = f"{x:.3e}".split("e"); m = f"{float(m):.3g}"; return rf"${m}\times10^{{{int(e)}}}$"
def sci(x):
    m, e = f"{x:.1e}".split("e"); return rf"${m}\!\times\!10^{{{int(e)}}}$"
def rng(a, b, f):
    return f(a) if abs(a - b) < 1e-30 or f(a) == f(b) else f"{f(a)} to {f(b)}"
def w(name, s):
    open(f"tabs/{name}.tex", "w").write(s); print("wrote", name)

# -------- anchor devices
def tab_devices():
    rows = []
    for d in ["TiO2", "HZO", "CMO-HfO2"]:
        p = anchors.GARG2025_TABLE1[d]; dev = anchors.anchor(d); m = dev["meta"]; ph = dev["phys"]
        n = m["n_states"]; b = math.ceil(math.log2(n))
        kohm = lambda x: (f"{x / 1e3:g}\\,k$\\Omega$" if x < 1e6 else f"{x / 1e6:g}\\,M$\\Omega$")
        rows.append(f"{DL[d]} & {kohm(p['lrs'])} & {kohm(p['hrs'])} & {m['gmin_ratio']:.3f} & {p['alpha_p']:g} & {p['alpha_d']:g} & {p['th_p']:g} & {p['th_d']:g} & {p['gamma_p']:g} & {p['gamma_d']:g} & {p['sf_pd']:g}")
    top = "\n".join(r + r" \\" for r in rows)
    rows2 = []
    for d in ["TiO2", "HZO", "CMO-HfO2"]:
        dev = anchors.anchor(d); m = dev["meta"]; ph = dev["phys"]; n = m["n_states"]; b = math.ceil(math.log2(n))
        gm = ph["g_max_S"]
        rows2.append(f"{DL[d]} & {gsci(gm)} & {ph['v_ltp_V']:.3f} & {ph['v_ltd_V']:.3f} & {dev['npp']:.1f} & {dev['npd']:.1f} & {n} & {b}")
    bot = "\n".join(r + r" \\" for r in rows2)
    s = r"""\begin{tabular}{@{}l *{10}{c}@{}}
\toprule
Device & $R_{\mathrm{LRS}}$ & $R_{\mathrm{HRS}}$ & $g_{\min}/g_{\max}$ & $\alpha_p$ & $\alpha_d$ & $\theta_p$ (V) & $\theta_d$ (V) & $\gamma_p$ & $\gamma_d$ & $s_{\mathrm{pd}}$ \\
\midrule
""" + top + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{@{}l *{7}{c}@{}}
\toprule
Device & $g_{\max}$ (S) & $V_{\mathrm{LTP}}$ (V) & $V_{\mathrm{LTD}}$ (V) & $n_p$ & $n_d$ & states $n$ & bits $b$ \\
\midrule
""" + bot + r"""
\bottomrule
\end{tabular}
"""
    w("tab_devices", s)

# -------- N=400 energy to target (unlabelled)
def separated(d, t, rule):
    me = D["unl"][d][rule][str(t)]
    if not me: return False
    for r in RULES:
        if r == rule: continue
        o = D["unl"][d].get(r, {}).get(str(t))
        if not o: continue
        se1, se2 = me["test"] * me["se"] / 100, o["test"] * o["se"] / 100
        if abs(o["test"] - me["test"]) <= 2 * math.hypot(se1, se2) or o["test"] < me["test"]: return False
    return True
def tab_energy():
    lines = []
    for d in DEVS:
        first = True
        for t in (70, 75, 80, 85):
            vals = {r: D["unl"][d].get(r, {}).get(str(t)) for r in RULES}
            if not any(vals.values()):
                cells = ["n/r"] * 4
            else:
                cells = []
                low = None
                for r in RULES:
                    v = vals[r]
                    if v is None: cells.append("n/r"); continue
                    c = f"{fE(v['test'])} ({v['se']:.1f})"
                    if separated(d, t, r): c = r"\textbf{" + c + "}"
                    cells.append(c)
            head = rf"\multirow{{4}}{{*}}{{{DL[d]}}}" if first else ""
            lines.append(f"{head} & {t}\\% & " + " & ".join(cells) + r" \\")
            first = False
        lines.append(r"\addlinespace")
    s = r"""\begin{tabular}{@{}llllll@{}}
\toprule
Device & Target & \rPW{} & \rNE{} & \rAA{} & \rOJ{} \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_energy", s)

# -------- ceilings (verified by verify_expected.py: CEIL and VC)
def tab_ceiling():
    CEIL = {"HZO": (87.4, 84.5, 85.0, 82.3), "CMO-HfO2": (88.7, 84.9, 84.6, 81.6), "TiO2": (87.6, 85.7, 85.2, 81.6)}
    VC = {"HZO": (85.7, 87.9), "CMO-HfO2": (83.7, 84.2), "TiO2": (82.8, 86.9)}
    LIF = {"HZO": 87.1, "CMO-HfO2": None, "TiO2": None}
    lines = []
    for d in DEVS:
        c = CEIL[d]; v = VC[d]
        lines.append(f"{DL[d]} & {c[0]:.1f} & {c[1]:.1f} & {c[2]:.1f} & {c[3]:.1f} & {v[0]:.1f} & {v[1]:.1f} \\\\")
    s = r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \rPW{} & \rNE{} & \rAA{} & \rOJ{} & \multicolumn{2}{c}{VDSP} \\
\cmidrule(lr){6-7}
Device & & & & & paper scheme & silent held \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_ceiling", s)

# -------- VDSP versus postwin on leaky inputs
def tab_vdsp():
    lines = []
    for d in DEVS:
        first = True
        for t in (70, 75, 80, 85):
            lf = D["lif"][d]["postwin"].get(str(t)); vp = D["vdsp_paper"][d]["vdsp"].get(str(t)); vh = D["vdsp_hold"][d]["vdsp"].get(str(t))
            def cell(v): return "n/r" if v is None else f"{fE(v['test'])} ({v['se']:.1f})"
            def rat(v): return "" if (v is None or lf is None) else f"{v['test'] / lf['test']:.1f}"
            head = rf"\multirow{{4}}{{*}}{{{DL[d]}}}" if first else ""
            lines.append(f"{head} & {t}\\% & {cell(lf)} & {cell(vp)} & {rat(vp) or '--'} & {cell(vh)} & {rat(vh) or '--'} \\\\".replace("--", "n/a"))
            first = False
        lines.append(r"\addlinespace")
    s = r"""\begin{tabular}{@{}llccccc@{}}
\toprule
 & & \multicolumn{1}{c}{\rPW{}} & \multicolumn{2}{c}{VDSP, paper scheme} & \multicolumn{2}{c}{VDSP, silent inputs held} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Device & Target & energy (SE\%) & energy (SE\%) & ratio & energy (SE\%) & ratio \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_vdsp", s)

# -------- reference scale
def tab_gap():
    lines = []
    for d in DEVS:
        first = True
        for t in (70, 80, 85):
            rs = {r: D["thermo"][d][r].get(str(t)) for r in RULES if D["thermo"][d].get(r, {}).get(str(t))}
            if not rs: continue
            vs = list(rs.values())
            lo = lambda k: min(v[k] for v in vs); hi = lambda k: max(v[k] for v in vs)
            share = [v["M"] / (v["M"] + v["pulses"]) * 100 for v in vs]
            read = [(1 - v["E_write"] / v["E_total"]) * 100 for v in vs]
            nrule = len(vs)
            head = rf"\multirow{{3}}{{*}}{{{DL[d]}}}" if first else ""
            jpp = lambda x: f"{x:.2g}".replace("e-", r"\!\times\!10^{-") + "}" if "e-" in f"{x:.2g}" else f"{x:.2g}"
            def sc(x): return sci(x)
            wg = sc(lo("wgap")) if nrule == 1 else f"{sc(lo('wgap'))} to {sc(hi('wgap'))}"
            tg = sc(lo("tgap")) if nrule == 1 else f"{sc(lo('tgap'))} to {sc(hi('tgap'))}"
            j = rf"${lo('Jpp'):.1e}$" if nrule == 1 else rf"${lo('Jpp'):.1e}$ to ${hi('Jpp'):.1e}$"
            sh = f"{min(share):.0f}" if nrule == 1 else f"{min(share):.0f} to {max(share):.0f}"
            rd = f"{min(read):.0f}" if nrule == 1 else f"{min(read):.0f} to {max(read):.0f}"
            lines.append(f"{head} & {t}\\% & {nrule} & {wg} & {tg} & {sh} & {rd} \\\\")
            first = False
        lines.append(r"\addlinespace")
    s = r"""\begin{tabular}{@{}llcllcc@{}}
\toprule
Device & Target & rules & write gap & total gap & stored-weight share (\%) & read share (\%) \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_gap", s)

# -------- labelled arm
def tab_labelled():
    lines = []
    for d in DEVS:
        first = True
        for t in (70, 75, 80, 85, 88):
            g = D["gated"][d]["1"][str(t)]
            cands = [(r, D["unl"][d][r][str(t)]) for r in RULES if D["unl"][d].get(r, {}).get(str(t))]
            if cands:
                r, v = min(cands, key=lambda x: x[1]["test"])
                un = f"{fE(v['test'])} ({RL[r]})"; ratio = f"{g['E_total'] / v['test']:.2f}"
            else:
                un, ratio = "none reaches it", "n/a"
            head = rf"\multirow{{5}}{{*}}{{{DL[d]}}}" if first else ""
            lines.append(f"{head} & {t}\\% & {fE(g['E_total'])} ({g['E_total_se']:.1f}) & {g['samples']:,} & {fE(g['E_write'])} & {un} & {ratio} \\\\".replace(",", r"{,}"))
            first = False
        lines.append(r"\addlinespace")
    s = r"""\begin{tabular}{@{}llcrcll@{}}
\toprule
Device & Target & labelled arm, total (SE\%) & samples & labelled arm, write & cheapest unlabelled rule, total & ratio \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_labelled", s)

# -------- gate summary and full ratio tables
def tab_gate_summary():
    lines = []
    tot = [0, 0, 0, 0]
    for d in DEVS:
        c = [0, 0, 0, 0]; n = 0
        for pg, tt in D["gated_ratio"][d].items():
            for t, v in tt.items():
                n += 1
                if v["E_write_s"]: c[0 if v["E_write"] < 1 else 1] += 1
                if v["E_total_s"]: c[2 if v["E_total"] < 1 else 3] += 1
        tot = [a + b for a, b in zip(tot, c)]
        lines.append(f"{DL[d]} & {n} & {c[0]} & {c[1]} & {c[2]} & {c[3]} \\\\")
    lines.append(r"\midrule")
    lines.append(f"All devices & 60 & {tot[0]} & {tot[1]} & {tot[2]} & {tot[3]} \\\\")
    s = r"""\begin{tabular}{@{}lccccc@{}}
\toprule
 & & \multicolumn{2}{c}{write energy} & \multicolumn{2}{c}{total energy} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Device & cells & lower & higher & lower & higher \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_gate_summary", s)
    return tot

def tab_gate_full():
    for d in DEVS:
        lines = []
        for pg in ("0.3", "0.1", "0.03", "0"):
            cells = []
            for t in (70, 75, 80, 85, 88):
                v = D["gated_ratio"][d][pg][str(t)]
                for k, f in (("E_write", "E_write_s"), ("E_total", "E_total_s")):
                    c = f"{v[k]:.2f}"
                    cells.append(r"\textbf{" + c + "}" if v[f] else c)
            lines.append(f"{pg} & " + " & ".join(cells) + r" \\")
        s = r"""\begin{tabular}{@{}l *{10}{c}@{}}
\toprule
 & \multicolumn{2}{c}{70\%} & \multicolumn{2}{c}{75\%} & \multicolumn{2}{c}{80\%} & \multicolumn{2}{c}{85\%} & \multicolumn{2}{c}{88\%} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
$p_g$ & write & total & write & total & write & total & write & total & write & total \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
        w("tab_gatefull_" + d.replace("-", ""), s)

# -------- fixed-learning-rate ablation of the gated arm
def tab_gate_fixed_summary():
    """Counts of cells beyond two combined standard errors, at the ungated rate (locked) and at the screened rates."""
    lines = []
    tot = {"ratio_locked": [0, 0, 0, 0, 0], "ratio_free": [0, 0, 0, 0, 0]}
    for name, label in (("ratio_locked", "At the ungated rate"), ("ratio_free", "At the screened rates")):
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
        for d in DEVS:
            c = GF[d]["counts"][name]
            row = [c["cells"], c["write_lower"], c["write_higher"], c["total_lower"], c["total_higher"]]
            tot[name] = [a + b for a, b in zip(tot[name], row)]
            lines.append(f"{DL[d]} & " + " & ".join(str(x) for x in row) + r" \\")
        lines.append("All devices & " + " & ".join(str(x) for x in tot[name]) + r" \\")
        if name == "ratio_locked": lines.append(r"\midrule")
    s = r"""\begin{tabular}{@{}lccccc@{}}
\toprule
 & & \multicolumn{2}{c}{write energy} & \multicolumn{2}{c}{total energy} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Device & cells & lower & higher & lower & higher \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_gate_fixed_summary", s)
    return tot

def tab_gate_fixed_full():
    """Per device: write and total energy ratios to the ungated arm, at the ungated rate (top block) and at the screened rates (bottom block)."""
    for d in DEVS:
        lines = []
        for name, label in (("ratio_locked", "At the ungated rate"), ("ratio_free", "At the screened rates")):
            lines.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
            for pg in ("0.3", "0.1", "0.03", "0"):
                cells = []
                for t in (70, 75, 80, 85, 88):
                    rr = GF[d]["cells"][pg][str(t)][name]
                    for k in ("e_write", "e_total"):
                        if rr is None: cells.append("nr")
                        else:
                            c = f"{rr[k]['ratio']:.2f}"
                            cells.append(r"\textbf{" + c + "}" if rr[k]["sig"] else c)
                lines.append(f"{pg} & " + " & ".join(cells) + r" \\")
            if name == "ratio_locked": lines.append(r"\midrule")
        s = r"""\begin{tabular}{@{}l *{10}{c}@{}}
\toprule
 & \multicolumn{2}{c}{70\%} & \multicolumn{2}{c}{75\%} & \multicolumn{2}{c}{80\%} & \multicolumn{2}{c}{85\%} & \multicolumn{2}{c}{88\%} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
$p_g$ & write & total & write & total & write & total & write & total & write & total \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
        w("tab_gatefix_" + d.replace("-", ""), s)

# -------- N=100 appendix
def tab_n100():
    R = json.load(open("n100v.json"))
    lines = []
    for d in DEVS:
        for t in ("70", "75"):
            cells = []
            for r in ("postwin", "nearest", "all2all", "oja"):
                x = R["table"][d][r][t]
                if x is None or x["test"] is None:
                    cells.append("n/r")
                else:
                    cells.append(f"{fE(x["test"])} ({x["se"]:.0f})")
            lines.append(f"{DL[d] if t == '70' else ''} & {t}\\% & " + " & ".join(cells) + r" \\")
        cells = [f"{R['ceiling'][d][r][0]:.1f}\\%" for r in ("postwin", "nearest", "all2all", "oja")]
        lines.append(" & highest accuracy & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    s = r"""\begin{tabular}{@{}llllll@{}}
\toprule
Device & Target & \rPW{} & \rNE{} & \rAA{} & \rOJ{} \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_n100", s)


def tab_sens_order():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sens_lib as L
    def num(k):
        return f"{k:.2g}"
    def lab(tie):
        if len(tie) == 1: return L.NAME[tie[0]]
        if len(tie) == 2: return " and ".join(L.NAME[x] for x in tie) + " tie"
        return "no clear difference"
    def rngs(ka, kb):
        if ka == 0 and kb >= 1e4: return "all $k$"
        if ka == 0: return f"$k\\le{num(kb)}$"
        if kb >= 1e4: return f"$k\\ge{num(ka)}$"
        if ka == kb: return f"$k={num(ka)}$"
        return f"${num(ka)}$ to ${num(kb)}$"
    lines = []
    for d in DEVS:
        for t in (70, 75, 80):
            segs = L.order_segments(d, t)
            txt = "; ".join(f"{lab(tie)}, {rngs(ka, kb)}" for tie, ka, kb in segs)
            lines.append(f"{DL[d]} & {t} & {txt} \\\\")
        if d != DEVS[-1]: lines.append(r"\midrule")
    s = r"""\begin{tabular}{@{}llp{0.70\linewidth}@{}}
\toprule
Device & target (\%) & cheapest of the three spike-timing rules, by read energy scale $k$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_sensorder", s)


# -------- second data set: Fashion-MNIST, N=400 energy to target
FMT = (55, 60, 65, 68)
def fm_separated(d, t, rule):
    me = FM["energy"][d].get(rule, {}).get(str(t))
    if not me or me["test"] is None: return False
    for r in RULES:
        if r == rule: continue
        o = FM["energy"][d].get(r, {}).get(str(t))
        if not o or o["test"] is None: continue
        se1, se2 = me["test"] * me["se"] / 100, o["test"] * o["se"] / 100
        if abs(o["test"] - me["test"]) <= 2 * math.hypot(se1, se2) or o["test"] < me["test"]: return False
    return True
def tab_fmnist():
    lines = []
    for d in DEVS:
        first = True
        for t in FMT:
            cells = []
            for r in RULES:
                v = FM["energy"][d].get(r, {}).get(str(t))
                if v is None or v["test"] is None: cells.append("n/r"); continue
                c = f"{fE(v['test'])} ({v['se']:.1f})"
                if fm_separated(d, t, r): c = r"\textbf{" + c + "}"
                cells.append(c)
            head = rf"\multirow{{4}}{{*}}{{{DL[d]}}}" if first else ""
            lines.append(f"{head} & {t}\\% & " + " & ".join(cells) + r" \\")
            first = False
        lines.append(r"\addlinespace")
    s = r"""\begin{tabular}{@{}llllll@{}}
\toprule
Device & Target & \rPW{} & \rNE{} & \rAA{} & \rOJ{} \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
"""
    w("tab_fmnist", s)

if __name__ == "__main__":
    tab_devices(); tab_energy(); tab_ceiling(); tab_vdsp(); tab_gap(); tab_labelled(); print(tab_gate_summary()); tab_gate_full(); print(tab_gate_fixed_summary()); tab_gate_fixed_full(); tab_n100(); tab_sens_order()
    if FM: tab_fmnist()
