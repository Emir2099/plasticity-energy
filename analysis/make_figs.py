"""All data figures of the paper. Reads data.json (parsed from expected_outputs/) and, for learning curves and
device curves, the saved result files and the device code of this repository. Writes vector PDFs into figs/."""
import json, os, sys, collections, statistics as st
import numpy as np
import logging
logging.getLogger("fontTools").setLevel(logging.ERROR)  # silences font-metadata notes during PDF export
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, B + "/src")
import anchors, devtable  # device code of this repository, used only to draw the device curves

D = json.load(open("data.json"))
GF = json.load(open("gatefixed.json"))  # fixed-eta_plus ablation of the gated arm (parse_fixed.py)
import os
FM = json.load(open("fmnist.json")) if os.path.exists("fmnist.json") else None  # second data set (parse_fmnist.py)
DEVS = ["HZO", "CMO-HfO2", "TiO2"]
DEVLAB = {"HZO": "HZO", "CMO-HfO2": r"CMO-HfO$_2$", "TiO2": r"TiO$_2$"}
RULES = ["postwin", "nearest", "all2all", "oja"]
RLAB = {"postwin": "window", "nearest": "nearest-spike", "all2all": "all-to-all", "oja": "Oja", "labelled": "labelled arm (no gate)"}
COL = {"postwin": "#257de0", "nearest": "#f47230", "all2all": "#008a17", "oja": "#6a4ce2", "labelled": "#191919",
       "vdsp_paper": "#ec4647", "vdsp_hold": "#d6336c", "lif": "#257de0"}
MK = {"postwin": "o", "nearest": "s", "all2all": "^", "oja": "D", "labelled": "X", "vdsp_paper": "v", "vdsp_hold": "P", "lif": "o"}
INK, GRID = "#191919", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": "#555555",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
    "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.markersize": 4.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
W = 6.6  # text width in inches

def save(fig, name):
    fig.savefig(f"figs/{name}.pdf"); plt.close(fig); print("wrote", name)

# ---------------------------------------------------------------- device curves
def fig_devices():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.1), sharey=False)
    for ax, d in zip(axs, DEVS):
        dev = anchors.anchor(d)
        nmax = int(max(dev["npp"], dev["npd"]) * 2.6)
        up = devtable.trace_curve(dev, "ltp", nmax)
        dn = devtable.trace_curve(dev, "ltd", nmax)
        x = np.arange(nmax + 1)
        ax.plot(x, up, color=COL["postwin"], label="potentiation (from lowest state)")
        ax.plot(x, dn, color=COL["nearest"], label="depression (from highest state)")
        gm = dev["meta"]["gmin_ratio"]
        ax.axhline(gm, color="#777777", lw=0.6, ls=":")
        ax.text(nmax * 0.98, gm - 0.02, r"$g_{\min}/g_{\max}$", ha="right", va="top", fontsize=7, color="#555555")
        ax.set_title(DEVLAB[d])
        ax.set_xlabel("pulses of one polarity")
        ax.set_ylim(0, 1.04); ax.set_xlim(0, nmax)
        n = dev["meta"]["n_states"]
        ax.text(0.5, 0.06, f"{n} states", transform=ax.transAxes, ha="center", fontsize=7, color="#333333")
    axs[0].set_ylabel(r"conductance $g/g_{\max}$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_devices")

# ---------------------------------------------------------------- learning curves
def curves(dev):
    P = B + "/results/n400/"
    R = [json.loads(l) for l in open(P + f"early_{dev}.jsonl")]
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        g[(r["rule"], r["ep"], r["em_ratio"], r["eh"], r["variant"])][r["samples"]].append((r["acc"], r["acc_val"]))
    best = {}
    for k, cp in g.items():
        ss = sorted(cp)
        mv = [st.mean(b for _, b in cp[s]) for s in ss]
        if k[0] not in best or max(mv) > best[k[0]][0]:
            best[k[0]] = (max(mv), k, ss, [st.mean(a for a, _ in cp[s]) for s in ss], [st.stdev([a for a, _ in cp[s]]) / len(cp[s]) ** 0.5 for s in ss])
    return best

def lab_curve(dev):
    cfg = D["gated"][dev]["1"]["80"]["cfg"]  # configuration the ungated labelled arm uses at 80 %
    import re
    ep = float(re.search(r"ep=([\d.]+)", cfg).group(1))
    R = [json.loads(l) for l in open(B + f"/results/gated/ten_{dev}_pg1.jsonl")]
    g = collections.defaultdict(list)
    for r in R:
        if abs(r["ep"] - ep) < 1e-12: g[r["samples"]].append(r["acc"])
    ss = sorted(g)
    return ss, [st.mean(g[s]) for s in ss], [st.stdev(g[s]) / len(g[s]) ** 0.5 for s in ss], cfg

def fig_curves():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True)
    for ax, d in zip(axs, DEVS):
        best = curves(d)
        for rule in RULES:
            vp, k, ss, m, se = best[rule]
            ax.plot(ss, np.array(m) * 100, color=COL[rule], marker=MK[rule], ms=3.2, label=RLAB[rule])
        ss, m, se, cfg = lab_curve(d)
        ax.plot(ss, np.array(m) * 100, color=COL["labelled"], marker=MK["labelled"], ms=3.6, ls="--", label=RLAB["labelled"])
        for t in (70, 80, 85):
            ax.axhline(t, color="#999999", lw=0.5, ls=":")
        ax.set_xscale("log"); ax.set_xlim(450, 22000); ax.set_ylim(20, 96)
        ax.set_xticks([500, 1000, 2000, 5000, 10000, 20000]); ax.set_xticklabels(["500", "1k", "2k", "5k", "10k", "20k"])
        ax.set_xlabel("training samples"); ax.set_title(DEVLAB[d])
    axs[0].set_ylabel("test accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_curves")

# ---------------------------------------------------------------- energy to target
def fig_energy():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.6), sharey=False)
    tg = [70, 75, 80, 85, 88]
    off = {"postwin": -0.18, "nearest": -0.06, "all2all": 0.06, "oja": 0.18}
    for ax, d in zip(axs, DEVS):
        for rule in RULES:
            xs, ys, es = [], [], []
            for i, t in enumerate(tg):
                v = D["unl"][d].get(rule, {}).get(str(t))
                if v:
                    xs.append(i + off[rule]); ys.append(v["test"]); es.append(v["test"] * v["se"] / 100)
            ax.errorbar(xs, ys, yerr=es, color=COL[rule], marker=MK[rule], ms=3.6, lw=1.0, capsize=1.5, elinewidth=0.7, label=RLAB[rule])
        xs, ys, es = [], [], []
        for i, t in enumerate(tg):
            v = D["gated"][d]["1"][str(t)]
            xs.append(i); ys.append(v["E_total"]); es.append(v["E_total"] * v["E_total_se"] / 100)
        ax.errorbar(xs, ys, yerr=es, color=COL["labelled"], marker=MK["labelled"], ms=4, lw=1.0, ls="--", capsize=1.5, elinewidth=0.7, label=RLAB["labelled"])
        ax.set_yscale("log"); ax.set_xticks(range(len(tg))); ax.set_xticklabels([f"{t}" for t in tg])
        ax.set_xlim(-0.5, len(tg) - 0.5); ax.set_xlabel("target test accuracy (%)"); ax.set_title(DEVLAB[d])
        ax.grid(True, which="minor", axis="y", color=GRID, lw=0.25)
    axs[0].set_ylabel("training energy to reach target (J)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_energy")

# ---------------------------------------------------------------- VDSP
def fig_vdsp():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.5))
    tg = [70, 75, 80, 85]
    series = [("lif", "window rule, leaky inputs"), ("vdsp_paper", "VDSP, paper scheme"), ("vdsp_hold", "VDSP, silent inputs held")]
    off = {"lif": -0.12, "vdsp_paper": 0.0, "vdsp_hold": 0.12}
    for ax, d in zip(axs, DEVS):
        for key, lab in series:
            tab = D[key][d]
            rule = "postwin" if key == "lif" else "vdsp"
            xs, ys, es = [], [], []
            for i, t in enumerate(tg):
                v = tab.get(rule, {}).get(str(t))
                if v:
                    xs.append(i + off[key]); ys.append(v["test"]); es.append(v["test"] * v["se"] / 100)
            ax.errorbar(xs, ys, yerr=es, color=COL[key], marker=MK[key], ms=3.8, lw=1.0, capsize=1.5, elinewidth=0.7, label=lab)
        ax.set_yscale("log"); ax.set_xticks(range(len(tg))); ax.set_xticklabels([str(t) for t in tg])
        ax.set_xlim(-0.5, len(tg) - 0.5); ax.set_xlabel("target test accuracy (%)"); ax.set_title(DEVLAB[d])
        ax.grid(True, which="minor", axis="y", color=GRID, lw=0.25)
    axs[0].set_ylabel("training energy to reach target (J)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_vdsp")

# ---------------------------------------------------------------- read versus write share
def fig_share():
    fig, axs = plt.subplots(1, 3, figsize=(W, 3.1), sharex=True, sharey=True)
    layout = []
    for t in (70, 80):
        for rule in RULES: layout.append((rule, t))
        layout.append(("labelled", t))
    y = np.arange(len(layout))[::-1]
    names = [(f"labelled arm {t}%" if r == "labelled" else f"{RLAB[r]} {t}%") for r, t in layout]
    for ax, d in zip(axs, DEVS):
        for yi, (rule, t) in zip(y, layout):
            if rule == "labelled":
                v = D["gated"][d]["1"][str(t)]
            else:
                v = D["thermo"][d].get(rule, {}).get(str(t))
            if not v:
                ax.text(2, yi, "not reached", va="center", fontsize=6.3, color="#777777", style="italic"); continue
            wsh = v["E_write"] / v["E_total"] * 100
            ax.barh(yi, wsh, color="#f47230", height=0.68, edgecolor="white", lw=0.8, label="write (Joule)")
            ax.barh(yi, 100 - wsh, left=wsh, color="#9bbbe6", height=0.68, edgecolor="white", lw=0.8, label="read")
            ax.text(101.5, yi, f"{wsh:.0f}%", va="center", fontsize=6.8, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=6.8)
        ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("share of modelled energy (%)"); ax.set_title(DEVLAB[d]); ax.grid(False)
        ax.grid(True, axis="x", color=GRID, lw=0.4)
    h, l = axs[0].get_legend_handles_labels()
    k = dict(zip(l, h)); h = [k["write (Joule)"], k["read"]]; l = ["write (Joule)", "read"]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_share")

# ---------------------------------------------------------------- gate
def fig_gate():
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharex=True)
    tg = [70, 75, 80, 85, 88]
    pgs = ["0.3", "0.1", "0.03", "0"]
    cols = {"0.3": "#257de0", "0.1": "#f47230", "0.03": "#008a17", "0": "#6a4ce2"}
    mks = {"0.3": "o", "0.1": "s", "0.03": "^", "0": "D"}
    for j, d in enumerate(DEVS):
        for i, (key, flag, lab) in enumerate((("E_write", "E_write_s", "write energy"), ("E_total", "E_total_s", "total energy"))):
            ax = axs[i, j]
            ax.axhline(1.0, color="#555555", lw=0.7)
            for pg in pgs:
                rr = [GF[d]["cells"][pg][str(t)]["ratio_locked"] for t in tg]  # gate levels at the learning rate of the ungated arm
                k2 = {"E_write": "e_write", "E_total": "e_total"}[key]
                ys = [np.nan if r is None else r[k2]["ratio"] for r in rr]
                fl = [False if r is None else r[k2]["sig"] for r in rr]
                x = np.arange(len(tg)) + (pgs.index(pg) - 1.5) * 0.09
                ax.plot(x, ys, color=cols[pg], lw=0.9, alpha=0.9)
                for xi, yi, f in zip(x, ys, fl):
                    ax.plot([xi], [yi], marker=mks[pg], ms=4.2, mfc=cols[pg] if f else "white", mec=cols[pg], mew=0.9, ls="none")
            ax.set_ylim((0.7, 1.3) if i == 0 else (0.9, 1.9))
            if i == 1: ax.set_xlabel("target test accuracy (%)")
            if j == 0: ax.set_ylabel(f"{lab}: ratio")
            if i == 0: ax.set_title(DEVLAB[d])
            ax.set_xticks(range(len(tg))); ax.set_xticklabels([str(t) for t in tg])
    hs = [Line2D([0], [0], color=cols[p], marker=mks[p], ms=4.2, lw=0.9, label=fr"$p_g$ = {p}") for p in pgs]
    hs.append(Line2D([0], [0], color="#555555", marker="o", ms=4.2, mfc="#555555", ls="none", label="beyond 2 standard errors of 1"))
    hs.append(Line2D([0], [0], color="#555555", marker="o", ms=4.2, mfc="white", ls="none", label="within 2 standard errors of 1"))
    fig.legend(handles=hs, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.045))
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    save(fig, "fig_gate")

# ---------------------------------------------------------------- reference scale
def fig_gap():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.3))
    tg = [70, 75, 80, 85]
    off = {"postwin": -0.18, "nearest": -0.06, "all2all": 0.06, "oja": 0.18}
    for ax, d in zip(axs, DEVS):
        for rule in RULES:
            xs, ys = [], []
            for i, t in enumerate(tg):
                v = D["thermo"][d].get(rule, {}).get(str(t))
                if v: xs.append(i + off[rule]); ys.append(v["wgap"])
            ax.plot(xs, ys, color=COL[rule], marker=MK[rule], ms=3.6, lw=1.0, label=RLAB[rule])
        ax.set_yscale("log"); ax.set_xticks(range(len(tg))); ax.set_xticklabels([str(t) for t in tg])
        ax.set_xlim(-0.5, len(tg) - 0.5); ax.set_xlabel("target test accuracy (%)"); ax.set_title(DEVLAB[d])
        ax.grid(True, which="minor", axis="y", color=GRID, lw=0.25)
    axs[0].set_ylabel(r"write gap $E_{\rm write}/E_{\rm ref}$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_gap")


# ---------------------------------------------------------------- read-energy sensitivity
def _sens_axes(ax):
    ax.axvspan(0.1, 10, color="#ececec", lw=0, zorder=0)
    ax.axvline(1.0, color="#777777", lw=0.7, ls=":", zorder=1)
    ax.set_xscale("log"); ax.set_xlim(1e-3, 1e3)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 1e2, 1e3])
    ax.grid(True, which="minor", axis="y", color=GRID, lw=0.25)

def fig_sens():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sens_lib as L
    ks = [k for k in L.KS if k >= 1e-3]
    js = [L.KS.index(k) for k in ks]
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharex=True, sharey=True)
    for r_i, t in enumerate((70, 80)):
        for c_i, d in enumerate(DEVS):
            ax = axs[r_i][c_i]
            _sens_axes(ax)
            ax.axhline(1.0, color=COL["postwin"], lw=1.1, label=RLAB["postwin"] + " (reference)")
            for rule in ("nearest", "all2all"):
                ys = [L.E("main", d, rule, t, j) / L.E("main", d, "postwin", t, j) for j in js]
                ax.plot(ks, ys, color=COL[rule], lw=1.2, label=RLAB[rule])
            ax.set_yscale("log"); ax.set_ylim(0.45, 3.4)
            ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3]); ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3"]); ax.minorticks_off()
            ax.set_title(f"{DEVLAB[d]}, {t}%" )
            if c_i == 0: ax.set_ylabel("energy / window energy")
            if r_i == 1: ax.set_xlabel(r"read energy scale $k$")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(w_pad=0.8, h_pad=0.9)
    save(fig, "fig_sens")

def fig_sens_other():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sens_lib as L
    ks = [k for k in L.KS if k >= 1e-3]
    js = [L.KS.index(k) for k in ks]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.5), sharex=True, sharey=True)
    for ax, d in zip(axs, DEVS):
        _sens_axes(ax)
        ax.axhline(1.0, color="#777777", lw=0.8)
        ys = [L.E("main", d, "oja", 70, j) / min(L.E("main", d, r, 70, j) for r in L.STDP) for j in js]
        ax.plot(ks, ys, color=COL["oja"], lw=1.2, label="Oja / cheapest spike-timing rule")
        ys = [L.E("vdsp_paper", d, "vdsp", 70, j) / L.E("lif", d, "postwin", 70, j) for j in js]
        ax.plot(ks, ys, color=COL["vdsp_paper"], lw=1.2, label="voltage-dependent, paper scheme / window")
        ys = [L.E("vdsp_hold", d, "vdsp", 70, j) / L.E("lif", d, "postwin", 70, j) for j in js]
        ax.plot(ks, ys, color=COL["vdsp_hold"], lw=1.2, ls="-.", label="voltage-dependent, silent inputs held / window")
        ys = [L.lab_ratio(d, 70, k) for k in ks]
        ax.plot(ks, ys, color=COL["labelled"], lw=1.2, ls="--", label="labelled arm / cheapest spike-timing rule")
        ax.set_yscale("log"); ax.set_ylim(0.3, 30)
        ax.set_yticks([0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0.3", "1", "3", "10", "30"]); ax.minorticks_off()
        ax.set_title(DEVLAB[d]); ax.set_xlabel(r"read energy scale $k$")
    axs[0].set_ylabel("energy ratio at 70% accuracy")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_sens_other")


# ---------------------------------------------------------------- second data set
def fig_fmnist():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.6), sharey=False)
    tg = [55, 60, 65, 68]
    off = {"postwin": -0.18, "nearest": -0.06, "all2all": 0.06, "oja": 0.18}
    for ax, d in zip(axs, DEVS):
        for rule in RULES:
            xs, ys, es = [], [], []
            for i, t in enumerate(tg):
                v = FM["energy"][d].get(rule, {}).get(str(t))
                if v and v["test"] is not None:
                    xs.append(i + off[rule]); ys.append(v["test"]); es.append(v["test"] * v["se"] / 100)
            ax.errorbar(xs, ys, yerr=es, color=COL[rule], marker=MK[rule], ms=3.6, lw=1.0, capsize=1.5, elinewidth=0.7, label=RLAB[rule])
        ax.set_yscale("log"); ax.set_xticks(range(len(tg))); ax.set_xticklabels([f"{t}" for t in tg])
        ax.set_xlim(-0.5, len(tg) - 0.5); ax.set_xlabel("target test accuracy (%)"); ax.set_title(DEVLAB[d])
        ax.grid(True, which="minor", axis="y", color=GRID, lw=0.25)
    axs[0].set_ylabel("training energy to reach target (J)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_fmnist")

if __name__ == "__main__":
    which = sys.argv[1:] or ["devices", "curves", "energy", "vdsp", "share", "gate", "gap", "sens", "sens_other"] + (["fmnist"] if FM else [])
    for w in which:
        globals()["fig_" + w]()
