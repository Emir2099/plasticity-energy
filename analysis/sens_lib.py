"""Helpers for the read-energy sensitivity (reads sens_read.json written by sens_read.py, and data.json)."""
import json, math
S = json.load(open("sens_read.json"))
D = json.load(open("data.json"))
KS = S["ks"]
R = S["res"]
I1 = KS.index(1.0)
DEVS = ["HZO", "CMO-HfO2", "TiO2"]
STDP = ("postwin", "nearest", "all2all")
NAME = {"postwin": "window", "nearest": "nearest-spike", "all2all": "all-to-all"}


def row(tag, d, r, t, j):
    x = R[tag][d][r][str(t)][j]
    return x if x and x.get("reached") else None


def E(tag, d, r, t, j):
    x = row(tag, d, r, t, j)
    return x["E"] if x else None


def cheapest_stdp(d, t, j):
    """(winner, set of rules not clearly worse than the winner under the two combined standard error rule)"""
    rows = {r: row("main", d, r, t, j) for r in STDP}
    rows = {r: x for r, x in rows.items() if x}
    m = min(rows, key=lambda r: rows[r]["E"])
    tie = [m]
    for r, x in rows.items():
        if r == m:
            continue
        comb = math.hypot(x["E"] * x["se"] / 100, rows[m]["E"] * rows[m]["se"] / 100)
        if x["E"] - rows[m]["E"] <= 2 * comb:
            tie.append(r)
    return m, tuple(sorted(tie))


def order_segments(d, t):
    """consecutive grid points with the same verdict: [(tie tuple, k_first, k_last)]"""
    segs = []
    for j, k in enumerate(KS):
        m, tie = cheapest_stdp(d, t, j)
        if segs and segs[-1][0] == tie:
            segs[-1][2] = k
        else:
            segs.append([tie, k, k])
    return [tuple(s) for s in segs]


def k_half(d, r, t):
    """k at which reads equal writes, for the configuration reported at k = 1"""
    x = row("main", d, r, t, I1)
    return x["E_write"] / x["E_read_unit"] if x else None


def lab_ratio(d, t, k):
    """labelled arm (ungated) over the cheapest unlabelled spike-timing rule, configurations fixed at the ones reported at k = 1"""
    lab = D["gated"][d]["1"].get(str(t))
    if not lab:
        return None
    un = []
    for r, v in D["gated_unl"][d].items():
        if r == "oja":
            continue
        c = v.get(str(t))
        if c:
            un.append((c["E_write"], c["E_total"] - c["E_write"]))
    if not un:
        return None
    return (lab["E_write"] + k * lab["E_rest"]) / min(w + k * r for w, r in un)


def crossing(ks, ys, level=1.0):
    """grid interval (k_lo, k_hi) in which ys first crosses `level`, else None"""
    for a in range(len(ys) - 1):
        if ys[a] is None or ys[a + 1] is None:
            continue
        if (ys[a] - level) * (ys[a + 1] - level) < 0 or ys[a + 1] == level:
            return ks[a], ks[a + 1]
    return None
