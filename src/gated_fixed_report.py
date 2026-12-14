"""Fixed-eta_plus ablation of the gated arm: gate levels at the learning rate of the ungated labelled arm.

    python3 -I src/gated_fixed_report.py DEVICE.json TEN_PREFIX FIXED_PREFIX [--targets 0.7,0.75,0.8,0.85,0.88] [--min-seeds 10] [--json OUT.json]

TEN_PREFIX  is the prefix of the ten-seed files of the gated arm, TEN_PREFIX_pg<p>.jsonl (results/gated/ten_<device>); pg = 1 is the ungated
            labelled arm, and the other files hold the gate levels at the learning rates that the one-seed screen selected.
FIXED_PREFIX is the prefix of the rate-locked reruns, FIXED_PREFIX_pg<p>.jsonl (results/fixed/fixed_<device>), written by pipelines/run_fixed_rate.py.

For every target the ungated arm is chosen as in gated_report.py (lowest mean energy on the validation images, every seed must reach the target
there) and its learning rate eta_plus is read from the configuration. A gate level is then evaluated at that same rate: among the runs of the
level (ten-seed file and rate-locked file together, a run that is in both is taken once) only the configurations with that eta_plus are kept,
and the selection and the report on the test images are the same as for the other arms. The gate levels therefore differ from the ungated arm
by the gate alone. Table 2 gives the ratios to the ungated arm at the locked rate beside the ratios of gated_report.py at the screened rates;
a ratio is marked * when it differs from 1 by more than twice its standard error (independent seeds, as in gated_report.py). Table 3 counts the
cells. A cell is 'new' when its runs are in the rate-locked file and not in the ten-seed file."""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402
import gated_report as gr  # noqa: E402
import thermo_ref as tr  # noqa: E402

EP_INDEX = em.CONFIG_KEYS.index("ep")
EP_TEXT = re.compile(r"ep=([0-9.eE+-]+)")
GATES = ("0.3", "0.1", "0.03", "0")
KEYS = (("samples", "samples_se"), ("pulses", "pulses_se"), ("e_write", "e_write_se"), ("e_total", "e_total_se"))


def ep_of(row):
    """Learning rate of the configuration text of a report row."""
    return float(EP_TEXT.search(row["config"]).group(1))


def merged_runs(paths):
    """{config: {seed: records}} over several files; for a (config, seed) in more than one file the first file is taken."""
    runs = {}
    for p in paths:
        if os.path.exists(p):
            for cfg, by in em.load_runs(p).items():
                slot = runs.setdefault(cfg, {})
                for seed, recs in by.items():
                    slot.setdefault(seed, recs)
    return runs


def only_rate(runs, ep):
    return {c: by for c, by in runs.items() if c[EP_INDEX] == ep}


def locked_row(runs, dev, ep, target, min_seeds):
    rows = tr.report(only_rate(runs, ep), dev, [target], min_seeds, "acc_val", "acc", 300.0, 0.5, 0)
    return rows[0] if rows else {"target": target, "config": None}


def is_new(ten_path, fixed_path, row):
    """True when the configuration of the row has runs that are in the rate-locked file but not in the ten-seed file."""
    if row.get("config") is None or not os.path.exists(fixed_path):
        return False
    ten = em.load_runs(ten_path) if os.path.exists(ten_path) else {}
    fixed = em.load_runs(fixed_path)
    for cfg, by in fixed.items():
        if cfg[EP_INDEX] == ep_of(row):
            return any(s not in ten.get(cfg, {}) for s in by)
    return False


def ratios(r, b):
    """Ratios of a gated row to the ungated row with their significance flags, or None when either does not reach the target on every seed."""
    if not (r.get("reached") and b.get("reached")):
        return None
    out = {}
    for k, ke in KEYS:
        q, se = gr.ratio_with_se(r[k], r[ke], b[k], b[ke])
        out[k] = {"ratio": q, "se_pct": se, "sig": gr.differs(q, se)}
    return out


def compute(dev, ten_prefix, fixed_prefix, targets, min_seeds):
    free = gr.load_levels(ten_prefix, dev, targets, min_seeds)
    base = free["1"]
    res = {}
    for pg in GATES:
        ten_path, fixed_path = f"{ten_prefix}_pg{pg}.jsonl", f"{fixed_prefix}_pg{pg}.jsonl"
        runs = merged_runs([ten_path, fixed_path])
        res[pg] = {}
        for t in targets:
            b = base[round(t, 4)]
            cell = {"target": t, "baseline_ep": None, "baseline": b, "free": free.get(pg, {}).get(round(t, 4), {"target": t, "config": None}), "locked": None, "new": False,
                    "ratio_locked": None, "ratio_free": None}
            if b.get("config") is not None:
                cell["baseline_ep"] = ep_of(b)
                cell["locked"] = locked_row(runs, dev, cell["baseline_ep"], t, min_seeds)
                cell["new"] = is_new(ten_path, fixed_path, cell["locked"])
                cell["ratio_locked"] = ratios(cell["locked"], b)
                cell["ratio_free"] = ratios(cell["free"], b)
            res[pg][round(t, 4)] = cell
    return res


def mark(x):
    return "*" if x["sig"] else " "


def table1(res, targets, n_seeds, out=print):
    out(f"{'pg':>5}{'target':>7}  {'seeds':>5}{'samples':>9}{'pulses':>10}{'E_write (se%)':>17}{'E_total (se%)':>17}  {'new':>3}  configuration")
    for pg, by_t in res.items():
        for t in targets:
            c = by_t[round(t, 4)]
            r = c["locked"]
            head = f"{pg:>5}{int(round(t * 100)):>6}%"
            if r is None or r.get("config") is None:
                out(f"{head}  no run at the ungated rate on every seed")
            elif not r["reached"]:
                out(f"{head}  not reached on every seed on test   ({r['config']})")
            else:
                out(f"{head}  {r['n']:>3}/{n_seeds}{r['samples']:>9.0f}{tr.sci(r['pulses']):>10}"
                    f"{em.fmt_energy(r['e_write']) + ' (' + format(r['e_write_se'], '.1f') + ')':>17}"
                    f"{em.fmt_energy(r['e_total']) + ' (' + format(r['e_total_se'], '.1f') + ')':>17}  {'yes' if c['new'] else 'no':>3}  {r['config']}")


def table2(res, targets, out=print):
    out(f"{'pg':>5}{'target':>7}  {'ep':>6} {'ep free':>8}  {'LOCKED: samples':>16}{'pulses':>9}{'E_write':>9}{'E_total':>9}   {'SCREENED: E_write':>18}{'E_total':>9}   (ratio to the ungated arm; * = more than 2 se from 1)")
    for pg, by_t in res.items():
        for t in targets:
            c = by_t[round(t, 4)]
            head = f"{pg:>5}{int(round(t * 100)):>6}%"
            rl, rf = c["ratio_locked"], c["ratio_free"]
            ep_free = ep_of(c["free"]) if c["free"].get("config") else float("nan")
            if rl is None:
                out(f"{head}  {c['baseline_ep']:>6g} {ep_free:>8g}  not compared at the ungated rate")
                continue
            cells = "".join(f"{rl[k]['ratio']:>8.2f}{mark(rl[k])}" for k in ("samples", "pulses", "e_write", "e_total"))
            fr = "" if rf is None else f"{rf['e_write']['ratio']:>17.2f}{mark(rf['e_write'])}{rf['e_total']['ratio']:>8.2f}{mark(rf['e_total'])}"
            out(f"{head}  {c['baseline_ep']:>6g} {ep_free:>8g}  {cells}   {fr}")


def counts(res, targets):
    out = {}
    for name in ("ratio_locked", "ratio_free"):
        n = 0
        c = {"write_lower": 0, "write_higher": 0, "total_lower": 0, "total_higher": 0, "not_compared": 0}
        for pg, by_t in res.items():
            for t in targets:
                rr = by_t[round(t, 4)][name]
                if rr is None:
                    c["not_compared"] += 1
                    continue
                n += 1
                if rr["e_write"]["sig"]:
                    c["write_lower" if rr["e_write"]["ratio"] < 1 else "write_higher"] += 1
                if rr["e_total"]["sig"]:
                    c["total_lower" if rr["e_total"]["ratio"] < 1 else "total_higher"] += 1
        out[name] = {"cells": n, **c}
    return out


def table3(res, targets, out=print):
    c = counts(res, targets)
    out(f"{'':>18}{'cells':>6}{'write lower':>13}{'write higher':>14}{'total lower':>13}{'total higher':>14}{'not compared':>14}")
    for label, name in (("ungated rate", "ratio_locked"), ("screened rate", "ratio_free")):
        x = c[name]
        out(f"{label:>18}{x['cells']:>6}{x['write_lower']:>13}{x['write_higher']:>14}{x['total_lower']:>13}{x['total_higher']:>14}{x['not_compared']:>14}")


def to_json(res, targets):
    def slim(r):
        return None if r is None else {k: v for k, v in r.items() if k in ("config", "reached", "n", "samples", "samples_se", "pulses", "pulses_se", "e_write", "e_write_se", "e_total", "e_total_se")}
    out = {"counts": counts(res, targets), "cells": {}}
    for pg, by_t in res.items():
        for t in targets:
            c = by_t[round(t, 4)]
            out["cells"].setdefault(pg, {})[str(int(round(t * 100)))] = {
                "baseline_ep": c["baseline_ep"], "new": c["new"], "locked": slim(c["locked"]), "baseline": slim(c["baseline"]),
                "free": slim(c["free"]), "ratio_locked": c["ratio_locked"], "ratio_free": c["ratio_free"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("device")
    ap.add_argument("ten_prefix")
    ap.add_argument("fixed_prefix")
    ap.add_argument("--targets", default="0.7,0.75,0.8,0.85,0.88")
    ap.add_argument("--min-seeds", type=int, default=10)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    targets = [float(x) for x in a.targets.split(",")]
    with open(a.device) as fh:
        dev = em.load_device(json.load(fh))
    res = compute(dev, a.ten_prefix, a.fixed_prefix, targets, a.min_seeds)
    print(f"{dev['name']}: gated arm at the learning rate of the ungated labelled arm, N=400, configuration chosen on validation accuracy, counts and energy on the 10,000 test images")
    print("Table 1. Gate levels at the ungated learning rate (new = runs of the rate-locked file, not in the ten-seed file)")
    table1(res, targets, a.min_seeds)
    print()
    print("Table 2. Ratios to the ungated labelled arm: at the ungated rate (locked) and at the screened rates of gated_report.py")
    table2(res, targets)
    print()
    print("Table 3. Cells more than two combined standard errors from 1")
    table3(res, targets)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(to_json(res, targets), fh, indent=1)


if __name__ == "__main__":
    main()
