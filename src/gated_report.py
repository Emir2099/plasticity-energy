"""Matched-accuracy price of the three-factor (gated) arm, rule 6, for one device.

    python3 -I src/gated_report.py DEVICE.json PREFIX [--baseline RESULTS.jsonl] [--targets 0.7,0.75,0.8,0.85,0.88] [--min-seeds 5]

PREFIX is the path prefix of the per-gate results files PREFIX_pg<p>.jsonl (p = 1, 0, 0.1, 0.3, 0.03; files that are missing are skipped).
For every gate probability and target the configuration is chosen exactly as in n400_report.py and thermo_ref.py (lowest mean energy on the
validation images, every seed must reach the target there), and the counts and energy of that configuration are reported on the test images.
Table 1 lists, per gate probability: samples, write pulses, Joule write energy, the rest of the modelled energy (in the anchor device files that
is the read energy: the other terms are zero), the total, and the standard errors over seeds. Table 2 gives each gate level as a ratio to the
ungated labelled arm (p = 1); a ratio is marked * when it differs from 1 by more than twice its standard error (independent seeds assumed,
which overstates the error of a paired comparison). Table 3 (with --baseline) puts the unlabelled rules of the earlier runs at the same targets
beside the ungated labelled arm. The label signal that the gated and labelled arm uses, and the comparison of the winner's class with it,
are peripheral costs that this model does not price, and the comparison across arms is a comparison between a supervised and an
unsupervised rule, not between two rules of the same kind."""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402
import thermo_ref as tr  # noqa: E402

PG_ORDER = ("1", "0.3", "0.1", "0.03", "0")


def ratio_with_se(a, a_se, b, b_se):
    """Ratio a / b of two means with standard errors given as percentages of their means (independent errors, first order).
    Returns (ratio, standard error of the ratio as a percentage of the ratio)."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("both means must be positive")
    return a / b, 100.0 * math.hypot(a_se / 100.0, b_se / 100.0)


def differs(ratio, se_pct):
    """True when the ratio is more than two standard errors from 1."""
    return abs(ratio - 1.0) > 2.0 * ratio * se_pct / 100.0


def rows_for(path, dev, targets, min_seeds):
    runs = em.load_runs(path)
    return tr.report(runs, dev, targets, min_seeds, "acc_val", "acc", 300.0, 0.5, 0)


def load_levels(prefix, dev, targets, min_seeds):
    out = {}
    for pg in PG_ORDER:
        p = f"{prefix}_pg{pg}.jsonl"
        if os.path.exists(p):
            out[pg] = {round(r["target"], 4): r for r in rows_for(p, dev, targets, min_seeds)}
    return out


def e_rest(r):
    return r["e_total"] - r["e_write"]


def table1(levels, targets, n_seeds, out=print):
    out(f"{'pg':>5}{'target':>7}  {'seeds':>5}{'samples':>9}{'pulses':>10}{'E_write (se%)':>17}{'E_rest':>10}{'E_total (se%)':>17}  configuration")
    for pg, by_t in levels.items():
        for t in targets:
            r = by_t[round(t, 4)]
            head = f"{pg:>5}{int(round(t * 100)):>6}%"
            if r["config"] is None:
                out(f"{head}  not reached on validation")
            elif not r["reached"]:
                out(f"{head}  not reached on every seed on test")
            else:
                out(f"{head}  {r['n']:>3}/{n_seeds}{r['samples']:>9.0f}{tr.sci(r['pulses']):>10}"
                    f"{em.fmt_energy(r['e_write']) + ' (' + format(r['e_write_se'], '.1f') + ')':>17}{em.fmt_energy(e_rest(r)):>10}"
                    f"{em.fmt_energy(r['e_total']) + ' (' + format(r['e_total_se'], '.1f') + ')':>17}  {r['config']}")


def table2(levels, targets, out=print):
    out(f"{'pg':>5}{'target':>7}  {'samples':>12}{'pulses':>12}{'E_write':>12}{'E_total':>12}   (ratio to the ungated labelled arm, pg = 1; * = more than 2 se from 1)")
    base = levels.get("1")
    if base is None:
        out("no pg = 1 file")
        return
    for pg, by_t in levels.items():
        if pg == "1":
            continue
        for t in targets:
            r, b = by_t[round(t, 4)], base[round(t, 4)]
            head = f"{pg:>5}{int(round(t * 100)):>6}%"
            if not (r.get("reached") and b.get("reached")):
                out(f"{head}  not compared (one of the two does not reach the target on every seed)")
                continue
            cells = []
            for k, ke in (("samples", "samples_se"), ("pulses", "pulses_se"), ("e_write", "e_write_se"), ("e_total", "e_total_se")):
                q, se = ratio_with_se(r[k], r[ke], b[k], b[ke])
                cells.append(f"{q:>11.2f}{'*' if differs(q, se) else ' '}")
            out(f"{head}  " + "".join(cells))


def table3(levels, baseline_rows, targets, out=print):
    out(f"{'rule':9}{'target':>7}  {'pulses':>10}{'E_write':>10}{'E_total':>10}   (unlabelled rules of the earlier N=400 runs; last column: ungated labelled arm / this rule, E_total)")
    base = levels.get("1")
    for r in baseline_rows:
        t = round(r["target"], 4)
        if t not in {round(x, 4) for x in targets}:
            continue
        head = f"{r['rule']:9}{int(round(r['target'] * 100)):>6}%"
        if r["config"] is None or not r.get("reached"):
            out(f"{head}  not reached")
            continue
        g = None if base is None else base[t]
        tail = ""
        if g is not None and g.get("reached"):
            tail = f"   {g['e_total'] / r['e_total']:.3f}"
        out(f"{head}  {tr.sci(r['pulses']):>10}{em.fmt_energy(r['e_write']):>10}{em.fmt_energy(r['e_total']):>10}{tail}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("device")
    ap.add_argument("prefix")
    ap.add_argument("--baseline")
    ap.add_argument("--targets", default="0.7,0.75,0.8,0.85,0.88")
    ap.add_argument("--min-seeds", type=int, default=5)
    ap.add_argument("--baseline-min-seeds", type=int, default=None, help="seeds the baseline rules must have (default: --min-seeds); the earlier unlabelled runs have five")
    a = ap.parse_args(argv)
    targets = [float(x) for x in a.targets.split(",")]
    with open(a.device) as fh:
        dev = em.load_device(json.load(fh))
    levels = load_levels(a.prefix, dev, targets, a.min_seeds)
    print(f"{dev['name']}: three-factor (gated) arm, N=400, configuration chosen on validation accuracy, counts and energy on the 10,000 test images")
    print("Table 1. Per gate probability pg (the probability that a right-class winner writes; a wrong-class winner always writes)")
    table1(levels, targets, a.min_seeds)
    print()
    print("Table 2. Gate levels against the ungated labelled arm")
    table2(levels, targets)
    if a.baseline:
        print()
        print("Table 3. Unlabelled rules of the earlier runs")
        base_seeds = a.min_seeds if a.baseline_min_seeds is None else a.baseline_min_seeds
        table3(levels, rows_for(a.baseline, dev, targets, base_seeds), targets)


if __name__ == "__main__":
    main()
