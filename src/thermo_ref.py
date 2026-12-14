"""Thermodynamic reference scale for the plasticity-rule pilot (Section 3.7 of the paper).

    python3 -I src/thermo_ref.py RESULTS.jsonl DEVICE.json [--targets 0.7,0.75,0.8,0.85] [--min-seeds 5]
                             [--select-field acc_val] [--report-field acc] [--temperature 300] [--delta 0.5] [--bits B]

For each rule and target it takes the same configuration as n400_report.py (lowest mean energy on the SELECT field, every
seed must reach the target), and for that configuration, on the REPORT field, prints the counts at the target, the
modelled Joule energy, a reference scale, and the ratio of the two.

Reference scale (adapted from Chen et al., arXiv 2402.14878 v4, Eq. A.1):
    E_ref = (W + M) * b * kT ln(1/delta)
  W      number of writes to reach the target. Primary: write pulses (LTP plus LTD), the count the paper quotes. Also printed:
         write operations (one weight update, possibly several pulses) and state steps (pulses that changed the state).
  M      stored parameters, 784 * N. The "+ M" is the cost of holding the final state, as in Eq. A.1.
  b      bits per stored value, ceil(log2(n_states)) of the device table, or --bits.
  delta  error probability of one stored bit. Default 0.5, which gives kT ln 2, the Landauer limit for erasing one bit.
         Chen's reliable memory uses ln(1/delta) times larger values (--delta 1e-3 gives 10 times the default scale).
  kT     k_B T with k_B = 1.380649e-23 J/K and T = --temperature (default 300 K).

What this is and is not
  * A scale for comparison, not a tight bound and not a proof for spiking networks. Eq. A.1 is an empirical linear scaling
    of energy with the number of update operations; Chen's own bound assumes gradient-like updates with uncorrelated
    signals, which STDP traces violate.
  * Chen's LIM dynamic term (Eq. 23) depends on an update-rate schedule we do not have, so it is not computed.
  * Reads are outside Eq. A.1 and the sources define no floor for them. The write gap compares the Joule write energy with
    E_ref. The total gap compares ALL modelled energy (reads included) with E_ref, so it is an upper estimate of the
    distance to a floor that could treat reads as free.
  * The Joule write energy v^2 g t of the device file is itself a lower bound on a real programming pulse.
  * delta, b and T rescale every E_ref by one common factor: they move the absolute gap, not the order of the rules on a
    device. The choice of W (pulses, operations or steps) can change the order, so all three are printed.
"""
import argparse
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402
import n400_report as nr  # noqa: E402

K_B = 1.380649e-23  # J/K, exact in the 2019 SI
INPUTS = 784
WRITE_KEYS = ("write_ltp", "write_ltd", "write_ops")


def bits_for(n_states):
    """Bits to address n_states conductance levels."""
    if n_states < 2:
        raise ValueError(f"n_states must be at least 2, got {n_states}")
    return int(math.ceil(math.log2(n_states)))


def e_bit(temperature, delta):
    """kT ln(1/delta) in joules. delta = 0.5 is the Landauer value kT ln 2."""
    if not 0.0 < delta < 1.0 or temperature <= 0.0:
        raise ValueError("need 0 < delta < 1 and temperature > 0")
    return K_B * temperature * math.log(1.0 / delta)


def counts(rec):
    for k in ("steps_ltp", "steps_ltd"):
        if k not in rec:
            raise ValueError(f"a record lacks {k}: this file predates the state-step counters, rerun the sweep with the current simulator")
    return {"pulses": rec["pulses_ltp"] + rec["pulses_ltd"], "ops": rec["write_ops"],
            "steps": rec["steps_ltp"] + rec["steps_ltd"], "reads": rec["int_events"] * rec["N"]}


def reach_counts(series, target, field):
    """Event counts at the moment a run reaches `target`, interpolated exactly like energy_model.reach (linear between the
    previous checkpoint and the first one at or above the target, from zero counts at chance accuracy)."""
    if not em.CHANCE < target <= 1.0:
        raise ValueError(f"target must be in ({em.CHANCE}, 1.0], got {target}")
    keys = ("pulses", "ops", "steps", "reads")
    prev = {k: 0.0 for k in keys}
    prev_acc = em.CHANCE
    for rec in series:
        cur = counts(rec)
        acc = rec.get(field)
        if acc is None:
            raise ValueError(f"a record has no {field}")
        if acc >= target:
            f = (target - prev_acc) / (acc - prev_acc)
            return {k: prev[k] + f * (cur[k] - prev[k]) for k in keys}
        prev, prev_acc = cur, acc
    return None


def per_seed(by_seed, target, dev, field, temperature, delta, bits):
    """One dict per seed (None if the seed does not reach the target on `field`)."""
    out = []
    for ser in by_seed.values():
        c = reach_counts(ser, target, field)
        r = em.reach(ser, target, dev, False, field)
        if c is None or r is None:
            out.append(None)
            continue
        n = ser[0]["N"]
        b = bits if bits else bits_for(ser[0]["n_states"])
        m = INPUTS * n
        unit = b * e_bit(temperature, delta)
        e_write = sum(r[k] for k in WRITE_KEYS)
        e_total = sum(r[k] for k in em.COMPONENTS)
        row = {"e_write": e_write, "e_total": e_total, "samples": r["samples"], "M": m, "b": b, **c}
        for w in ("pulses", "ops", "steps"):
            row["ref_" + w] = (c[w] + m) * unit
        out.append(row)
    return out


def mean_se(xs):
    mean = sum(xs) / len(xs)
    se = 100 * st.stdev(xs) / (len(xs) ** 0.5) / mean if len(xs) > 1 and mean else 0.0
    return mean, se


def report(runs, dev, targets, min_seeds, select_field, report_field, temperature, delta, bits, out=print):
    rules = sorted({c[0] for c in runs})
    rows = []
    for rule in rules:
        for t in targets:
            best = None
            for cfg, by in runs.items():
                if cfg[0] != rule or len(by) < min_seeds:
                    continue
                v = nr.per_seed_totals(by, t, dev, select_field)
                if any(x is None for x in v):
                    continue
                m = sum(v) / len(v)
                if best is None or m < best[0]:
                    best = (m, cfg)
            if best is None:
                rows.append({"rule": rule, "target": t, "config": None})
                continue
            cfg = best[1]
            seeds = per_seed(runs[cfg], t, dev, report_field, temperature, delta, bits)
            ok = [s for s in seeds if s is not None]
            if len(ok) != len(seeds):
                rows.append({"rule": rule, "target": t, "config": nr.cfg_text(cfg), "reached": False})
                continue
            row = {"rule": rule, "target": t, "config": nr.cfg_text(cfg), "reached": True, "n": len(ok), "b": ok[0]["b"], "M": ok[0]["M"]}
            for k in ("pulses", "ops", "steps", "reads", "e_write", "e_total", "ref_pulses", "ref_ops", "ref_steps", "samples"):
                row[k] = sum(s[k] for s in ok) / len(ok)
            for k in ("e_write", "e_total", "pulses", "samples"):  # standard error of the mean over seeds, as a percentage of the mean (not printed by print_report)
                row[k + "_se"] = mean_se([s[k] for s in ok])[1]
            for w in ("pulses", "ops", "steps"):
                row["gw_" + w], row["gw_" + w + "_se"] = mean_se([s["e_write"] / s["ref_" + w] for s in ok])
                row["gt_" + w], row["gt_" + w + "_se"] = mean_se([s["e_total"] / s["ref_" + w] for s in ok])
            rows.append(row)
    return rows


def sci(x):
    return f"{x:.2e}"


def print_report(rows, dev, temperature, delta, bits, select_field, report_field, out=print):
    eb = e_bit(temperature, delta)
    out(f"{dev['name']}")
    out(f"E_bit = kT ln(1/delta) = {sci(eb)} J (T = {temperature:g} K, delta = {delta:g}); b = {'%d' % bits if bits else 'ceil(log2 n_states) of the device table'}; "
        f"selection on {select_field}, report on {report_field}")
    out("Counts are means over seeds at the target. gap = modelled Joule energy / E_ref, E_ref = (W + M) b E_bit, W = write pulses.")
    out(f"{'rule':9}{'target':>7}  {'M':>8}{'pulses':>10}{'ops':>10}{'steps':>10}{'reads':>10}  {'E_write':>9}{'J/pulse':>10}{'E_total':>9}  {'E_ref':>9}  "
        f"{'write gap (se%)':>16}{'total gap (se%)':>17}  {'gap, W=ops':>11}{'gap, W=steps':>13}")
    for r in rows:
        head = f"{r['rule']:9}{int(round(r['target'] * 100)):>6}%"
        if r["config"] is None:
            out(f"{head}  not reached ({select_field})")
            continue
        if not r["reached"]:
            out(f"{head}  not reached on every seed ({report_field})")
            continue
        out(f"{head}  {r['M']:>8d}{sci(r['pulses']):>10}{sci(r['ops']):>10}{sci(r['steps']):>10}{sci(r['reads']):>10}  "
            f"{em.fmt_energy(r['e_write']):>9}{sci(r['e_write'] / r['pulses']):>10}{em.fmt_energy(r['e_total']):>9}  {em.fmt_energy(r['ref_pulses']):>9}  "
            f"{sci(r['gw_pulses']) + ' (' + format(r['gw_pulses_se'], '.1f') + ')':>16}{sci(r['gt_pulses']) + ' (' + format(r['gt_pulses_se'], '.1f') + ')':>17}  "
            f"{sci(r['gw_ops']):>11}{sci(r['gw_steps']):>13}")
    out()
    out("Rescaling with delta: E_ref grows by ln(1/delta') / ln(1/delta), so every gap above is divided by that factor (the order of the rules does not change).")
    for d in (1e-3, 1e-6, 1e-9):
        out(f"  delta' = {d:g}: E_bit = {sci(e_bit(temperature, d))} J, gaps divided by {math.log(1 / d) / math.log(1 / delta):.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("device")
    ap.add_argument("--targets", default="0.7,0.75,0.8,0.85")
    ap.add_argument("--min-seeds", type=int, default=5)
    ap.add_argument("--select-field", default="acc_val")
    ap.add_argument("--report-field", default="acc")
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--bits", type=int, default=0)
    a = ap.parse_args(argv)
    with open(a.device) as fh:
        dev = em.load_device(json.load(fh))
    runs = em.load_runs(a.results)
    targets = [float(x) for x in a.targets.split(",")]
    rows = report(runs, dev, targets, a.min_seeds, a.select_field, a.report_field, a.temperature, a.delta, a.bits)
    print_report(rows, dev, a.temperature, a.delta, a.bits, a.select_field, a.report_field)
    return rows


if __name__ == "__main__":
    main()
