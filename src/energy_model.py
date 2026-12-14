"""Energy model for the plasticity-rule pilot.

Turns the event counters written by the simulator (results JSONL) into training energy in joules for a device
that YOU describe in a JSON file, then reports the cheapest configuration of each rule that reaches each test
accuracy.

    python3 src/energy_model.py RESULTS.jsonl DEVICE.json [--targets 0.5,0.6,0.7,0.8] [--min-seeds 2] [--csv out.csv]
                            [--subthreshold]

Scope (read this before quoting a number)
  * Training energy only: the labelling pass and the test pass are not counted.
  * Energy is a sum of event counts times per-event energies. It is an accounting model, not a thermodynamic bound.
  * Weights in the simulator are normalised conductances w = G / g_max with w in [g_min / g_max, 1] (0.02 for the
    stored ideal-device results, the measured ratio for a device table). Conductance-dependent
    energies use the sums the simulator logs: read_g_sum (sum of w over every synapse read) and
    write_g_sum_ltp / write_g_sum_ltd (sum of w of the device at each pulse, state before the pulse).
  * The vdsp rule programs with an analog amplitude. Its write energy uses write_ag_sum_ltp / write_ag_sum_ltd, the sum of
    w (V / V_max)^2 over the pulses that switch, with V_max the full-amplitude pulse of the device file; results files from
    before that counter existed fall back to write_g_sum_*, which is the same thing for a full-amplitude pulse.
    Pulses below the switching threshold change nothing but still dissipate v^2 g t on every cell of the column
    (write_sub_g_sum_*): they are left out by default, to match the other rules, which pay only for the cells they switch,
    and charged with --subthreshold.

Energy terms (all in joules)
  read          'conductance': v_read_V^2 * t_read_s * g_max_S * read_g_sum        (Joule heating of the read)
                'constant'   : e_per_synapse_read_J * int_events * N
  write_ltp/ltd e_fixed_J * pulses  (+ v_V^2 * t_s * g_max_S * write_g_sum   when model is 'conductance')
  write_ops     e_per_write_op_J * write_ops          (addressing or driver overhead per write operation)
  input_spikes  e_input_spike_J * in_spikes           (encoder and routing, every input spike)
  output_spikes e_output_spike_J * out_spikes         (neuron firing and inhibition)
  rule_eval     e_rule_eval_J * rule_evals            (trace or comparator arithmetic per weight-change evaluation)
  static        p_static_W * sample_time_s * samples  (leakage during training; the simulator uses 0.1 s per sample)

A target is reached at the first checkpoint whose accuracy is at or above it. The cost is interpolated linearly
between the previous checkpoint and that one, starting from zero cost at accuracy 0.10 (chance). A configuration
counts only if every one of its seeds reaches the target.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict

CHANCE = 0.10
COMPONENTS = ["read", "write_ltp", "write_ltd", "write_ops", "input_spikes", "output_spikes", "rule_eval", "static"]
REQUIRED_RECORD_KEYS = ["rule", "seed", "N", "n_states", "lut", "samples", "acc", "in_spikes", "out_spikes",
                        "pulses_ltp", "pulses_ltd", "rule_evals", "write_ops", "int_events", "read_g_sum",
                        "write_g_sum_ltp", "write_g_sum_ltd"]
CONFIG_KEYS = ["rule", "N", "n_states", "lut", "ep", "em_ratio", "eh", "dev_tag", "variant"]
N_CONFIG_COLUMNS = 7  # CSV columns before the table tag (the tag is written last)

TOP_KEYS = {"name", "read", "write", "e_input_spike_J", "e_output_spike_J", "e_rule_eval_J", "p_static_W",
            "sample_time_s", "table"}
TABLE_KEYS = {"gmin_ratio", "nu_ltp", "nu_ltd", "pulses_ltp", "pulses_ltd", "kind", "tag"}
TOL_GMIN, TOL_NU, TOL_PULSES = 0.01, 0.3, 0.10  # absolute on g_min / g_max, absolute on nu, relative on pulse count
READ_KEYS = {"model", "v_read_V", "t_read_s", "g_max_S", "e_per_synapse_read_J"}
WRITE_KEYS = {"ltp", "ltd", "e_per_write_op_J"}
SIDE_KEYS = {"model", "e_fixed_J", "v_V", "t_s", "g_max_S"}


def _clean(d, where):
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be an object")
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _check_keys(d, allowed, where):
    extra = set(d) - allowed
    if extra:
        raise ValueError(f"unknown key(s) in {where}: {sorted(extra)}; allowed: {sorted(allowed)}")


def _num(d, key, where, default=None):
    if key not in d:
        if default is None:
            raise ValueError(f"{where}.{key} is missing: fill it in")
        return float(default)
    v = d[key]
    if v is None:
        raise ValueError(f"{where}.{key} is null: fill it in (write 0 if this term does not apply)")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{where}.{key} must be a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{where}.{key} must be finite and >= 0, got {v}")
    return v


def load_device(obj):
    """Validate a device description (already parsed JSON) and return a normalised dict."""
    top = _clean(obj, "device")
    _check_keys(top, TOP_KEYS, "device")
    read = _clean(top.get("read"), "device.read")
    _check_keys(read, READ_KEYS, "device.read")
    model = read.get("model")
    if model == "conductance":
        rd = {"model": model, "v_read_V": _num(read, "v_read_V", "read"), "t_read_s": _num(read, "t_read_s", "read"),
              "g_max_S": _num(read, "g_max_S", "read")}
    elif model == "constant":
        rd = {"model": model, "e_per_synapse_read_J": _num(read, "e_per_synapse_read_J", "read")}
    else:
        raise ValueError("device.read.model must be 'conductance' or 'constant'")
    write = _clean(top.get("write"), "device.write")
    _check_keys(write, WRITE_KEYS, "device.write")
    wr = {"e_per_write_op_J": _num(write, "e_per_write_op_J", "write", default=0.0)}
    for side in ("ltp", "ltd"):
        s = _clean(write.get(side), f"device.write.{side}")
        _check_keys(s, SIDE_KEYS, f"device.write.{side}")
        m = s.get("model")
        if m == "conductance":
            wr[side] = {"model": m, "e_fixed_J": _num(s, "e_fixed_J", side, default=0.0),
                        "v_V": _num(s, "v_V", side), "t_s": _num(s, "t_s", side), "g_max_S": _num(s, "g_max_S", side)}
        elif m == "constant":
            wr[side] = {"model": m, "e_fixed_J": _num(s, "e_fixed_J", side)}
        else:
            raise ValueError(f"device.write.{side}.model must be 'conductance' or 'constant'")
    dev = {"name": str(top.get("name", "unnamed device")), "read": rd, "write": wr,
           "e_input_spike_J": _num(top, "e_input_spike_J", "device", default=0.0),
           "e_output_spike_J": _num(top, "e_output_spike_J", "device", default=0.0),
           "e_rule_eval_J": _num(top, "e_rule_eval_J", "device", default=0.0),
           "p_static_W": _num(top, "p_static_W", "device", default=0.0),
           "sample_time_s": _num(top, "sample_time_s", "device", default=0.1)}
    dev["table"] = load_table(top["table"]) if top.get("table") is not None else None
    return dev


def load_table(obj):
    """The conductance table of the device (what step1_conductance.py measured). nu_ltd and pulses_ltd may be null
    when no depression sweep was made; the depression curve is then taken equal to the potentiation curve."""
    t = _clean(obj, "device.table")
    _check_keys(t, TABLE_KEYS, "device.table")
    kind = t.get("kind", "curve")
    if kind not in ("curve", "window"):
        raise ValueError(f"device.table.kind must be 'curve' or 'window', got {kind!r}")
    if kind == "window":  # window-model device (devtable.window_device): identified by its tag
        if not isinstance(t.get("tag"), str) or not t["tag"]:
            raise ValueError("device.table.tag must be the tag of the window device")
        for k in ("gmin_ratio", "pulses_ltp", "pulses_ltd"):
            v = t.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"device.table.{k} must be a positive number for a window device, got {v!r}")
        return {"kind": "window", "tag": t["tag"], "gmin_ratio": float(t["gmin_ratio"]),
                "pulses_ltp": float(t["pulses_ltp"]), "pulses_ltd": float(t["pulses_ltd"]), "ltd_assumed": False}
    for k in ("gmin_ratio", "nu_ltp", "pulses_ltp"):
        if k not in t or t[k] is None:
            raise ValueError(f"device.table.{k} is missing: rebuild the device file with step3_assemble.py")

    def number(key, lo=None, hi=None):
        v = t[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"device.table.{key} must be a finite number, got {v!r}")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ValueError(f"device.table.{key} out of range: {v}")
        return float(v)

    out = {"gmin_ratio": number("gmin_ratio", 1e-6, 0.999999), "nu_ltp": number("nu_ltp"),
           "pulses_ltp": number("pulses_ltp", 2), "ltd_assumed": t.get("nu_ltd") is None or t.get("pulses_ltd") is None}
    if out["ltd_assumed"]:
        out["nu_ltd"], out["pulses_ltd"] = out["nu_ltp"], out["pulses_ltp"]
    else:
        out["nu_ltd"], out["pulses_ltd"] = number("nu_ltd"), number("pulses_ltd", 2)
    return out


def record_table(rec):
    """The device table a result record was simulated with, or None when it cannot be told."""
    if rec.get("dev_kind") == "window":
        return {"kind": "window", "tag": rec.get("dev_tag"), "gmin_ratio": rec["dev_gmin"],
                "pulses_ltp": rec["dev_np_ltp"], "pulses_ltd": rec["dev_np_ltd"]}
    if rec.get("dev_gmin") is not None:
        return {"kind": rec.get("dev_kind", "curve"), "gmin_ratio": rec["dev_gmin"], "nu_ltp": rec["dev_nu_ltp"],
                "nu_ltd": rec["dev_nu_ltd"], "pulses_ltp": rec["dev_np_ltp"], "pulses_ltd": rec["dev_np_ltd"]}
    if rec.get("lut") == "linear":  # results written before tables were recorded: ideal linear device, g_min 2%
        n = rec["n_states"] - 1
        return {"kind": "linear", "gmin_ratio": 0.02, "nu_ltp": 0.0, "nu_ltd": 0.0, "pulses_ltp": n, "pulses_ltd": n}
    return None


def describe_table(t):
    if t is None:
        return "unknown device table"
    kind = t.get("kind")
    if kind == "window":
        return (f"window-model device {t['tag']}: g_min = {100 * t['gmin_ratio']:.1f}% of g_max, nominal pulses per unit "
                f"weight {t['pulses_ltp']:.0f} LTP / {t['pulses_ltd']:.0f} LTD")
    head = "ideal linear device" if kind == "linear" else "legacy single-curve device" if kind == "legacy-nonlinear" else "curve device"
    return (f"{head}: g_min = {100 * t['gmin_ratio']:.1f}% of g_max, nu_ltp = {t['nu_ltp']:.2f}, nu_ltd = {t['nu_ltd']:.2f}, "
            f"{t['pulses_ltp']:.0f} LTP / {t['pulses_ltd']:.0f} LTD pulses per full swing")


def table_mismatch(dev_table, sim_table):
    """Human-readable list of the ways the simulated table differs from the device (empty: they match)."""
    if sim_table is None:
        return ["the results file does not say which device table it was simulated with"]
    if dev_table.get("kind") == "window" or sim_table.get("kind") == "window":
        if dev_table.get("kind") == sim_table.get("kind") and dev_table.get("tag") == sim_table.get("tag"):
            return []
        return [f"the device is {describe_table(dev_table)} but the simulation used {describe_table(sim_table)}"]
    out = []
    if sim_table.get("kind") == "legacy-nonlinear":
        out.append("the simulation used a legacy single-curve table that is not matched to any measured device")
    if abs(dev_table["gmin_ratio"] - sim_table["gmin_ratio"]) > TOL_GMIN:
        out.append(f"g_min / g_max {100 * sim_table['gmin_ratio']:.1f}% simulated vs {100 * dev_table['gmin_ratio']:.1f}% device")
    for k in ("nu_ltp", "nu_ltd"):
        if abs(dev_table[k] - sim_table[k]) > TOL_NU:
            out.append(f"{k} {sim_table[k]:.2f} simulated vs {dev_table[k]:.2f} device")
    for k in ("pulses_ltp", "pulses_ltd"):
        if abs(dev_table[k] - sim_table[k]) > TOL_PULSES * sim_table[k]:
            out.append(f"{k} {sim_table[k]:.0f} simulated vs {dev_table[k]:.0f} device")
    return out


def components(rec, dev, subthreshold=False):
    """Cumulative training energy of one checkpoint record, by component, in joules. subthreshold adds the Joule energy of
    the vdsp pulses that were too small to switch the cell (in the write_ltp and write_ltd components)."""
    rd = dev["read"]
    if rd["model"] == "conductance":
        e_read = rd["v_read_V"] ** 2 * rd["t_read_s"] * rd["g_max_S"] * rec["read_g_sum"]
    else:
        e_read = rd["e_per_synapse_read_J"] * rec["int_events"] * rec["N"]
    out = {"read": e_read}
    for side in ("ltp", "ltd"):
        w = dev["write"][side]
        e = w["e_fixed_J"] * rec["pulses_" + side]
        if w["model"] == "conductance":
            gs = rec.get("write_ag_sum_" + side, rec["write_g_sum_" + side])
            if subthreshold:
                gs += rec.get("write_sub_g_sum_" + side, 0.0)
            e += w["v_V"] ** 2 * w["t_s"] * w["g_max_S"] * gs
        out["write_" + side] = e
    out["write_ops"] = dev["write"]["e_per_write_op_J"] * rec["write_ops"]
    out["input_spikes"] = dev["e_input_spike_J"] * rec["in_spikes"]
    out["output_spikes"] = dev["e_output_spike_J"] * rec["out_spikes"]
    out["rule_eval"] = dev["e_rule_eval_J"] * rec["rule_evals"]
    out["static"] = dev["p_static_W"] * dev["sample_time_s"] * rec["samples"]
    return out


def load_runs(path):
    """{config: {seed: [records sorted by samples]}}"""
    runs = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            missing = [k for k in REQUIRED_RECORD_KEYS if k not in r]
            if missing:
                raise ValueError(f"{path} line {n} lacks {missing}: this file predates the energy counters, "
                                 f"rerun the sweep with the current simulator")
            cfg = tuple(r.get(k) for k in CONFIG_KEYS)
            runs[cfg][r["seed"]].append(r)
    for cfg in runs:
        for seed in runs[cfg]:
            runs[cfg][seed].sort(key=lambda r: r["samples"])
            samples = [r["samples"] for r in runs[cfg][seed]]
            if len(set(samples)) != len(samples):
                raise ValueError(f"duplicate checkpoints for config {cfg} seed {seed}: deduplicate the file")
    return runs


def reach(series, target, dev, subthreshold=False, field="acc"):
    """Components (and samples) at the moment a run first reaches `target` in the accuracy `field`, or None."""
    if not CHANCE < target <= 1.0:
        raise ValueError(f"target must be in ({CHANCE}, 1.0], got {target}")
    prev = {k: 0.0 for k in COMPONENTS}
    prev_samples, prev_acc = 0.0, CHANCE
    for rec in series:
        cur = components(rec, dev, subthreshold)
        acc = rec.get(field)
        if acc is None:
            raise ValueError(f"a record has no {field}: that accuracy was not measured in this file")
        if acc >= target:
            f = (target - prev_acc) / (acc - prev_acc)  # prev_acc < target <= acc, so the denominator is > 0
            out = {k: prev[k] + f * (cur[k] - prev[k]) for k in COMPONENTS}
            out["samples"] = prev_samples + f * (rec["samples"] - prev_samples)
            return out
        prev, prev_samples, prev_acc = cur, float(rec["samples"]), acc
    return None


def evaluate(runs, dev, targets, min_seeds=2, subthreshold=False, field="acc"):
    """One row per (config, target) for which every seed reaches the target in the accuracy `field`."""
    rows = []
    for cfg, by_seed in runs.items():
        if len(by_seed) < min_seeds:
            continue
        for t in targets:
            per_seed = [reach(s, t, dev, subthreshold, field) for s in by_seed.values()]
            if any(p is None for p in per_seed):
                continue
            n = len(per_seed)
            mean = {k: sum(p[k] for p in per_seed) / n for k in COMPONENTS + ["samples"]}
            mean["total"] = sum(mean[k] for k in COMPONENTS)
            rows.append({"config": cfg, "target": t, "seeds": n, **mean})
    return rows


def best_rows(rows):
    best = {}
    for r in rows:
        key = (r["config"][0], r["target"])
        if key not in best or r["total"] < best[key]["total"]:
            best[key] = r
    return best


def fmt_energy(e):
    if e == 0:
        return "0 J"
    for scale, unit in ((1.0, "J"), (1e-3, "mJ"), (1e-6, "uJ"), (1e-9, "nJ"), (1e-12, "pJ"), (1e-15, "fJ")):
        if abs(e) >= scale:
            return f"{e / scale:.3g} {unit}"
    return f"{e:.3g} J"


def cfg_text(cfg):
    rule, N, ns, lut, ep, ratio, eh = cfg[:N_CONFIG_COLUMNS]
    if rule == "vdsp":  # no learning rate: the configuration is the network-parameter override, if any
        return f"N={N} {cfg[N_CONFIG_COLUMNS + 1] or 'default network'}"
    if rule == "oja":
        return f"N={N} eh={eh}"
    return f"N={N} rate={ep} ltd_ratio={ratio}"


def table_report(dev, runs, best):
    """Lines saying whether the results were simulated with the conductance table of the device."""
    sims = {}
    for r in best.values():
        first = next(iter(runs[r["config"]].values()))[0]
        sims.setdefault(describe_table(record_table(first)), record_table(first))
    if not sims:
        return []
    lines = [""]
    if dev["table"] is None:
        lines.append("NOTE: the device file has no 'table' section (built by an older step3_assemble.py), so the script cannot")
        lines.append("check that the simulated device matches yours. Rebuild the device file with the current step3_assemble.py.")
        lines += [f"  simulated with: {d}" for d in sims]
        return lines
    lines.append(f"Your device table:  {describe_table({'kind': 'curve', **dev['table']})}")
    bad = False
    for desc, t in sims.items():
        diff = table_mismatch(dev["table"], t)
        lines.append(f"Simulated with:     {desc}")
        if diff:
            bad = True
            lines.append("  differences: " + "; ".join(diff))
    if dev["table"]["ltd_assumed"]:
        lines.append("Note: no depression sweep, so the depression curve was taken equal to the potentiation curve.")
    if bad:
        lines.append("WARNING: PRELIMINARY. The simulation does not use your device's conductance table, so state-dependent")
        lines.append("energies, the pulse counts and possibly the ranking of the rules can change. Rerun the simulator with your")
        lines.append("table (devtable.from_step1) before quoting these numbers.")
    else:
        lines.append("The simulated table matches your device within tolerance "
                     f"(g_min {TOL_GMIN}, nu {TOL_NU}, pulses {int(TOL_PULSES * 100)}%).")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="Training energy at matched accuracy for each plasticity rule")
    ap.add_argument("results")
    ap.add_argument("device")
    ap.add_argument("--targets", default="0.5,0.6,0.7,0.75,0.8")
    ap.add_argument("--min-seeds", type=int, default=2)
    ap.add_argument("--csv", help="write every configuration that reaches each target to this CSV")
    ap.add_argument("--acc-field", default="acc", choices=["acc", "acc_val"],
                    help="accuracy that sets the target: acc (test set) or acc_val (held-out validation images)")
    ap.add_argument("--subthreshold", action="store_true",
                    help="also charge the vdsp pulses below the switching threshold (v^2 g t on every driven cell)")
    a = ap.parse_args(argv)
    try:
        with open(a.device) as fh:
            dev = load_device(json.load(fh))
        targets = [float(x) for x in a.targets.split(",")]
        runs = load_runs(a.results)
        rows = evaluate(runs, dev, targets, a.min_seeds, a.subthreshold, a.acc_field)
    except (ValueError, OSError) as e:  # json.JSONDecodeError is a ValueError
        print(f"error: {e}", file=sys.stderr)
        return 2
    best = best_rows(rows)
    rules = sorted({c[0] for c in runs})
    print(f"Device: {dev['name']}")
    print(f"Training energy to reach each {'validation' if a.acc_field == 'acc_val' else 'test'} accuracy. Best configuration per rule, mean over seeds,")
    print("every seed must reach the target. Labelling and test passes are not counted.")
    if a.subthreshold:
        print("Sub-threshold vdsp pulses are charged (v^2 g t on every driven cell).")
    print()
    print(f"{'rule':<9}{'target':>7}  {'energy':>9}  {'samples':>8}  {'config':<30} breakdown")
    for rule in rules:
        for t in targets:
            r = best.get((rule, t))
            if r is None:
                print(f"{rule:<9}{int(round(t * 100)):>6}%  {'not reached':>9}")
                continue
            parts = sorted(((r[k] / r["total"] if r["total"] > 0 else 0.0, k) for k in COMPONENTS), reverse=True)
            br = ", ".join(f"{k} {100 * s:.0f}%" for s, k in parts if s >= 0.01)
            print(f"{rule:<9}{int(round(t * 100)):>6}%  {fmt_energy(r['total']):>9}  {r['samples']:>8.0f}  "
                  f"{cfg_text(r['config']):<30} {br}")
    for line in table_report(dev, runs, best):
        print(line)
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["rule", "N", "n_states", "lut", "rate", "ltd_ratio", "oja_rate", "target", "seeds",
                        "samples", "total_J"] + [c + "_J" for c in COMPONENTS] + ["is_best_for_rule", "sim_table", "variant"])
            for r in sorted(rows, key=lambda r: (r["config"][0], r["target"], r["total"])):
                b = best[(r["config"][0], r["target"])] is r
                w.writerow(list(r["config"][:N_CONFIG_COLUMNS]) + [r["target"], r["seeds"], round(r["samples"], 1), r["total"]]
                           + [r[c] for c in COMPONENTS] + [int(b), r["config"][N_CONFIG_COLUMNS] or "legacy", r["config"][N_CONFIG_COLUMNS + 1] or ""])
        print(f"\nwrote {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
