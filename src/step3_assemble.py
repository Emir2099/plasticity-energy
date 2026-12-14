"""Step 3: combine step 1, step 2 and your peripheral circuit numbers into the device file for energy_model.py.

    python3 -I src/step3_assemble.py step1_out.json step2_out.json peripheral.json --out my_device.json
        [--name "my memristor"] [--write-model conductance|constant]

peripheral.json: copy peripheral_template.json and fill it in. Each energy term takes exactly ONE of these forms
    {"direct_J": 1e-12}                      energy per event, if you have the number (SPICE, measurement, datasheet)
    {"cap_F": 2e-13, "volt_V": 1.0}          one charge and discharge cycle of a capacitance: E = C * V^2
    {"ops": 40, "j_per_op": 1e-14}           digital arithmetic: E = ops * energy per operation   (rule_eval only)
static power takes {"direct_W": 1e-6} or {"current_A": 1e-6, "volt_V": 1.0} (P = I * V).
Write 0 (not null) for a term that does not apply. sample_time_s is the wall time per training sample (default 0.1 s,
which is what the simulator uses).

--write-model conductance (default): pulse energy = e_fixed + v^2 * t * G, with G taken from the simulated device state.
--write-model constant: one measured mean energy per pulse (the measured mean if you gave currents, else the mean Joule value).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import devfit  # noqa: E402
import energy_model  # noqa: E402

SIM_LEGACY = {"kind": "linear", "gmin_ratio": 0.02, "nu_ltp": 0.0, "nu_ltd": 0.0, "pulses_ltp": 31, "pulses_ltd": 31}
FORMS = {"direct_J": ("direct_J",), "cap_F": ("cap_F", "volt_V"), "ops": ("ops", "j_per_op")}


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def term_energy(obj, name, allow_ops=False):
    if not isinstance(obj, dict):
        raise ValueError(f"peripheral.{name} must be an object")
    keys = {k for k in obj if not k.startswith("_")}
    for form, fields in FORMS.items():
        if keys == set(fields):
            if form == "ops" and not allow_ops:
                raise ValueError(f"peripheral.{name}: the ops form is only for rule_eval")
            vals = [devfit.num(obj[f], f"peripheral.{name}.{f}", "nonneg") for f in fields]
            if form == "direct_J":
                return vals[0]
            return vals[0] * vals[1] ** 2 if form == "cap_F" else vals[0] * vals[1]
    raise ValueError(f"peripheral.{name}: give exactly one of {[list(f) for f in FORMS.values()]}, got {sorted(keys)}")


def static_power(obj):
    if not isinstance(obj, dict):
        raise ValueError("peripheral.static must be an object")
    keys = {k for k in obj if not k.startswith("_")}
    if keys == {"direct_W"}:
        return devfit.num(obj["direct_W"], "peripheral.static.direct_W", "nonneg")
    if keys == {"current_A", "volt_V"}:
        return (devfit.num(obj["current_A"], "peripheral.static.current_A", "nonneg")
                * devfit.num(obj["volt_V"], "peripheral.static.volt_V", "nonneg"))
    raise ValueError(f"peripheral.static: give {{direct_W}} or {{current_A, volt_V}}, got {sorted(keys)}")


def build_device(s1, s2, per, name, write_model):
    if write_model not in ("conductance", "constant"):
        raise ValueError("write model must be 'conductance' or 'constant'")
    g_max = s1["g_max_S"]
    sides = {}
    for d in ("ltp", "ltd"):
        r = s2[d]
        if write_model == "conductance":
            sides[d] = {"model": "conductance", "e_fixed_J": r["e_fixed_J"], "v_V": r["v_V"], "t_s": r["t_s"],
                        "g_max_S": g_max}
        else:
            e = r["e_mean_measured_J"] if r["e_mean_measured_J"] is not None else r["e_mean_joule_J"]
            sides[d] = {"model": "constant", "e_fixed_J": e}
    p = {k: v for k, v in per.items() if not k.startswith("_")}
    need = ["input_spike", "output_spike", "rule_eval", "write_op_overhead", "static"]
    missing = [k for k in need if k not in p]
    if missing:
        raise ValueError(f"peripheral.json is missing {missing}")
    dev = {"name": name,
           "read": {"model": "conductance", "v_read_V": s1["v_read_V"], "t_read_s": s1["t_read_s"], "g_max_S": g_max},
           "write": {"ltp": sides["ltp"], "ltd": sides["ltd"],
                     "e_per_write_op_J": term_energy(p["write_op_overhead"], "write_op_overhead")},
           "e_input_spike_J": term_energy(p["input_spike"], "input_spike"),
           "e_output_spike_J": term_energy(p["output_spike"], "output_spike"),
           "e_rule_eval_J": term_energy(p["rule_eval"], "rule_eval", allow_ops=True),
           "p_static_W": static_power(p["static"]),
           "sample_time_s": devfit.num(p.get("sample_time_s", 0.1), "peripheral.sample_time_s"),
           "table": {k: s1.get(k) for k in ("gmin_ratio", "nu_ltp", "nu_ltd", "pulses_ltp", "pulses_ltd")}}
    energy_model.load_device(dev)  # same validation the energy script applies
    return dev


def sanity_report(dev, s1):
    rd, wr = dev["read"], dev["write"]
    lines = ["Energy per event at three conductance states (w = G / g_max):",
             f"{'w':>5} {'read/synapse':>14} {'LTP pulse':>12} {'LTD pulse':>12} {'LTP/read':>10} {'LTD/read':>10}"]
    for w in (1.0, 0.5, 0.1):
        e_r = rd["v_read_V"] ** 2 * rd["t_read_s"] * rd["g_max_S"] * w
        e_p = []
        for side in ("ltp", "ltd"):
            s = wr[side]
            e_p.append(s["e_fixed_J"] + (s["v_V"] ** 2 * s["t_s"] * s["g_max_S"] * w if s["model"] == "conductance" else 0.0))
        lines.append(f"{w:>5.1f} {e_r:>14.3g} {e_p[0]:>12.3g} {e_p[1]:>12.3g} {e_p[0] / e_r:>10.3g} {e_p[1] / e_r:>10.3g}")
    lines.append("In the stored simulation results each write pulse comes with roughly 200 to 3,400 synaptic reads (median about")
    lines.append("800), so writes matter only if a pulse costs about that many reads or more (the LTP/read and LTD/read columns).")
    warn = []
    diff = energy_model.table_mismatch(energy_model.load_table(dev["table"]), SIM_LEGACY)
    if diff:
        warn.append("The stored simulation results assume an ideal linear device with 31 pulses per swing and g_min = 2% of g_max. "
                    "Your device differs: " + "; ".join(diff) + ". Energies from the stored results are preliminary until the "
                    "simulator is rerun with a table that matches your device.")
    return lines, warn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step1")
    ap.add_argument("step2")
    ap.add_argument("peripheral")
    ap.add_argument("--out", default="my_device.json")
    ap.add_argument("--name", default="my device")
    ap.add_argument("--write-model", default="conductance")
    a = ap.parse_args(argv)
    try:
        s1, s2, per = (load_json(p) for p in (a.step1, a.step2, a.peripheral))
        dev = build_device(s1, s2, per, a.name, a.write_model)
    except (ValueError, OSError, KeyError) as e:
        print(f"error: {e!r}" if isinstance(e, KeyError) else f"error: {e}", file=sys.stderr)
        return 2
    with open(a.out, "w") as fh:
        json.dump(dev, fh, indent=2)
    lines, warn = sanity_report(dev, s1)
    print("\n".join(lines))
    for w in warn + s1.get("warnings", []) + s2.get("warnings", []):
        print("WARNING:", w)
    print(f"wrote {a.out}")
    print(f"next: python3 -I src/energy_model.py examples/ideal_device_runs.jsonl {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
