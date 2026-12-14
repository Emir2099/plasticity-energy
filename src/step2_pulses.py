"""Step 2: write-pulse energy parameters from your pulse measurements.

    python3 -I src/step2_pulses.py pulses.csv --out step2_out.json [--allow-missing-ltd]

pulses.csv columns:  direction, v_V, t_s, g_before_S   and optionally  i_mean_A
    direction   ltp (potentiating pulse) or ltd (depressing pulse)
    v_V         pulse amplitude in volts (sign is ignored)
    t_s         pulse width in seconds
    g_before_S  conductance in siemens just before the pulse (from your read)
    i_mean_A    mean current during the pulse in amperes (sign ignored). Give it for every pulse of a direction or for
                none. With it the script measures energy as v * i * t. Without it, energy is assumed to be the Joule
                heating v^2 * G * t of the device before the pulse.
Several hundred pulses per direction, spread across the conductance range, give a stable estimate.

Model used by energy_model.py:  E_pulse = e_fixed + v^2 * t * G_before.  e_fixed is the average amount by which the
measured pulse energy exceeds the Joule heating at the pre-pulse conductance (switching transient, driver loss).
If the measured energy is below the Joule estimate on average, e_fixed is set to 0 and a warning is printed.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import devfit  # noqa: E402


def analyse(path, allow_missing_ltd=False):
    rows, lines = devfit.read_table(path, ["direction", "v_V", "t_s", "g_before_S"], ["i_mean_A"])
    groups = {"ltp": [], "ltd": []}
    for r, n in zip(rows, lines):
        d = r["direction"].lower()
        if d not in groups:
            raise ValueError(f"{path} line {n}: direction must be ltp or ltd, got {r['direction']!r}")
        v = abs(devfit.num(r["v_V"], f"{path} line {n} v_V", "any"))
        if not v > 0:
            raise ValueError(f"{path} line {n} v_V: must not be zero")
        t = devfit.num(r["t_s"], f"{path} line {n} t_s")
        g = devfit.num(r["g_before_S"], f"{path} line {n} g_before_S")
        raw_i = r.get("i_mean_A")
        i = None if raw_i is None or str(raw_i).strip() == "" else abs(devfit.num(raw_i, f"{path} line {n} i_mean_A", "any"))
        groups[d].append((v, t, g, i))
    warnings = []
    if not groups["ltp"]:
        raise ValueError(f"{path}: no ltp rows")
    if not groups["ltd"]:
        if not allow_missing_ltd:
            raise ValueError(f"{path}: no ltd rows (use --allow-missing-ltd to assume depression pulses equal potentiation)")
        groups["ltd"] = list(groups["ltp"])
        warnings.append("no ltd rows: depression assumed identical to potentiation")
    out = {}
    for d, g in groups.items():
        have_i = [x[3] is not None for x in g]
        if any(have_i) and not all(have_i):
            raise ValueError(f"{path}: {d} rows must all have i_mean_A or none of them")
        joule = [v * v * t * gg for v, t, gg, _ in g]
        res = {"n": len(g), "v_V": statistics.median(x[0] for x in g), "t_s": statistics.median(x[1] for x in g),
               "e_mean_joule_J": statistics.fmean(joule), "current_measured": all(have_i)}
        if all(have_i):
            meas = [v * i * t for v, t, _, i in g]
            raw = statistics.fmean(m - j for m, j in zip(meas, joule))
            res.update(e_mean_measured_J=statistics.fmean(meas), e_fixed_raw_J=raw, e_fixed_J=max(0.0, raw),
                       measured_over_joule=statistics.fmean(meas) / res["e_mean_joule_J"])
            if raw < 0:
                warnings.append(f"{d}: measured energy is below the Joule estimate on average "
                                f"(ratio {res['measured_over_joule']:.2f}); e_fixed set to 0")
        else:
            res.update(e_mean_measured_J=None, e_fixed_raw_J=None, e_fixed_J=0.0, measured_over_joule=None)
            warnings.append(f"{d}: no current measured, energy assumed to be Joule heating v^2 * G * t")
        if len({x[0] for x in g}) > 1:
            warnings.append(f"{d}: pulse amplitude varies across rows, v_V reported as the median")
        out[d] = res
    out["warnings"] = warnings
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pulses")
    ap.add_argument("--out", default="step2_out.json")
    ap.add_argument("--allow-missing-ltd", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = analyse(a.pulses, a.allow_missing_ltd)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)
    for d in ("ltp", "ltd"):
        r = res[d]
        meas = "n/a" if r["e_mean_measured_J"] is None else f"{r['e_mean_measured_J']:.3g} J"
        print(f"{d}: {r['n']} pulses, v = {r['v_V']:.3g} V, t = {r['t_s']:.3g} s, e_fixed = {r['e_fixed_J']:.3g} J, "
              f"mean measured = {meas}, mean Joule = {r['e_mean_joule_J']:.3g} J")
    for w in res["warnings"]:
        print("WARNING:", w)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
