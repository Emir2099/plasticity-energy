"""Step 1: conductance window and curve shape from your potentiation and depression measurements.

    python3 -I src/step1_conductance.py potentiation.csv --depression depression.csv --v-read 0.1 --t-read 1e-6 --out step1_out.json

potentiation.csv / depression.csv : columns  pulse_index, conductance_S   (optional column: cycle)
    One row per pulse: the conductance in siemens read after that pulse, at the read voltage you pass with --v-read.
    Potentiation starts from the lowest conductance state and applies identical pulses; depression starts from the
    highest state. If you have several cycles add a 'cycle' column; values are averaged per pulse_index.
--v-read  read voltage in volts (the voltage used to measure the conductance)
--t-read  duration of one read in seconds
Lines starting with '#' are ignored. Depression is optional but recommended.

Output (JSON): g_max_S, g_min_S, gmin_ratio, nu_ltp, nu_ltd, pulses_ltp, pulses_ltd, n_states_suggested, fit errors.
nu is the curvature of y = (1 - exp(-nu x)) / (1 - exp(-nu)); 0 is a linear device.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import devfit  # noqa: E402


def load_curve(path, rising):
    rows, lines = devfit.read_table(path, ["pulse_index", "conductance_S"], ["cycle"])
    by_idx = {}
    for r, n in zip(rows, lines):
        idx = devfit.num(r["pulse_index"], f"{path} line {n} pulse_index", "nonneg")
        if idx != int(idx):
            raise ValueError(f"{path} line {n}: pulse_index must be a whole number, got {idx}")
        by_idx.setdefault(int(idx), []).append(devfit.num(r["conductance_S"], f"{path} line {n} conductance_S"))
    idxs = sorted(by_idx)
    if len(idxs) < 8:
        raise ValueError(f"{path}: need at least 8 distinct pulse indices, got {len(idxs)}")
    mean_g = [statistics.fmean(by_idx[i]) for i in idxs]
    rel = [statistics.pstdev(by_idx[i]) / m for i, m in zip(idxs, mean_g) if len(by_idx[i]) > 1]
    first, last = devfit.edge_median(mean_g, False), devfit.edge_median(mean_g, True)
    if rising and not last > 1.05 * first:
        raise ValueError(f"{path}: potentiation curve does not rise (start {first:.3g} S, end {last:.3g} S)")
    if not rising and not first > 1.05 * last:
        raise ValueError(f"{path}: depression curve does not fall (start {first:.3g} S, end {last:.3g} S)")
    return idxs, mean_g, (statistics.fmean(rel) if rel else None)


def analyse(pot_path, dep_path, v_read, t_read):
    warnings = []
    ip, gp, rel_p = load_curve(pot_path, True)
    x_p = [(i - ip[0]) / (ip[-1] - ip[0]) for i in ip]
    a_p, b_p, nu_p, err_p = devfit.fit_curve(x_p, gp)  # conductance at start, at end, curvature, relative error
    dep = None
    if dep_path:
        id_, gd, rel_d = load_curve(dep_path, False)
        x_d = [(i - id_[0]) / (id_[-1] - id_[0]) for i in id_]
        a_d, b_d, nu_d, err_d = devfit.fit_curve(x_d, gd)
        g_max, g_min = (b_p + a_d) / 2, (a_p + b_d) / 2
        mismatch = max(abs(b_p - a_d), abs(a_p - b_d)) / g_max
        if mismatch > 0.10:
            warnings.append(f"potentiation and depression end points differ by {100 * mismatch:.0f}% of g_max: "
                            "check that both sweeps cover the same window")
        dep = (id_, nu_d, err_d, rel_d)
    else:
        g_max, g_min, mismatch = b_p, a_p, None
        warnings.append("no depression file: nu_ltd and pulses_ltd are not measured")
    if not (g_min > 0 and g_max > g_min):
        raise ValueError(f"fitted conductance window is not valid (g_min {g_min:.3g} S, g_max {g_max:.3g} S): "
                         "check the files and the units")
    ratio = g_min / g_max
    if ratio >= 0.5:
        warnings.append(f"g_min is {100 * ratio:.0f}% of g_max: a very small dynamic range")
    out = {"v_read_V": v_read, "t_read_s": t_read, "g_max_S": g_max, "g_min_S": g_min, "gmin_ratio": ratio,
           "nu_ltp": nu_p, "rmse_ltp": err_p, "pulses_ltp": ip[-1] - ip[0], "nu_ltd": None, "rmse_ltd": None,
           "pulses_ltd": None, "window_mismatch": mismatch, "cycle_to_cycle_rel_std": rel_p}
    if dep:
        id_, nu_d, err_d, rel_d = dep
        out["nu_ltd"], out["rmse_ltd"], out["pulses_ltd"] = nu_d, err_d, id_[-1] - id_[0]
        if rel_p is not None and rel_d is not None:
            out["cycle_to_cycle_rel_std"] = (rel_p + rel_d) / 2
    for side in ("ltp", "ltd"):
        if out["rmse_" + side] is not None and out["rmse_" + side] > 0.05:
            warnings.append(f"{side} curve is poorly described by the exponential form "
                            f"(relative rmse {out['rmse_' + side]:.3f})")
    swings = [p for p in (out["pulses_ltp"], out["pulses_ltd"]) if p]
    out["n_states_suggested"] = int(min(swings)) + 1
    out["warnings"] = warnings
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("potentiation")
    ap.add_argument("--depression")
    ap.add_argument("--v-read", type=float, required=True)
    ap.add_argument("--t-read", type=float, required=True)
    ap.add_argument("--out", default="step1_out.json")
    a = ap.parse_args(argv)
    try:
        v = devfit.num(a.v_read, "--v-read")
        t = devfit.num(a.t_read, "--t-read")
        res = analyse(a.potentiation, a.depression, v, t)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"g_max = {res['g_max_S']:.4g} S, g_min = {res['g_min_S']:.4g} S (ratio {res['gmin_ratio']:.3f})")
    print(f"nu_ltp = {res['nu_ltp']:.2f} (rmse {res['rmse_ltp']:.3f}), pulses over full swing = {res['pulses_ltp']}")
    if res["nu_ltd"] is not None:
        print(f"nu_ltd = {res['nu_ltd']:.2f} (rmse {res['rmse_ltd']:.3f}), pulses over full swing = {res['pulses_ltd']}")
    print(f"suggested number of states: {res['n_states_suggested']}")
    for w in res["warnings"]:
        print("WARNING:", w)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
