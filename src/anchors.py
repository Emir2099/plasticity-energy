"""Anchor devices built from PUBLISHED parameters, for use when no device has been measured.

Source of every device number: Table 1 of Garg et al., "Unsupervised local learning based on voltage-dependent synaptic
plasticity for resistive and ferroelectric synapses", Communications Materials 7, 19 (2026), doi:10.1038/s43246-025-01033-5
(arXiv:2510.25787; fits of TiO2, HZO and CMO-HfO2 devices). Table 1, Eqs. 1 to 5 and the text on the scaling factor were
checked against the published PDF on 6 Nov 2026 (the first version of this file used the arXiv page and read sf_pd wrongly).

Model (paper Eqs. 2 to 4), with magnitudes of the voltages:  dW = f(v) g(w),
    LTP: f = exp(alpha_p (|v| - theta_p)) - 1,  g = (1 - w)^gamma_p        LTD: f = exp(alpha_d (|v| - theta_d)) - 1,  g = w^gamma_d
    w = (g - g_min) / (g_max - g_min),  g_max = 1 / LRS,  g_min = 1 / HRS.

What the paper does NOT print, and what is assumed here (each is a choice of this script, not a published value):
  * The sign convention: Table 1 thresholds are positive and Eq. 3 is written for v < theta_p (LTP) and v > theta_d (LTD).
    Read here as magnitudes: an LTP pulse of negative polarity with |v| > theta_p, an LTD pulse with v > theta_d.
  * The programming amplitude. The paper sets it as V_prog = V_mem sf theta (Eq. 5), with V_mem the analog membrane
    potential, so the real amplitude varies between theta and sf theta from update to update. It names sf = 1.05 as its
    baseline and 1.2 as a high value. The depression scale is sf_d = sf * sf_pd, with sf_pd from Table 1 (1.057, 1.2, 1 for
    TiO2, HZO, CMO-HfO2; "the optimized ratio between depression and potentiation scaling factors"). Here every pulse has the
    maximum amplitude, |v| = sf * theta_p for LTP and sf_d * theta_d for LTD, so one pulse changes w by
    a = exp(alpha theta (s - 1)) - 1 at the empty end of the window (s = sf or sf_d). This is the upper end of the paper's
    amplitude range, so the steps here are larger than the paper's average step.
  * The nominal pulses per unit weight (how a requested weight change becomes a pulse count): calibrated at the middle of
    the window, npp = 1 / (a_p 0.5^gamma_p), npd = 1 / (a_d 0.5^gamma_d).
  * Pulse width 200 ns (the paper's "weight update pulse of 200 ns"), read pulse 0.1 V for 200 ns (sub-threshold, as the
    paper requires for non-destructive reading; the value itself is assumed).
  * Write energy is the Joule energy v^2 g t of the conductance before the pulse. For ionic or ferroelectric switching
    this is a lower bound on the real switching energy, so treat energy ratios as relative, not absolute.
Pulse and read counts at matched accuracy do not depend on the energy assumptions.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import devtable  # noqa: E402

GARG2025_TABLE1 = {
    "TiO2": dict(alpha_p=0.678, alpha_d=0.762, th_p=1.432, th_d=1.563, gamma_p=1.68, gamma_d=1.583, hrs=15e3, lrs=2e3, sf_pd=1.057),
    "HZO": dict(alpha_p=1.159, alpha_d=0.549, th_p=0.411, th_d=0.387, gamma_p=1.067, gamma_d=1.684, hrs=45e6, lrs=17e6, sf_pd=1.2),
    "CMO-HfO2": dict(alpha_p=0.96, alpha_d=1.27, th_p=0.8, th_d=0.85, gamma_p=1.017, gamma_d=0.5, hrs=4e3, lrs=1e3, sf_pd=1.0),
}
T_WRITE, V_READ, T_READ = 200e-9, 0.1, 200e-9  # assumed, see module docstring


def anchor(name, sf=1.05, sf_pd=None, offset_free=False):
    """sf_pd defaults to the Table 1 value of the device; sf_pd = 1 gives the same scale for LTP and LTD (an early version of
    this code used that for every device, which was wrong for TiO2 and HZO)."""
    if name not in GARG2025_TABLE1:
        raise ValueError(f"unknown anchor device {name!r}; choose from {sorted(GARG2025_TABLE1)}")
    if sf <= 1.0:
        raise ValueError("sf must be above 1: at sf = 1 the pulse sits exactly at the switching threshold and does nothing")
    p = GARG2025_TABLE1[name]
    sf_pd = p["sf_pd"] if sf_pd is None else float(sf_pd)
    sf_d = sf * sf_pd
    if sf_d <= 1.0:
        raise ValueError(f"sf * sf_pd = {sf_d:g} must be above 1: the depression pulse would sit at or below its threshold")
    g_max, g_min = 1.0 / p["lrs"], 1.0 / p["hrs"]
    a_p = math.expm1(p["alpha_p"] * p["th_p"] * (sf - 1.0))
    a_d = math.expm1(p["alpha_d"] * p["th_d"] * (sf_d - 1.0))
    npp = 1.0 / (a_p * 0.5 ** p["gamma_p"])
    npd = 1.0 / (a_d * 0.5 ** p["gamma_d"])
    tag = f"window_{name}_sf{sf:g}" + ("" if sf_pd == 1.0 else f"_pd{sf_pd:g}") + ("_nooff" if offset_free else "")
    dev = devtable.window_device(g_min / g_max, a_p, p["gamma_p"], a_d, p["gamma_d"], npp, npd, tag=tag,
                                 offset_free=offset_free,
                                 analog={"k_p": p["alpha_p"] * p["th_p"], "k_d": p["alpha_d"] * p["th_d"], "sf_p": sf, "sf_d": sf_d},
                                 extra={"name": name, "sf": sf, "sf_pd": sf_pd, "sf_d": sf_d,
                                        "source": "Garg et al., Commun. Mater. 7, 19 (2026), Table 1"})
    dev["phys"] = {"g_max_S": g_max, "g_min_S": g_min, "v_ltp_V": sf * p["th_p"], "v_ltd_V": sf_d * p["th_d"],
                   "t_write_s": T_WRITE, "v_read_V": V_READ, "t_read_s": T_READ}
    return dev


def device_json(dev):
    """Device file for energy_model.py: Joule write energy and read energy at the anchor's assumed pulse and read settings.
    Peripheral energies (spikes, rule evaluation, static power) are zero: only synaptic energy is modelled."""
    ph, m = dev["phys"], dev["meta"]
    side = lambda v: {"model": "conductance", "e_fixed_J": 0.0, "v_V": v, "t_s": ph["t_write_s"], "g_max_S": ph["g_max_S"]}
    return {"name": f"{m['name']} (Garg Table 1, sf={m['sf']:g}, sf_pd={m['sf_pd']:g}"
                    + ("; offset-free weights" if m.get("offset_free") else "") + "; Joule write energy, assumed 200 ns pulses)",
            "read": {"model": "conductance", "v_read_V": ph["v_read_V"], "t_read_s": ph["t_read_s"], "g_max_S": ph["g_max_S"]},
            "write": {"ltp": side(ph["v_ltp_V"]), "ltd": side(ph["v_ltd_V"]), "e_per_write_op_J": 0.0},
            "e_input_spike_J": 0.0, "e_output_spike_J": 0.0, "e_rule_eval_J": 0.0, "p_static_W": 0.0, "sample_time_s": 0.1,
            "table": {"kind": "window", "tag": dev["tag"], "gmin_ratio": m["gmin_ratio"], "pulses_ltp": dev["npp"],
                      "pulses_ltd": dev["npd"]}}


def resolve(spec):
    """'anchor:NAME[:sf[:sf_pd]]' gives an anchor device ('anchor-nooff:' for offset-free weights); anything else is the
    path of a step1_conductance.py output."""
    if spec.startswith("anchor:") or spec.startswith("anchor-nooff:"):
        parts = spec.split(":")
        if not 2 <= len(parts) <= 4:
            raise ValueError(f"bad anchor spec {spec!r}: use anchor:NAME[:sf[:sf_pd]]")
        return anchor(parts[1], float(parts[2]) if len(parts) > 2 else 1.05, float(parts[3]) if len(parts) > 3 else None,
                      offset_free=parts[0] == "anchor-nooff")
    return devtable.from_step1(spec)


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Write the device file of an anchor device built from published parameters.")
    ap.add_argument("name", choices=sorted(GARG2025_TABLE1))
    ap.add_argument("--sf", type=float, default=1.05, help="programming amplitude as a multiple of the threshold (default 1.05)")
    ap.add_argument("--sf-pd", type=float, default=None,
                    help="depression scale as a multiple of sf (default: the Table 1 value of the device)")
    ap.add_argument("--offset-free", action="store_true",
                    help="the network sees (g - g_min) / (g_max - g_min); energy still counts the full conductance")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        dev = anchor(a.name, a.sf, a.sf_pd, a.offset_free)
    except ValueError as e:
        print(f"error: {e}")
        return 2
    with open(a.out, "w") as fh:
        json.dump(device_json(dev), fh, indent=1)
    m, ph = dev["meta"], dev["phys"]
    print(f"{a.name}: g_min/g_max = {m['gmin_ratio']:.3f}, step at the empty end a_p = {m['a_p']:.4f}, a_d = {m['a_d']:.4f}, "
          f"nominal pulses per unit weight {dev['npp']:.0f} LTP / {dev['npd']:.0f} LTD, pulse {ph['v_ltp_V']:.2f} V / {ph['v_ltd_V']:.2f} V "
          f"for {ph['t_write_s'] * 1e9:.0f} ns, sf_d = sf x sf_pd = {m['sf_d']:.4g}")
    print(f"tag {dev['tag']}  (results simulated with this exact tag match this device file)")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
