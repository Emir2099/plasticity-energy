"""Device tables for the simulator: conductance of every state and the state reached by one LTP or LTD pulse.

A device is a dict with
    lut   float64[M]   normalised conductance of state s (g / g_max), from g_min_ratio to 1
    tr    int64[2, M]  tr[1, s] = state after one LTP pulse, tr[0, s] = state after one LTD pulse
    npp   float        nominal LTP pulses over a full swing (a weight change dw requests dw * npp pulses)
    npd   float        nominal LTD pulses over a full swing
    tag   str          short description written into every result record
    meta  dict         the numbers the table was built from

Three constructors:
    linear_device(n_states, gmin)           ideal device, one state per pulse (what the stored results use)
    curve_device(gmin, nu_p, nu_d, n_p, n_d) two exponential-saturation curves as measured by step1_conductance.py
    window_device(gmin, a_p, g_p, a_d, g_d, npp, npd)  state-window model of Garg et al. (see below)

Curve convention (same as devfit.shape and step1_conductance.py), with x the fraction of the full pulse swing:
    potentiation  g(x) = gmin + (1 - gmin) * shape(x, nu_ltp)           rises from gmin to 1
    depression    g(x) = 1    - (1 - gmin) * shape(x, nu_ltd)           falls from 1 to gmin
    shape(x, nu) = (1 - exp(-nu x)) / (1 - exp(-nu));   nu = 0 is linear.
One pulse moves the device along the curve of its direction by 1 / n pulses, starting from the point of that curve that
matches the present conductance. Potentiation and depression therefore do not retrace each other when the two curves
differ, which is how real devices behave. The state grid is `fine` points uniform in conductance; each pulse is rounded
to the nearest grid point, and a pulse that would not leave its grid point moves one point (a floor, relevant only in
the flat saturated end of a steep curve).
"""
import json

import numpy as np


def shape(x, nu):
    x = np.asarray(x, dtype=np.float64)
    if abs(nu) < 1e-6:
        return x
    return (1.0 - np.exp(-nu * x)) / (1.0 - np.exp(-nu))


def shape_inv(u, nu):
    """Inverse of shape on [0, 1]."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if abs(nu) < 1e-6:
        return u
    return -np.log1p(-u * (1.0 - np.exp(-nu))) / nu


def linear_device(n_states=32, gmin=0.02):
    if n_states < 2:
        raise ValueError("n_states must be at least 2")
    s = np.arange(n_states, dtype=np.int64)
    lut = gmin + (1.0 - gmin) * s / (n_states - 1)
    tr = np.stack([np.maximum(s - 1, 0), np.minimum(s + 1, n_states - 1)])
    return {"lut": lut, "tr": tr, "npp": float(n_states - 1), "npd": float(n_states - 1),
            "tag": f"linear{n_states}_g{gmin:g}",
            "meta": {"kind": "linear", "n_states": n_states, "gmin_ratio": gmin, "nu_ltp": 0.0, "nu_ltd": 0.0,
                     "pulses_ltp": n_states - 1, "pulses_ltd": n_states - 1}}


def curve_device(gmin, nu_p, nu_d, n_p, n_d, fine=8192):
    if not 0.0 < gmin < 1.0:
        raise ValueError(f"gmin_ratio must be in (0, 1), got {gmin}")
    if n_p < 2 or n_d < 2:
        raise ValueError("need at least 2 pulses over a full swing in each direction")
    if not 64 <= fine <= 30000:
        raise ValueError("fine must be between 64 and 30000 (states are stored as int16)")
    idx = np.arange(fine, dtype=np.int64)
    g = gmin + (1.0 - gmin) * idx / (fine - 1)
    span = 1.0 - gmin
    # potentiation: u = fraction of the window already climbed
    x = shape_inv((g - gmin) / span, nu_p)
    g_up = gmin + span * shape(np.minimum(x + 1.0 / n_p, 1.0), nu_p)
    # depression: v = fraction of the window already descended
    y = shape_inv((1.0 - g) / span, nu_d)
    g_dn = 1.0 - span * shape(np.minimum(y + 1.0 / n_d, 1.0), nu_d)
    up = np.rint((g_up - gmin) / span * (fine - 1)).astype(np.int64)
    dn = np.rint((g_dn - gmin) / span * (fine - 1)).astype(np.int64)
    up = np.where((up <= idx) & (idx < fine - 1), idx + 1, up)  # floor: always leave the grid point
    dn = np.where((dn >= idx) & (idx > 0), idx - 1, dn)
    up = np.clip(up, 0, fine - 1)
    dn = np.clip(dn, 0, fine - 1)
    tag = f"curve_g{gmin:.4f}_p{nu_p:.2f}x{n_p:g}_d{nu_d:.2f}x{n_d:g}"
    return {"lut": g, "tr": np.stack([dn, up]), "npp": float(n_p), "npd": float(n_d), "tag": tag,
            "meta": {"kind": "curve", "n_states": int(min(n_p, n_d)) + 1, "gmin_ratio": gmin, "nu_ltp": nu_p,
                     "nu_ltd": nu_d, "pulses_ltp": n_p, "pulses_ltd": n_d, "fine": fine}}


def window_device(gmin, a_p, gamma_p, a_d, gamma_d, npp, npd, fine=16384, tag=None, extra=None, offset_free=False,
                  analog=None):
    """Device with the state window of Garg et al. (arXiv:2510.25787, Eqs. 2 to 4), for one pulse of fixed amplitude:
        potentiation  w' = w + a_p (1 - w)^gamma_p        depression  w' = w - a_d w^gamma_d
    w = (g - g_min) / (g_max - g_min) is the normalised weight, a_p and a_d the step of a pulse at the empty end of the
    window (a = exp(alpha (|v| - theta)) - 1 in the paper's notation). The step shrinks towards the far end of the
    window: it vanishes at w = 1 for potentiation and at w = 0 for depression, and with gamma > 1 the device
    approaches that end only asymptotically. npp and npd are the nominal pulses per unit weight (a weight change dw is
    requested as dw * npp or dw * npd pulses): the calibration of the programming scheme, not a property of the curve.
    No one-point floor: a step smaller than half a grid point stalls, which is a device saturating just short of the
    window edge (about 1% of the window for gamma = 1.7).
    offset_free: the network sees w = (g - g_min) / (g_max - g_min) instead of g / g_max (a reference column or a differential
    pair cancels the g_min current). Read and write energy still count the full conductance; the reference is not priced.
    analog: optional dict k_p, k_d, sf_p, sf_d (step = exp(k (sf |v| - 1)) - 1 for a pulse of relative amplitude |v|) for the VDSP rule,
    which programs with an amplitude set by the pre neuron's membrane potential instead of a fixed pulse."""
    if not 0.0 < gmin < 1.0:
        raise ValueError(f"gmin_ratio must be in (0, 1), got {gmin}")
    if a_p <= 0 or a_d <= 0 or gamma_p <= 0 or gamma_d <= 0 or npp < 1 or npd < 1:
        raise ValueError("step sizes, window exponents and nominal pulse counts must be positive")
    if not 64 <= fine <= 30000:
        raise ValueError("fine must be between 64 and 30000 (states are stored as int16)")
    idx = np.arange(fine, dtype=np.int64)
    w = idx / (fine - 1)
    up = np.rint(np.clip(w + a_p * (1.0 - w) ** gamma_p, 0.0, 1.0) * (fine - 1)).astype(np.int64)
    dn = np.rint(np.clip(w - a_d * w ** gamma_d, 0.0, 1.0) * (fine - 1)).astype(np.int64)
    tag = tag or f"window_g{gmin:.4f}_p{a_p:.4f}^{gamma_p:g}_d{a_d:.4f}^{gamma_d:g}"
    meta = {"kind": "window", "n_states": int(min(npp, npd)) + 1, "gmin_ratio": gmin, "a_p": a_p, "a_d": a_d,
            "gamma_p": gamma_p, "gamma_d": gamma_d, "pulses_ltp": float(npp), "pulses_ltd": float(npd), "fine": fine}
    meta["offset_free"] = bool(offset_free)
    meta.update(extra or {})
    dev = {"lut": gmin + (1.0 - gmin) * w, "tr": np.stack([dn, up]), "npp": float(npp), "npd": float(npd),
           "tag": tag, "meta": meta}
    if offset_free:
        dev["woff"], dev["wscale"] = float(gmin), 1.0 / (1.0 - gmin)
    if analog is not None:
        need = ("k_p", "k_d", "sf_p", "sf_d")
        if any(k not in analog or not analog[k] > 0 for k in need):
            raise ValueError(f"analog needs positive {need}, got {analog}")
        dev["analog"] = {**{k: float(analog[k]) for k in need}, "gamma_p": float(gamma_p), "gamma_d": float(gamma_d)}
    return dev


def from_step1(src, fine=8192):
    """Build a device from the JSON written by step1_conductance.py (a path or an already loaded dict).
    Without a depression sweep the depression curve is taken equal to the potentiation curve."""
    d = json.load(open(src)) if isinstance(src, str) else dict(src)
    for k in ("gmin_ratio", "nu_ltp", "pulses_ltp"):
        if d.get(k) is None:
            raise ValueError(f"step1 file has no {k}")
    nu_d = d.get("nu_ltd")
    n_d = d.get("pulses_ltd")
    assumed = nu_d is None or n_d is None
    if assumed:
        nu_d, n_d = d["nu_ltp"], d["pulses_ltp"]
    dev = curve_device(float(d["gmin_ratio"]), float(d["nu_ltp"]), float(nu_d), float(d["pulses_ltp"]), float(n_d), fine)
    dev["meta"]["ltd_assumed_equal_to_ltp"] = assumed
    return dev


def trace_curve(dev, direction, pulses, start=None):
    """Conductance after each of `pulses` pulses of one direction ('ltp' or 'ltd'), from the lowest state for 'ltp'
    and the highest for 'ltd' unless `start` (a state index) is given. Returns an array of length pulses + 1."""
    row = 1 if direction == "ltp" else 0
    M = len(dev["lut"])
    s = (0 if direction == "ltp" else M - 1) if start is None else int(start)
    out = [dev["lut"][s]]
    for _ in range(int(pulses)):
        s = int(dev["tr"][row, s])
        out.append(dev["lut"][s])
    return np.array(out)
