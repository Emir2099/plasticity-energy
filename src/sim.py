"""Pilot simulator: WTA spiking network on MNIST with finite-state synapses.

One network, local plasticity rules that differ only in how a weight change is
computed. Every weight change is turned into device pulses by stochastic rounding, and
pulses / state changes are counted per rule. Rules 1 to 5 use no labels during training; rule 6 is the labelled arm.

Rules (rule ids):
  1 postwin   post-triggered window STDP (Querlioz style): at a post spike, synapses whose
              pre neuron fired within tlt steps are potentiated, all others depressed.
  2 nearest   trace STDP, nearest-spike traces (trace reset to 1 at each spike).
  3 all2all   trace STDP, all-to-all traces (trace += 1 at each spike).
  4 oja       rate Hebbian with Oja normalisation, evaluated every time step.
  5 vdsp      voltage-dependent synaptic plasticity with the analog programming of Garg et al. (Commun. Mater. 7, 19):
              at each post spike every pre neuron applies one pulse whose amplitude is its own membrane potential,
              V_prog = V_mem * sf * theta (their Eq. 5). A pre neuron below its reset-side threshold (V_mem < 0) potentiates,
              one above rest (V_mem > 0) depresses, and a pulse changes the state only if sf |V_mem| > 1. The step is
              exp(k (sf |V_mem| - 1)) - 1 with k = alpha theta, applied through the window of Eqs. 2 to 4. Needs input
              neurons with a membrane potential (P_ENC = 1) and a window device from anchors.py. Silent inputs (zero pixels) are not
              programmed unless P_VBG > 0 gives them a resting potential, in which case they receive a pulse like any other input
              (an exploratory variant: the paper's bias of 0.5 is below the switching threshold for sf < 2).
  6 gated     three-factor gated postwin (labelled arm, train with train_chunk_lab). Output neuron j has the fixed class j mod 10.
              The third factor is the class label of the training sample. When the winner's class is right, the rule-1 update runs only
              if the gate opens (probability P_GATE, 1 = never gated). When it is wrong the gate always opens: the winner loses ep w on
              every input that spiked inside the window, and the neuron of the right class that was closest to threshold gets the rule-1
              update as if it had fired. Counters 16 and 17 log wrong-class output spikes and gate openings.

Input encoding P_ENC: 0 (default) Poisson spikes, one draw per step and pixel. 1 leaky integrate-and-fire neurons driven by a
constant current set by the pixel value (Garg et al., Eq. 6): reset to -1 (held for P_TREF steps), rest 0, threshold 1,
time constant P_TAUIN steps, random phase at the start of a sample, and the same mean rate as the Poisson encoding.

Counters (float64 array, integer-valued except slots 9 to 11):
  0 input spikes, 1 output spikes, 2 pulses LTP, 3 pulses LTD, 4 state steps LTP,
  5 state steps LTD, 6 rule evaluations (requested weight change not exactly zero),
  7 write operations (updates with >= 1 pulse),
  8 integrated input events (input spikes not gated by inhibition; each reads N synapses),
  9 sum of normalised conductance over all synapses read (read energy ~ V^2 t sum(G)),
  10 / 11 sum of normalised conductance of the device at each LTP / LTD pulse (state before the pulse)

Device model: every synapse holds an integer state s. lut[s] is its normalised conductance and tr[1, s] / tr[0, s]
is the state after one LTP / LTD pulse (see devtable.py). The linear device is tr[1, s] = min(s + 1, n - 1) and
tr[0, s] = max(s - 1, 0). A weight change dw is turned into pulses with P_NPP (LTP) or P_NPD (LTD) pulses per unit
of weight, which is the nominal number of pulses of a full swing. "Steps" count pulses that changed the state.
"""
import gzip
import os

import numba as nb
import numpy as np

C_IN, C_OUT, C_PLTP, C_PLTD, C_SLTP, C_SLTD, C_EVAL, C_OPS, C_RD, C_RDG, C_WGP, C_WGD = range(12)
C_WAP, C_WAD, C_WSP, C_WSD = 12, 13, 14, 15  # amplitude-weighted sum of g of switching pulses (LTP, LTD); same for sub-threshold pulses
C_ERR, C_GATE = 16, 17  # gated rule only: output spikes of a wrong-class neuron; output spikes at which the gate let a write through
NCTR = 18
(P_T, P_DECAY, P_VTH, P_TINH, P_THP, P_EP, P_EM, P_TXP, P_TYP, P_TLT, P_PSP, P_EH,
 P_THDEC, P_NPP, P_NPD, P_WOFF, P_WSC, P_ENC, P_TAUIN, P_TREF, P_KP, P_KD, P_SFP, P_SFD, P_GP, P_GD, P_VBG,
 P_LABEL, P_GATE) = range(29)
NPAR = 29
R_POSTWIN, R_NEAREST, R_ALL2ALL, R_OJA, R_VDSP, R_GATED = 1, 2, 3, 4, 5, 6
RULE_NAMES = {R_POSTWIN: "postwin", R_NEAREST: "nearest", R_ALL2ALL: "all2all", R_OJA: "oja", R_VDSP: "vdsp", R_GATED: "gated"}


def load_mnist(d):
    def img(f):
        with gzip.open(os.path.join(d, f), "rb") as fh:
            a = np.frombuffer(fh.read(), np.uint8, offset=16)
        return (a.reshape(-1, 784).astype(np.float64)) / 255.0

    def lab(f):
        with gzip.open(os.path.join(d, f), "rb") as fh:
            return np.frombuffer(fh.read(), np.uint8, offset=8).astype(np.int64)

    return (img("train-images-idx3-ubyte.gz"), lab("train-labels-idx1-ubyte.gz"),
            img("t10k-images-idx3-ubyte.gz"), lab("t10k-labels-idx1-ubyte.gz"))


def default_params(**kw):
    P = np.zeros(NPAR)
    P[P_T] = 100          # ms per sample (1 ms steps)
    P[P_DECAY] = 0.9      # membrane decay per step
    P[P_VTH] = 12.0       # base threshold
    P[P_TINH] = 5         # global inhibition steps after a spike
    P[P_THP] = 0.4        # threshold increase per spike (homeostasis)
    P[P_EP] = 0.12        # LTP learning rate (weight units)
    P[P_EM] = 0.06        # LTD learning rate
    P[P_TXP] = 10.0       # pre trace time constant (steps)
    P[P_TYP] = 20.0       # post trace time constant (steps)
    P[P_TLT] = 15         # LTP window for postwin (steps)
    P[P_PSP] = 63.75e-3   # spike probability per step per unit intensity (63.75 Hz max)
    P[P_EH] = 0.01        # Oja rate (weight units per step)
    P[P_THDEC] = 1.0 - 1.0 / 3000.0  # per-sample multiplicative theta decay
    P[P_NPP] = 31.0       # pulses per unit weight for LTP (nominal full swing); 32-state linear device
    P[P_NPD] = 31.0       # same for LTD
    P[P_WSC] = 1.0        # network weight = (lut - P_WOFF) * P_WSC; the default is the lut itself (offset kept)
    P[P_ENC] = 0          # 0 Poisson inputs, 1 leaky integrate-and-fire inputs
    P[P_TAUIN] = 30.0     # input membrane time constant (steps), Garg et al. Table 1
    P[P_TREF] = 5         # input refractory period (steps), held at the reset potential
    P[P_VBG] = 0.0        # vdsp only: potential of a silent (zero-pixel) input; 0 leaves silent inputs unprogrammed
    P[P_LABEL] = -1.0     # gated only: class label of the sample being trained on, set by train_chunk_lab (-1 = none)
    P[P_GATE] = 1.0       # gated only: probability that a write goes through when the winner's class is right (1 = never gated)
    names = {k: v for k, v in globals().items() if k.startswith("P_") and isinstance(v, int)}
    for k, v in kw.items():
        P[names[k]] = v
    return P


def make_lut(n_states, kind="linear", gmin=0.02, nu=3.5):
    """Weight value of each device state."""
    s = np.arange(n_states, dtype=np.float64)
    if kind == "linear":
        return gmin + (1.0 - gmin) * s / (n_states - 1)
    if kind == "nonlinear":  # exponential saturation, shape as in Kim et al. 2021
        x = s / (n_states - 1)
        g = (1.0 - np.exp(-nu * x)) / (1.0 - np.exp(-nu))
        return gmin + (1.0 - gmin) * g
    raise ValueError(kind)


def linear_transitions(n_states):
    """Transition table of an ideal linear device: one state per pulse, clipped at both ends."""
    s = np.arange(n_states, dtype=np.int64)
    return np.stack([np.maximum(s - 1, 0), np.minimum(s + 1, n_states - 1)])


@nb.njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@nb.njit(cache=True)
def _apply(S, lut, tr, i, j, dw, npp, npd, ctr):
    if dw >= 0:
        a = dw * npp
        sgn = 1
    else:
        a = -dw * npd
        sgn = -1
    if a == 0.0:
        return
    ctr[C_EVAL] += 1
    k = int(a)
    if np.random.random() < a - k:
        k += 1
    if k == 0:
        return
    ctr[C_OPS] += 1
    row = 1 if sgn > 0 else 0
    st = int(S[i, j])
    g = 0.0
    moved = 0
    for q in range(k):
        g += lut[st]
        nxt = tr[row, st]
        if nxt != st:
            moved += 1
        st = nxt
    S[i, j] = st
    if sgn > 0:
        ctr[C_PLTP] += k
        ctr[C_SLTP] += moved
        ctr[C_WGP] += g
        ctr[C_WAP] += g
    else:
        ctr[C_PLTD] += k
        ctr[C_SLTD] += moved
        ctr[C_WGD] += g
        ctr[C_WAD] += g


@nb.njit(cache=True)
def _apply_analog(S, lut, i, j, v, P, ctr):
    """One VDSP pulse from the pre neuron's membrane potential v (-1 to 1). Amplitude |v| sf theta; below the switching
    threshold (sf |v| <= 1) the pulse leaves the state alone but still dissipates v^2 g t, logged in C_WSP / C_WSD
    (relative to the full-amplitude pulse of that polarity). Above it the state moves through the window:
    w' = w + a (1 - w)^gamma_p (v < 0) or w - a w^gamma_d (v > 0), a = exp(k (sf |v| - 1)) - 1."""
    fine = lut.shape[0]
    st = int(S[i, j])
    g = lut[st]
    if v < 0.0:
        m = -v
        e = P[P_SFP] * m
        if e <= 1.0:
            ctr[C_WSP] += g * m * m
            return
        w = st / (fine - 1.0)
        a = np.expm1(P[P_KP] * (e - 1.0))
        wn = w + a * (1.0 - w) ** P[P_GP]
        row = 1
    else:
        m = v
        e = P[P_SFD] * m
        if e <= 1.0:
            ctr[C_WSD] += g * m * m
            return
        w = st / (fine - 1.0)
        a = np.expm1(P[P_KD] * (e - 1.0))
        wn = w - a * w ** P[P_GD]
        row = 0
    if wn < 0.0:
        wn = 0.0
    if wn > 1.0:
        wn = 1.0
    ns = int(np.rint(wn * (fine - 1.0)))
    ctr[C_EVAL] += 1
    ctr[C_OPS] += 1
    moved = 1 if ns != st else 0
    S[i, j] = ns
    if row == 1:
        ctr[C_PLTP] += 1
        ctr[C_SLTP] += moved
        ctr[C_WGP] += g
        ctr[C_WAP] += g * m * m
    else:
        ctr[C_PLTD] += 1
        ctr[C_SLTD] += moved
        ctr[C_WGD] += g
        ctr[C_WAD] += g * m * m


@nb.njit(cache=True)
def _postwin(S, lut, tr, j, t, last_pre, tlt, ep, em, woff, wsc, npp, npd, ctr):
    """The post-triggered window update of rule 1 for output neuron j at step t (same arithmetic as the inline version)."""
    for i in range(S.shape[0]):
        w = (lut[S[i, j]] - woff) * wsc
        if t - last_pre[i] <= tlt:
            _apply(S, lut, tr, i, j, ep * (1.0 - w), npp, npd, ctr)
        else:
            _apply(S, lut, tr, i, j, -em * w, npp, npd, ctr)


@nb.njit(cache=True)
def run_sample(p, S, lut, tr, theta, spk, rule, learn, P, ctr, x_pre, y_post, last_pre, active):
    n_in = S.shape[0]
    N = S.shape[1]
    npp = P[P_NPP]
    npd = P[P_NPD]
    woff = P[P_WOFF]
    wsc = P[P_WSC]
    T = int(P[P_T])
    decay = P[P_DECAY]
    vth0 = P[P_VTH]
    t_inh = int(P[P_TINH])
    thp = P[P_THP]
    ep = P[P_EP]
    em = P[P_EM]
    tlt = int(P[P_TLT])
    psp = P[P_PSP]
    eh = P[P_EH]
    dxp = np.exp(-1.0 / P[P_TXP])
    dyp = np.exp(-1.0 / P[P_TYP])
    enc = int(P[P_ENC])
    tref = int(P[P_TREF])
    vbg = P[P_VBG]
    cnt = np.zeros(n_in, np.int64)   # leaky integrate-and-fire inputs: steps since the last spike (cycle position)
    per = np.zeros(n_in, np.int64)   # cycle length in steps (refractory + rise); 0 for a silent pixel
    qtn = np.zeros(n_in)             # q^(rise - 1/2): fixes the drive so that the potential reaches threshold at the end of the rise
    lq = 0.0
    if enc == 1:
        lq = np.log(1.0 - 1.0 / P[P_TAUIN])
        for i in range(n_in):
            if p[i] > 0.0:
                kr = int(1.0 / (p[i] * psp) - tref + 0.5)
                if kr < 1:
                    kr = 1
                per[i] = kr + tref
                qtn[i] = np.exp((kr - 0.5) * lq)
                cnt[i] = int(np.random.random() * per[i])
    V = np.zeros(N)
    inh = 0
    for i in range(n_in):
        x_pre[i] = 0.0
        last_pre[i] = -1000000
    for j in range(N):
        y_post[j] = 0.0
        spk[j] = 0
    for t in range(T):
        use_tr = learn and rule >= R_NEAREST and rule <= R_OJA
        if use_tr:
            for i in range(n_in):
                x_pre[i] *= dxp
            for j in range(N):
                y_post[j] *= dyp
        # input spikes
        na = 0
        if enc == 1:
            for i in range(n_in):
                if per[i] > 0:
                    cnt[i] += 1
                    if cnt[i] >= per[i]:
                        cnt[i] = 0
                        active[na] = i
                        na += 1
        else:
            for i in range(n_in):
                if p[i] > 0.0 and np.random.random() < p[i] * psp:
                    active[na] = i
                    na += 1
        ctr[C_IN] += na
        # pre-spike side effects (LTD for trace rules)
        if learn:
            for a in range(na):
                i = active[a]
                last_pre[i] = t
                if rule == R_NEAREST or rule == R_ALL2ALL:
                    for j in range(N):
                        yj = y_post[j]
                        if yj > 1e-3:
                            w = (lut[S[i, j]] - woff) * wsc
                            _apply(S, lut, tr, i, j, -em * w * yj, npp, npd, ctr)
                if rule >= R_NEAREST and rule <= R_OJA:
                    if rule == R_NEAREST:
                        x_pre[i] = 1.0
                    else:
                        x_pre[i] += 1.0
        # integrate
        if inh > 0:
            inh -= 1
        else:
            for j in range(N):
                V[j] *= decay
            ctr[C_RD] += na
            rg = 0.0
            for a in range(na):
                i = active[a]
                for j in range(N):
                    wr = lut[S[i, j]]
                    V[j] += (wr - woff) * wsc
                    rg += wr
            ctr[C_RDG] += rg
            best = -1
            bestm = 0.0
            for j in range(N):
                m = V[j] - (vth0 + theta[j])
                if m >= 0.0 and (best < 0 or m > bestm):
                    best = j
                    bestm = m
            if best >= 0:
                spk[best] += 1
                ctr[C_OUT] += 1
                tgt = -1
                lab = int(P[P_LABEL])
                if learn and rule == R_GATED:
                    if lab < 0 or lab > 9:
                        raise ValueError("the gated rule needs a class label 0 to 9 for every training sample (use train_chunk_lab)")
                    # the third factor: the neuron of the sample's class (neuron j has class j mod 10) that was closest to threshold
                    bm = -1.0e300
                    j = lab
                    while j < N:
                        m = V[j] - (vth0 + theta[j])
                        if m > bm:
                            bm = m
                            tgt = j
                        j += 10
                for j in range(N):
                    V[j] = 0.0
                inh = t_inh
                if learn:
                    theta[best] += thp
                    if rule == R_POSTWIN:
                        for i in range(n_in):
                            w = (lut[S[i, best]] - woff) * wsc
                            if t - last_pre[i] <= tlt:
                                _apply(S, lut, tr, i, best, ep * (1.0 - w), npp, npd, ctr)
                            else:
                                _apply(S, lut, tr, i, best, -em * w, npp, npd, ctr)
                    elif rule == R_NEAREST or rule == R_ALL2ALL:
                        for i in range(n_in):
                            xi = x_pre[i]
                            if xi > 1e-3:
                                w = (lut[S[i, best]] - woff) * wsc
                                dw = ep * (1.0 - w) * xi
                                if dw > 1.0:
                                    dw = 1.0
                                _apply(S, lut, tr, i, best, dw, npp, npd, ctr)
                        if rule == R_NEAREST:
                            y_post[best] = 1.0
                        else:
                            y_post[best] += 1.0
                    elif rule == R_GATED:
                        if best % 10 == lab:
                            # right class: the usual post-triggered update, but only if the gate opens (always when P_GATE >= 1)
                            if P[P_GATE] >= 1.0 or np.random.random() < P[P_GATE]:
                                ctr[C_GATE] += 1
                                _postwin(S, lut, tr, best, t, last_pre, tlt, ep, em, woff, wsc, npp, npd, ctr)
                        else:
                            # wrong class: the gate always opens. The winner unlearns the inputs that drove it (those inside the
                            # window lose ep w), and the neuron of the right class that was closest to threshold is potentiated as if it had fired.
                            ctr[C_ERR] += 1
                            ctr[C_GATE] += 1
                            for i in range(n_in):
                                if t - last_pre[i] <= tlt:
                                    w = (lut[S[i, best]] - woff) * wsc
                                    _apply(S, lut, tr, i, best, -ep * w, npp, npd, ctr)
                            if tgt >= 0:
                                _postwin(S, lut, tr, tgt, t, last_pre, tlt, ep, em, woff, wsc, npp, npd, ctr)
                    elif rule == R_VDSP:
                        for i in range(n_in):
                            if per[i] > 0:
                                c = cnt[i]
                                if c <= tref:
                                    v = -1.0
                                else:
                                    v = ((1.0 + qtn[i]) - 2.0 * np.exp((c - tref) * lq)) / (1.0 - qtn[i])
                                _apply_analog(S, lut, i, best, v, P, ctr)
                            elif vbg > 0.0:
                                _apply_analog(S, lut, i, best, vbg, P, ctr)
                    else:  # oja traces
                        y_post[best] += 1.0
        # rate Hebbian with Oja, every step
        if learn and rule == R_OJA:
            for j in range(N):
                yj = y_post[j]
                if yj > 1e-3:
                    if yj > 1.0:
                        yj = 1.0
                    for i in range(n_in):
                        xi = x_pre[i]
                        if xi > 1e-3:
                            if xi > 1.0:
                                xi = 1.0
                            w = (lut[S[i, j]] - woff) * wsc
                            _apply(S, lut, tr, i, j, eh * (xi * yj - yj * yj * w), npp, npd, ctr)


@nb.njit(cache=True)
def train_chunk(X, S, lut, tr, theta, P, rule, ctr):
    n = X.shape[0]
    n_in, N = S.shape
    spk = np.zeros(N, np.int64)
    x_pre = np.zeros(n_in)
    y_post = np.zeros(N)
    last_pre = np.zeros(n_in, np.int64)
    active = np.zeros(n_in, np.int64)
    thdec = P[P_THDEC]
    for s in range(n):
        run_sample(X[s], S, lut, tr, theta, spk, rule, True, P, ctr, x_pre, y_post, last_pre, active)
        for j in range(N):
            theta[j] *= thdec


@nb.njit(cache=True)
def train_chunk_lab(X, y, S, lut, tr, theta, P, rule, ctr):
    """train_chunk for the labelled (gated) arm: the class label of each sample is handed to the rule through P[P_LABEL]."""
    n = X.shape[0]
    n_in, N = S.shape
    spk = np.zeros(N, np.int64)
    x_pre = np.zeros(n_in)
    y_post = np.zeros(N)
    last_pre = np.zeros(n_in, np.int64)
    active = np.zeros(n_in, np.int64)
    thdec = P[P_THDEC]
    for s in range(n):
        P[P_LABEL] = float(y[s])
        run_sample(X[s], S, lut, tr, theta, spk, rule, True, P, ctr, x_pre, y_post, last_pre, active)
        for j in range(N):
            theta[j] *= thdec
    P[P_LABEL] = -1.0


@nb.njit(cache=True)
def collect(X, S, lut, tr, theta, P, rule, out):
    n = X.shape[0]
    n_in, N = S.shape
    spk = np.zeros(N, np.int64)
    x_pre = np.zeros(n_in)
    y_post = np.zeros(N)
    last_pre = np.zeros(n_in, np.int64)
    active = np.zeros(n_in, np.int64)
    ctr = np.zeros(NCTR, np.float64)
    for s in range(n):
        run_sample(X[s], S, lut, tr, theta, spk, rule, False, P, ctr, x_pre, y_post, last_pre, active)
        for j in range(N):
            out[s, j] = spk[j]


def evaluate_multi(S, lut, tr, theta, P, rule, Xlab, ylab, sets):
    """Label the neurons once on (Xlab, ylab), then score every (X, y) in `sets`. Returns ([(acc, spikes, silent), ...], label histogram).
    The label pass and the set passes run in the order of `evaluate`, so for one set the result equals evaluate's."""
    N = S.shape[1]
    rl = np.zeros((len(Xlab), N), np.int64)
    collect(Xlab, S, lut, tr, theta, P, rule, rl)
    resp = np.zeros((10, N))
    for c in range(10):
        m = ylab == c
        if m.any():
            resp[c] = rl[m].mean(0)
    label = resp.argmax(0)
    out = []
    for X, y in sets:
        rt = np.zeros((len(X), N), np.int64)
        collect(X, S, lut, tr, theta, P, rule, rt)
        score = np.zeros((len(X), 10))
        for c in range(10):
            idx = np.where(label == c)[0]
            if len(idx):
                score[:, c] = rt[:, idx].sum(1) / len(idx)
        silent = rt.sum(1) == 0
        pred = score.argmax(1)
        out.append((float(np.mean((pred == y) & ~silent)), float(rt.sum(1).mean()), float(silent.mean())))
    return out, np.bincount(label, minlength=10)


def evaluate(S, lut, tr, theta, P, rule, Xlab, ylab, Xte, yte):
    N = S.shape[1]
    rl = np.zeros((len(Xlab), N), np.int64)
    collect(Xlab, S, lut, tr, theta, P, rule, rl)
    resp = np.zeros((10, N))
    for c in range(10):
        m = ylab == c
        if m.any():
            resp[c] = rl[m].mean(0)
    label = resp.argmax(0)
    rt = np.zeros((len(Xte), N), np.int64)
    collect(Xte, S, lut, tr, theta, P, rule, rt)
    score = np.zeros((len(Xte), 10))
    for c in range(10):
        idx = np.where(label == c)[0]
        if len(idx):
            score[:, c] = rt[:, idx].sum(1) / len(idx)
    silent = rt.sum(1) == 0
    pred = score.argmax(1)
    acc = float(np.mean((pred == yte) & ~silent))
    return acc, float(rt.sum(1).mean()), float(silent.mean()), np.bincount(label, minlength=10)
