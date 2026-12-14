"""Mutation check: change one line at a time in a copy of this folder and require the tests to fail.
MNIST_DIR=/path/to/idx_gz python3 -I tests/mutation_check.py [mutant numbers]   # 99 mutants, number 0 is a control that changes nothing
Expected: the control survives, 95 of the 98 real mutants are killed, the 3 survivors (17, 18, 33) are equivalent code (see tests/README.md). Mutants 54 to 75 change the labelled rule 6, 76 to 83 its report (thermo_ref.py fields and gated_report.py), 84 to 92 the gate-counter invariants of check_device_results.py, 93 to 95 the seed-extension grid nf3: of sweep.py, 96 to 98 the baseline seed count of gated_report.py."""
import os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
MNIST = os.environ["MNIST_DIR"]  # folder with the four MNIST .gz files
M = [
 ("sim.py", "e = P[P_SFP] * m", "e = P[P_SFP] * m"),  # control: must survive
 ("sim.py", "e = P[P_SFP] * m", "e = P[P_SFD] * m"),
 ("sim.py", "e = P[P_SFD] * m", "e = P[P_SFP] * m"),
 ("sim.py", "wn = w + a * (1.0 - w) ** P[P_GP]", "wn = w + a"),
 ("sim.py", "wn = w - a * w ** P[P_GD]", "wn = w - a"),
 ("sim.py", "a = np.expm1(P[P_KP] * (e - 1.0))", "a = np.expm1(P[P_KD] * (e - 1.0))"),
 ("sim.py", "ctr[C_WAP] += g * m * m", "ctr[C_WAP] += g * m"),
 ("sim.py", "ctr[C_WAD] += g * m * m", "ctr[C_WAD] += g"),
 ("sim.py", "ctr[C_WSP] += g * m * m", "ctr[C_WSP] += g"),
 ("sim.py", "ctr[C_WSD] += g * m * m", "ctr[C_WSD] += g * m"),
 ("sim.py", "moved = 1 if ns != st else 0", "moved = 1"),
 ("sim.py", "kr = int(1.0 / (p[i] * psp) - tref + 0.5)", "kr = int(1.0 / (p[i] * psp) - tref)"),
 ("sim.py", "qtn[i] = np.exp((kr - 0.5) * lq)", "qtn[i] = np.exp(kr * lq)"),
 ("sim.py", "v = ((1.0 + qtn[i]) - 2.0 * np.exp((c - tref) * lq)) / (1.0 - qtn[i])", "v = ((1.0 + qtn[i]) - np.exp((c - tref) * lq)) / (1.0 - qtn[i])"),
 ("sim.py", "cnt[i] = int(np.random.random() * per[i])", "cnt[i] = 0"),
 ("sim.py", "if cnt[i] >= per[i]:", "if cnt[i] > per[i]:"),
 ("sim.py", "per[i] = kr + tref", "per[i] = kr"),
 ("sim.py", "                            if per[i] > 0:\n                                c = cnt[i]", "                            if per[i] > 1:\n                                c = cnt[i]"),
 ("sim.py", "use_tr = learn and rule >= R_NEAREST and rule <= R_OJA", "use_tr = learn and rule >= R_NEAREST"),
 ("exp.py", "if P[sim.P_ENC] != 1:", "if False:"),
 ("exp.py", "if device is None or device.get(\"analog\") is None:", "if device is None:"),
 ("exp.py", "P[sim.P_GP], P[sim.P_GD] = an[\"gamma_p\"], an[\"gamma_d\"]", "P[sim.P_GP], P[sim.P_GD] = an[\"gamma_d\"], an[\"gamma_p\"]"),
 ("exp.py", "r[nm] = float(ctr[k]) if \"g_sum\" in nm else int(ctr[k])", "r[nm] = float(ctr[k]) if \"_g_sum\" in nm else int(ctr[k])"),
 ("anchors.py", "\"k_p\": p[\"alpha_p\"] * p[\"th_p\"]", "\"k_p\": p[\"alpha_p\"] * p[\"th_d\"]"),
 ("anchors.py", "\"sf_d\": sf_d},\n", "\"sf_d\": sf},\n"),
 ("devtable.py", "not analog[k] > 0", "analog[k] < 0"),
 ("energy_model.py", "gs = rec.get(\"write_ag_sum_\" + side, rec[\"write_g_sum_\" + side])", "gs = rec[\"write_g_sum_\" + side]"),
 ("energy_model.py", "            if subthreshold:\n                gs +=", "            if not subthreshold:\n                gs +="),
 ("energy_model.py", "gs += rec.get(\"write_sub_g_sum_\" + side, 0.0)", "gs += rec.get(\"write_sub_g_sum_\" + side, 0.0) * 0.5"),
 ("energy_model.py", "rows = evaluate(runs, dev, targets, a.min_seeds, a.subthreshold, a.acc_field)", "rows = evaluate(runs, dev, targets, a.min_seeds, False, a.acc_field)"),
 ("check_device_results.py", "0.0 <= ag <= r[\"write_g_sum_\" + s] + 1e-6", "True"),
 ("check_device_results.py", "ok &= sub >= 0.0 and (sub == 0.0 or r[\"rule\"] == \"vdsp\")", "ok &= sub >= 0.0"),
 ("check_device_results.py", "n_cp = max(len(v) for v in by.values())", "n_cp = 12"),
 ("check_device_results.py", "complete = all(len(v) == n_cp and", "complete = all(len(v) <= n_cp and"),
 ("energy_model.py", "prev_samples, prev_acc = 0.0, CHANCE", "prev_samples, prev_acc = 0.0, 0.0"),
 ("energy_model.py", "acc = rec.get(field)", "acc = rec.get(\"acc\")"),
 ("exp.py", "return perm[:-HOLDOUT], perm[-HOLDOUT:]", "return perm, perm[-HOLDOUT:]"),
 ("exp.py", "Xv, yv = Xtr[hold[:n_val]], ytr[hold[:n_val]]", "Xv, yv = Xtr[hold[-n_val:]], ytr[hold[-n_val:]]"),
 ("sweep.py", "EARLY_CKPTS = [500, 1000, 1500,", "EARLY_CKPTS = [500, 1000,"),
 ("split_vdsp.py", "return \"hold\" if \"P_VBG\" in (r.get(\"variant\") or \"\") else \"paper\"", "return \"paper\""),
 ("energy_model.py", "rows = evaluate(runs, dev, targets, a.min_seeds, a.subthreshold, a.acc_field)", "rows = evaluate(runs, dev, targets, a.min_seeds, a.subthreshold)"),
 ("split_vdsp.py", "    if r[\"rule\"] != \"vdsp\":\n        return \"lif\"", "    if r[\"rule\"] == \"nothing\":\n        return \"lif\""),
 ("thermo_ref.py", "K_B = 1.380649e-23", "K_B = 1.38e-23"),
 ("thermo_ref.py", "return int(math.ceil(math.log2(n_states)))", "return int(math.floor(math.log2(n_states)))"),
 ("thermo_ref.py", "row[\"ref_\" + w] = (c[w] + m) * unit", "row[\"ref_\" + w] = c[w] * unit"),
 ("thermo_ref.py", "m = INPUTS * n", "m = n"),
 ("thermo_ref.py", "prev, prev_acc = cur, acc", "prev, prev_acc = cur, prev_acc"),
 ("thermo_ref.py", "prev_acc = em.CHANCE", "prev_acc = 0.0"),
 ("thermo_ref.py", "\"reads\": rec[\"int_events\"] * rec[\"N\"]", "\"reads\": rec[\"int_events\"]"),
 ("thermo_ref.py", "\"steps\": rec[\"steps_ltp\"] + rec[\"steps_ltd\"]", "\"steps\": rec[\"steps_ltp\"]"),
 ("thermo_ref.py", "v = nr.per_seed_totals(by, t, dev, select_field)", "v = nr.per_seed_totals(by, t, dev, report_field)"),
 ("thermo_ref.py", "WRITE_KEYS = (\"write_ltp\", \"write_ltd\", \"write_ops\")", "WRITE_KEYS = (\"write_ltp\", \"write_ltd\")"),
 ("thermo_ref.py", "if len(ok) != len(seeds):", "if len(ok) == 0:"),
 ("thermo_ref.py", "ap.add_argument(\"--delta\", type=float, default=0.5)", "ap.add_argument(\"--delta\", type=float, default=1e-3)"),
 ('sim.py', 'if best % 10 == lab:', 'if best % 10 != lab:'),
 ('sim.py', 'if P[P_GATE] >= 1.0 or np.random.random() < P[P_GATE]:', 'if P[P_GATE] >= 1.0 or np.random.random() > P[P_GATE]:'),
 ('sim.py', 'ctr[C_ERR] += 1\n                            ctr[C_GATE] += 1\n', 'ctr[C_ERR] += 1\n'),
 ('sim.py', '                                    _apply(S, lut, tr, i, best, -ep * w, npp, npd, ctr)\n                            if tgt >= 0:', '                                    _apply(S, lut, tr, i, best, -em * w, npp, npd, ctr)\n                            if tgt >= 0:'),
 ('sim.py', '                                if t - last_pre[i] <= tlt:\n                                    w = (lut[S[i, best]] - woff) * wsc\n                                    _apply(S, lut, tr, i, best, -ep', '                                if t - last_pre[i] > tlt:\n                                    w = (lut[S[i, best]] - woff) * wsc\n                                    _apply(S, lut, tr, i, best, -ep'),
 ('sim.py', 'if m > bm:', 'if m < bm:'),
 ('sim.py', 'bm = -1.0e300', 'bm = 1.0e300'),
 ('sim.py', 'j = lab\n                    while', 'j = 0\n                    while'),
 ('sim.py', 'm = V[j] - (vth0 + theta[j])\n                        if m > bm:', 'm = V[j]\n                        if m > bm:'),
 ('sim.py', 'if lab < 0 or lab > 9:', 'if lab < 0:'),
 ('sim.py', 'if lab < 0 or lab > 9:', 'if lab > 9:'),
 ('sim.py', '        theta[j] *= thdec\n    P[P_LABEL] = -1.0', '        theta[j] *= thdec\n    pass'),
 ('sim.py', 'P[P_LABEL] = float(y[s])', 'P[P_LABEL] = 0.0'),
 ('sim.py', 'ctr[C_GATE] += 1\n                                _postwin(S, lut, tr, best,', 'pass\n                                _postwin(S, lut, tr, best,'),
 ('sim.py', '_postwin(S, lut, tr, tgt,', '_postwin(S, lut, tr, best,'),
 ('sim.py', '_apply(S, lut, tr, i, j, -em * w, npp, npd, ctr)', '_apply(S, lut, tr, i, j, -ep * w, npp, npd, ctr)'),
 ('sim.py', '_apply(S, lut, tr, i, j, ep * (1.0 - w), npp, npd, ctr)', '_apply(S, lut, tr, i, j, em * (1.0 - w), npp, npd, ctr)'),
 ('sim.py', '        if t - last_pre[i] <= tlt:\n            _apply(S, lut, tr, i, j,', '        if t - last_pre[i] > tlt:\n            _apply(S, lut, tr, i, j,'),
 ('exp.py', 'if rule == sim.R_GATED:  # the labelled arm', 'if False:  # the labelled arm'),
 ('exp.py', 'gate_open=int(ctr[sim.C_GATE])', 'gate_open=int(ctr[sim.C_ERR])'),
 ('exp.py', 'err_events=int(ctr[sim.C_ERR])', 'err_events=int(ctr[sim.C_GATE])'),
 ('exp.py', 'p_gate=float(P[sim.P_GATE])', 'p_gate=1.0'),
 ('thermo_ref.py', 'row[k + "_se"] = mean_se([s[k] for s in ok])[1]', 'row[k + "_se"] = mean_se([s[k] for s in ok])[0]'),
 ('thermo_ref.py', '"samples": r["samples"], "M": m', '"samples": 0.0, "M": m'),
 ('gated_report.py', 'return a / b, 100.0 * math.hypot(a_se / 100.0, b_se / 100.0)', 'return a / b, 100.0 * (a_se / 100.0 + b_se / 100.0)'),
 ('gated_report.py', 'return abs(ratio - 1.0) > 2.0 * ratio * se_pct / 100.0', 'return abs(ratio - 1.0) > 1.0 * ratio * se_pct / 100.0'),
 ('gated_report.py', 'return r["e_total"] - r["e_write"]', 'return r["e_total"]'),
 ('gated_report.py', 'tr.report(runs, dev, targets, min_seeds, "acc_val", "acc", 300.0, 0.5, 0)', 'tr.report(runs, dev, targets, min_seeds, "acc", "acc", 300.0, 0.5, 0)'),
 ('gated_report.py', 'PG_ORDER = ("1", "0.3", "0.1", "0.03", "0")', 'PG_ORDER = ("1", "0.3", "0.1", "0.03")'),
 ('gated_report.py', 'if a <= 0.0 or b <= 0.0:', 'if a < 0.0 or b < 0.0:'),
 ('check_device_results.py', 'ok &= 0 <= e <= o <= s', 'ok &= e <= o <= s'),
 ('check_device_results.py', 'ok &= 0 <= e <= o <= s', 'ok &= 0 <= e <= o'),
 ('check_device_results.py', 'ok &= 0 <= e <= o <= s', 'ok &= 0 <= e <= s'),
 ('check_device_results.py', 'ok &= o == s if p >= 1.0 else True', 'ok &= o == s if p > 1.0 else True'),
 ('check_device_results.py', 'ok &= o == e if p <= 0.0 else True', 'ok &= o == e if p < 0.0 else True'),
 ('check_device_results.py', 'ok &= r["err_events"] >= prev["err_events"] and r["gate_open"] >= prev["gate_open"]', 'ok &= r["gate_open"] >= prev["gate_open"]'),
 ('check_device_results.py', 'ok &= r["err_events"] >= prev["err_events"] and r["gate_open"] >= prev["gate_open"]', 'ok &= r["err_events"] >= prev["err_events"]'),
 ('check_device_results.py', 'if r["rule"] == "gated":\n                    ok &=', 'if r["rule"] != "gated":\n                    ok &='),
 ('check_device_results.py', 'if r["rule"] == "gated":  # three-factor counters', 'if r["rule"] != "gated":  # three-factor counters'),
 ('sweep.py', '(26, 27, 28, 29, 30) if name.startswith("nf3:")', '(26, 27, 28, 29, 31) if name.startswith("nf3:")'),
 ('sweep.py', 'n400 = name.startswith(("nf2:", "nf3:"))', 'n400 = name.startswith(("nf2:",))'),
 ('sweep.py', 'if name.startswith("nf3:") else (21, 22, 23, 24, 25)', 'if name.startswith("nf2:") else (21, 22, 23, 24, 25)'),
 ('gated_report.py', 'base_seeds = a.min_seeds if a.baseline_min_seeds is None else a.baseline_min_seeds', 'base_seeds = a.min_seeds'),
 ('gated_report.py', 'base_seeds = a.min_seeds if a.baseline_min_seeds is None else a.baseline_min_seeds', 'base_seeds = a.baseline_min_seeds or 1'),
 ('gated_report.py', '"--baseline-min-seeds", type=int, default=None', '"--baseline-min-seeds", type=int, default=1'),
]
only = [int(x) for x in sys.argv[1:]]
res = []
for n, (f, old, new) in enumerate(M):
    if only and n not in only: continue
    d = tempfile.mkdtemp(prefix="mut_")
    for sub in ("src", "tests", "examples"):
        shutil.copytree(os.path.join(ROOT, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__", "mutation_check.py", "mutation_check.log"))
    f = os.path.join("src", f)
    t = open(os.path.join(d, f)).read()
    if t.count(old) != 1:
        res.append((n, "NOT-UNIQUE", f, old[:50], t.count(old))); shutil.rmtree(d); continue
    open(os.path.join(d, f), "w").write(t.replace(old, new))
    killed = False
    for p in ("test_thermo_ref.py", "test_gated.py", "test_gated_report.py", "test_sim.py", "test_energy_model.py", "test_device_tools.py"):
        r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", os.path.join(d, "tests"), "-p", p], capture_output=True, text=True, cwd=d, env={**os.environ, "MNIST_DIR": MNIST})
        if r.returncode != 0:
            killed = True; break
    res.append((n, "killed" if killed else "SURVIVED", f, old[:60]))
    print(res[-1], flush=True)
    shutil.rmtree(d)
print("SUMMARY", sum(1 for r in res if r[1] == "killed"), "killed of", len(res), [r for r in res if r[1] != "killed"])
