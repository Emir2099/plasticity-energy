"""Five-seed N=400 report: configurations are chosen on VALIDATION accuracy, energy and accuracy are reported on the TEST images.
python3 -I src/n400_report.py RESULTS.jsonl DEVICE.json [--targets 0.7,0.75,0.8,0.85] [--min-seeds 5]
For each rule and target: the configuration with the lowest mean validation energy over seeds (every seed must reach the target
on validation), then the energy of that same configuration to reach the target on the test images (mean, standard error as a
percentage of the mean, number of seeds that reach it)."""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402


def per_seed_totals(by_seed, target, dev, field):
    out = []
    for ser in by_seed.values():
        r = em.reach(ser, target, dev, False, field)
        out.append(None if r is None else sum(r[k] for k in em.COMPONENTS))
    return out


def cfg_text(cfg):
    d = dict(zip(em.CONFIG_KEYS, cfg))
    s = f"{d['rule']} ep={d['ep']:g} ratio={d['em_ratio']:g}" if d["rule"] != "oja" else f"oja eh={d['eh']:g}"
    return s + (f" {d['variant']}" if d["variant"] else "")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("device")
    ap.add_argument("--targets", default="0.7,0.75,0.8,0.85")
    ap.add_argument("--min-seeds", type=int, default=5)
    a = ap.parse_args(argv)
    dev = em.load_device(json.load(open(a.device)))
    runs = em.load_runs(a.results)
    targets = [float(x) for x in a.targets.split(",")]
    rules = sorted({c[0] for c in runs})
    print(f"{dev['name']}: selection on validation accuracy, report on test accuracy; {len(runs)} configurations, seeds per configuration {sorted({len(v) for v in runs.values()})}")
    print(f"{'rule':9}{'target':>7}  {'val energy':>10}  {'test energy (se%)':>20}  {'seeds reach':>11}  configuration")
    rows = []
    for rule in rules:
        for t in targets:
            best = None
            for cfg, by in runs.items():
                if cfg[0] != rule or len(by) < a.min_seeds:
                    continue
                v = per_seed_totals(by, t, dev, "acc_val")
                if any(x is None for x in v):
                    continue
                m = sum(v) / len(v)
                if best is None or m < best[0]:
                    best = (m, cfg)
            if best is None:
                print(f"{rule:9}{int(round(t * 100)):>6}%  {'not reached':>10}")
                rows.append((rule, t, None, None, None, None, None))
                continue
            m, cfg = best
            tt = per_seed_totals(runs[cfg], t, dev, "acc")
            ok = [x for x in tt if x is not None]
            if len(ok) == len(tt):
                mean = sum(ok) / len(ok)
                se = 100 * st.stdev(ok) / (len(ok) ** 0.5) / mean if len(ok) > 1 else 0.0
                test_txt = f"{em.fmt_energy(mean)} (+-{se:.1f}%)"
            else:
                mean, se, test_txt = None, None, "not reached"
            print(f"{rule:9}{int(round(t * 100)):>6}%  {em.fmt_energy(m):>10}  {test_txt:>20}  {len(ok)}/{len(tt):<9}  {cfg_text(cfg)}")
            rows.append((rule, t, m, mean, se, len(ok), cfg_text(cfg)))
    print()
    print("Accuracy of every configuration, mean over seeds: peak of the seed-mean curve, validation then test, and test at the last checkpoint")
    print(f"{'configuration':44}{'seeds':>6}{'val peak':>10}{'test peak':>10}{'test final':>11}{'test se':>8}")
    for rule in rules:
        for cfg in sorted((c for c in runs if c[0] == rule), key=lambda c: -max(
                st.mean(s[i]["acc"] for s in runs[c].values()) for i in range(len(next(iter(runs[c].values())))))):
            by = list(runs[cfg].values())
            n = min(len(s) for s in by)
            tv = [st.mean(s[i]["acc_val"] for s in by) for i in range(n)]
            tt = [st.mean(s[i]["acc"] for s in by) for i in range(n)]
            fin = [s[n - 1]["acc"] for s in by]
            se = st.stdev(fin) / len(fin) ** 0.5 if len(fin) > 1 else 0.0
            print(f"{cfg_text(cfg):44}{len(by):>6}{100 * max(tv):>9.1f}%{100 * max(tt):>9.1f}%{100 * tt[-1]:>10.1f}%{100 * se:>7.1f}")
    return rows


if __name__ == "__main__":
    main()
