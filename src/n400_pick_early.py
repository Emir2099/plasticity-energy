"""List the configurations to rerun with dense early checkpoints: those that n400_report.py picks (on validation accuracy) at any target.
python3 -I src/n400_pick_early.py RESULTS.jsonl DEVICE.json OUT.json [--targets 0.7,0.75,0.8,0.85]"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402
from n400_report import per_seed_totals  # noqa: E402
from n400_select import RID, _parse_variant  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("device")
    ap.add_argument("out")
    ap.add_argument("--targets", default="0.7,0.75,0.8,0.85")
    a = ap.parse_args(argv)
    dev = em.load_device(json.load(open(a.device)))
    runs = em.load_runs(a.results)
    picked = {}
    for rule in sorted({c[0] for c in runs}):
        for t in (float(x) for x in a.targets.split(",")):
            best = None
            for cfg, by in runs.items():
                if cfg[0] != rule:
                    continue
                v = per_seed_totals(by, t, dev, "acc_val")
                if any(x is None for x in v):
                    continue
                m = sum(v) / len(v)
                if best is None or m < best[0]:
                    best = (m, cfg)
            if best:
                picked[best[1]] = True
    rows = []
    for cfg in picked:
        ep, ratio, eh, var = (cfg[em.CONFIG_KEYS.index(k)] for k in ("ep", "em_ratio", "eh", "variant"))
        rows.append([RID[cfg[0]], ep, ratio, eh] + ([_parse_variant(var)] if var else []))
    json.dump(rows, open(a.out, "w"))
    print(f"{len(rows)} configurations -> {a.out}")


if __name__ == "__main__":
    main()
