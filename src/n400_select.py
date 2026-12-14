"""Pick configurations from a one-seed screen using validation accuracy only.
python3 -I src/n400_select.py SCREEN.jsonl DEVICE.json OUT.json [--target 0.8] [--per-rule 3] [--per-rule-oja 1]
Per rule: configurations that reach the target on the validation curve rank by energy to reach it (cheapest first); the rest rank
by peak validation accuracy and come after them. Prints the ranking and writes the top ones as [[rule, ep, ratio, eh(, overrides)], ...]."""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402

RID = {"postwin": 1, "nearest": 2, "all2all": 3, "oja": 4, "vdsp": 5, "gated": 6}


def rank(screen, device, target):
    dev = em.load_device(json.load(open(device)))
    runs = em.load_runs(screen)
    cost = {r["config"]: r["total"] for r in em.evaluate(runs, dev, [target], 1, False, "acc_val")}
    out = defaultdict(list)
    for cfg, by_seed in runs.items():
        peak = max(max(x["acc_val"] for x in ser) for ser in by_seed.values())
        out[cfg[0]].append((0, cost[cfg], cfg, peak) if cfg in cost else (1, -peak, cfg, peak))
    for rule in out:
        out[rule].sort(key=lambda t: t[:2])
    return out


def _parse_variant(v):
    import re
    return {"P_" + k: float(x) for k, x in re.findall(r"P_([A-Z]+)(-?[0-9.]+(?:e[-+]?[0-9]+)?)", v)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("screen")
    ap.add_argument("device")
    ap.add_argument("out")
    ap.add_argument("--target", type=float, default=0.8)
    ap.add_argument("--per-rule", type=int, default=3)
    ap.add_argument("--per-rule-oja", type=int, default=1)
    a = ap.parse_args(argv)
    ranking = rank(a.screen, a.device, a.target)
    picks = []
    for rule in ("postwin", "nearest", "all2all", "oja"):
        take = a.per_rule_oja if rule == "oja" else a.per_rule
        print(f"{rule}: validation, target {int(a.target * 100)}%")
        for i, (reached, key, cfg, peak) in enumerate(ranking.get(rule, [])[:max(take, 5)]):
            ep, ratio, eh = (cfg[em.CONFIG_KEYS.index(k)] for k in ("ep", "em_ratio", "eh"))
            note = f"energy {em.fmt_energy(key)}" if reached == 0 else "target not reached"
            print(f"  {'*' if i < take else ' '} ep={ep} ratio={ratio} eh={eh} variant={cfg[em.CONFIG_KEYS.index('variant')]}  {note}, peak {100 * peak:.1f}%")
            if i < take:
                row = [RID[rule], ep, ratio, eh]
                var = cfg[em.CONFIG_KEYS.index("variant")]
                if var:
                    row.append(_parse_variant(var))
                picks.append(row)
    json.dump(picks, open(a.out, "w"))
    print(f"wrote {len(picks)} configurations to {a.out}")


if __name__ == "__main__":
    main()
