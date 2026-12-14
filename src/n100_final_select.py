"""Choose the configurations for the five-seed N=100 phase from the one-seed validation screen (no test accuracy is used).
python3 -I src/n100_final_select.py DEVICE.json OUT.json SCREEN1.jsonl [SCREEN2.jsonl ...]
Per rule postwin, nearest, all2all: the 2 cheapest configurations to reach 70% validation accuracy, the 2 cheapest to reach 75%
(configurations that never reach it are not eligible), and the single most accurate one; duplicates removed. Oja: the most accurate.
The targets are 70 and 75% because 100 neurons reach 80% on no configuration of the earlier runs (the 400-neuron version uses 80 and 85%).
The screens may include network-threshold variants; those compete like any other configuration."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_model as em  # noqa: E402
from n400_select import RID, _parse_variant  # noqa: E402


def main(argv):
    device, out, screens = argv[0], argv[1], argv[2:]
    dev = em.load_device(json.load(open(device)))
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        for s in screens:
            fh.write(open(s).read())
    runs = em.load_runs(fh.name)
    os.unlink(fh.name)
    cost = {t: {r["config"]: r["total"] for r in em.evaluate(runs, dev, [t], 1, False, "acc_val")} for t in (0.7, 0.75)}
    info = {cfg: max(x["acc_val"] for x in ser[0:]) for cfg, by in runs.items() for ser in [list(by.values())[0]]}
    picks = []
    for rule in ("postwin", "nearest", "all2all", "oja"):
        cfgs = [c for c in runs if c[0] == rule]
        by_peak = sorted(cfgs, key=lambda c: -info[c])
        chosen = by_peak[:1]
        if rule != "oja":
            for t in (0.7, 0.75):
                chosen += sorted((c for c in cfgs if c in cost[t]), key=lambda c: cost[t][c])[:2]
        seen = []
        for c in chosen:
            if c not in seen:
                seen.append(c)
        for c in seen:
            ep, ratio, eh, var = (c[em.CONFIG_KEYS.index(k)] for k in ("ep", "em_ratio", "eh", "variant"))
            row = [RID[rule], ep, ratio, eh] + ([_parse_variant(var)] if var else [])
            picks.append(row)
            c70 = em.fmt_energy(cost[0.7][c]) if c in cost[0.7] else "-"
            c75 = em.fmt_energy(cost[0.75][c]) if c in cost[0.75] else "-"
            print(f"{rule:8s} ep={ep} ratio={ratio} eh={eh} variant={var}: 70% {c70}, 75% {c75}, peak {100 * info[c]:.1f}%")
    json.dump(picks, open(out, "w"))
    print(f"wrote {len(picks)} configurations to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
