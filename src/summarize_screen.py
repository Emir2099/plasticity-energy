"""Validation accuracy of every configuration of a one-seed screen (the Fashion-MNIST screen, results/fmnist/screen_<device>.jsonl).
python3 -I src/summarize_screen.py SCREEN.jsonl
One line per configuration: peak validation accuracy over the checkpoints and the accuracy at the last checkpoint. Standard library only."""
import collections
import json
import sys


def main(path):
    by = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        by[(r["rule"], r["ep"], r["em_ratio"], r["eh"], r.get("variant") or "")].append(r)
    print(f"{path}: {len(by)} configurations, seeds {sorted({r['seed'] for v in by.values() for r in v})}")
    print(f"{'rule':9}{'ep':>8}{'ratio':>7}{'eh':>10}  {'variant':8}{'samples':>8}{'val peak':>10}{'val last':>10}")
    for key in sorted(by, key=lambda k: (k[0], k[4], k[1], k[2], k[3])):
        v = sorted(by[key], key=lambda r: r["samples"])
        acc = [r["acc_val"] for r in v]
        rule, ep, ratio, eh, var = key
        print(f"{rule:9}{ep:>8g}{ratio:>7g}{eh:>10g}  {var:8}{v[-1]['samples']:>8}{100 * max(acc):>9.1f}%{100 * acc[-1]:>9.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
