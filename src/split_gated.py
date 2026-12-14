"""Split a results file of the labelled (gated) rule into one file per gate probability, so that the report tools (which pick the best
configuration per rule) compare gate levels only through their own matched-accuracy rows and never mix them.
python3 -I src/split_gated.py RESULTS.jsonl OUT_PREFIX   ->   OUT_PREFIX_pg<p>.jsonl for every gate probability p that occurs (1, 0.3, 0.1, 0.03, 0)
The gate probability is read from the record's own p_gate field (rule 6 records carry it); records of any other rule are refused."""
import json
import sys


def split(path, prefix):
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r["rule"] != "gated":
                raise SystemExit(f"{path}: record of rule {r['rule']!r}, only gated records can be split")
            out.setdefault(r["p_gate"], []).append(line if line.endswith("\n") else line + "\n")
    for p, lines in out.items():
        with open(f"{prefix}_pg{p:g}.jsonl", "w") as fh:
            fh.writelines(lines)
    return {p: len(v) for p, v in sorted(out.items())}


if __name__ == "__main__":
    print(split(sys.argv[1], sys.argv[2]))
