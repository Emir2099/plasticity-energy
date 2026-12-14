"""Split a results file that mixes VDSP schemes and leaky-input baselines into one file per scheme, so that the report tools
(which pick the best configuration per rule) never compare across schemes.
python3 -I src/split_vdsp.py RESULTS.jsonl OUT_PREFIX   ->   OUT_PREFIX_paper.jsonl, OUT_PREFIX_hold.jsonl, OUT_PREFIX_lif.jsonl
paper: vdsp with silent inputs unprogrammed (P_VBG unset, the scheme as printed); hold: vdsp with P_VBG set (silent inputs held below threshold,
a diagnostic that is not in the paper); lif: every other rule on leaky integrate-and-fire inputs (the baseline)."""
import json
import sys


def scheme(r):
    if r["rule"] != "vdsp":
        return "lif"
    return "hold" if "P_VBG" in (r.get("variant") or "") else "paper"


def split(path, prefix):
    out = {k: [] for k in ("paper", "hold", "lif")}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            out[scheme(r)].append(line if line.endswith("\n") else line + "\n")
    for k, lines in out.items():
        if lines:
            with open(f"{prefix}_{k}.jsonl", "w") as fh:
                fh.writelines(lines)
    return {k: len(v) for k, v in out.items()}


if __name__ == "__main__":
    print(split(sys.argv[1], sys.argv[2]))
