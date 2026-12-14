"""Collect the three per-device reports of the fixed-eta_plus ablation (expected_outputs/gated_fixed_<device>.json) into gatefixed.json.
python3 -I analysis/parse_fixed.py [FOLDER]    default FOLDER = expected_outputs of this repository"""
import json, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "expected_outputs")
out = {dev: json.load(open(f"{d}/gated_fixed_{dev}.json")) for dev in ("HZO", "CMO-HfO2", "TiO2")}
json.dump(out, open("gatefixed.json", "w"), indent=1)
for dev, j in out.items():
    c = j["counts"]
    print(dev, "locked", c["ratio_locked"], "screened", c["ratio_free"])
