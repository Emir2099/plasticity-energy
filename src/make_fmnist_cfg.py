"""Writes results/fmnist/screen_cfg.json: the 22 configurations of the one-seed validation screen of the Fashion-MNIST run (run_fmnist.sh).

    python3 -I src/make_fmnist_cfg.py

The same list is screened on every device. It is a reduced version of the MNIST screens (grids n1 and n1b, 62 runs, 50,000 samples):
rule 1 (window): learning rate 0.005, 0.01, 0.02, 0.04 with depression ratio 0 and 0.5 at the base threshold 8, and 0.01, 0.02, 0.04 with ratio 0 at the
  threshold 16 (11 runs); rules 2 and 3 (nearest, all-to-all): the four rates with ratio 0 (8 runs); rule 4 (Oja): 0.000125, 0.00025, 0.0005 (3 runs).
Format of an entry: [rule, learning rate, depression ratio, Oja rate, {network overrides}], as in sweep.py grid 'ns2:'."""
import json
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "fmnist", "screen_cfg.json")
RATES = (0.005, 0.01, 0.02, 0.04)
cfg = []
for ep in RATES:
    for ratio in (0.0, 0.5):
        cfg.append([1, ep, ratio, 0.0])
for ep in RATES[1:]:
    cfg.append([1, ep, 0.0, 0.0, {"P_VTH": 16.0}])
for rule in (2, 3):
    for ep in RATES:
        cfg.append([rule, ep, 0.0, 0.0])
for eh in (0.000125, 0.00025, 0.0005):
    cfg.append([4, 0.0, 0.0, eh])
assert len(cfg) == 22
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(cfg, open(OUT, "w"))
print(f"{len(cfg)} configurations -> {OUT}")
