"""Read-energy sensitivity of the Fashion-MNIST comparison (same repricing as sens_read.py, no simulation): sens_fmnist.json"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sens_read as S
FB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
TG = [0.55, 0.60, 0.65, 0.68]
res = {}
for d in S.DEVS:
    res[d] = S.sweep_file(f"{FB}/results/fmnist/early_{d}.jsonl", f"{FB}/results/dev_{d}_sf1.05.json", S.RULES, TG)
json.dump({"ks": S.KS, "res": res}, open("sens_fmnist.json", "w"))
print("wrote sens_fmnist.json")
