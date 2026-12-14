"""Rate-locked reruns of the gated arm (fixed-eta_plus ablation), N=400, seeds 21 to 30.

    python3 pipelines/run_fixed_rate.py MNIST_DIR [--workers 2] [--deadline-seconds N] [--devices HZO,CMO-HfO2,TiO2]

The gated arm of gated_report.py screens the potentiation rate eta_plus per device and gate level, and on CMO-HfO2 and TiO2 every gate
level ended up with twice the rate of the ungated labelled arm (pg = 1). This script runs the four gate levels (pg of 0.3, 0.1, 0.03, 0)
at the rate that the ungated labelled arm uses, so that the comparison with the ungated arm changes only the gate:
    CMO-HfO2  eta_plus 0.02  (ungated rate at every target)
    TiO2      eta_plus 0.01  (ungated rate at every target)
    HZO       eta_plus 0.02  (ungated rate at 70%; at 75 to 88% the ungated rate is 0.04 and the existing ten-seed runs already contain it)
Everything else is as in the gated stage of pipelines/run_mnist.py: rule 6, depression ratio 0, base threshold 8, dense early checkpoints,
20,000 samples, 5,000 labelling, 5,000 validation and 10,000 test images, grid configuration written to results/fixed/cfgF_<device>_pg<p>.json.
One output file per device and gate level, results/fixed/fixed_<device>_pg<p>.jsonl; a run that is already in the file is skipped, so a call
resumes. No new run starts after --deadline-seconds (a run in flight is finished), which keeps a call inside a fixed time limit."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
import sweep  # noqa: E402

RATES = {"CMO-HfO2": 0.02, "TiO2": 0.01, "HZO": 0.02}
GATES = ("0.3", "0.1", "0.03", "0")
SEEDS = tuple(range(21, 31))


def config_path(dev, pg):
    return os.path.join(ROOT, "results", "fixed", f"cfgF_{dev}_pg{pg}.json")


def out_path(dev, pg):
    return os.path.join(ROOT, "results", "fixed", f"fixed_{dev}_pg{pg}.jsonl")


def write_configs():
    os.makedirs(os.path.join(ROOT, "results", "fixed"), exist_ok=True)
    for dev, ep in RATES.items():
        for pg in GATES:
            with open(config_path(dev, pg), "w") as fh:
                json.dump([[6, ep, 0.0, 0.0, {"P_GATE": float(pg)}]], fh)


def done_seeds(path):
    seen = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            seen.setdefault(r["seed"], 0)
            seen[r["seed"]] += 1
    n_ck = len(sweep.EARLY_CKPTS)
    return {s for s, n in seen.items() if n >= n_ck}


def build(devices):
    ev = {"n_lab": 5000, "n_val": 5000, "n_test": 10000, "ckpts": sweep.EARLY_CKPTS}
    tasks = []
    for dev in devices:
        for pg in GATES:
            have = done_seeds(out_path(dev, pg))
            cfg = json.load(open(config_path(dev, pg)))[0]
            for seed in SEEDS:
                if seed in have:
                    continue
                task = (6, float(cfg[1]), float(cfg[2]), float(cfg[3]), seed, 400, 20000, len(sweep.EARLY_CKPTS), 32, 0,
                        {**cfg[4], **ev}, f"anchor:{dev}")
                tasks.append((dev, pg, task))
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mnist_dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--deadline-seconds", type=float, default=1e9)
    ap.add_argument("--devices", default="CMO-HfO2,TiO2,HZO")
    a = ap.parse_args(argv)
    write_configs()
    tasks = build(a.devices.split(","))
    print(f"{len(tasks)} runs to do", flush=True)
    t0 = time.time()
    queue = list(tasks)
    running = {}
    finished = 0
    with ProcessPoolExecutor(a.workers, initializer=sweep.init, initargs=(a.mnist_dir,)) as ex:
        while queue or running:
            while queue and len(running) < a.workers and time.time() - t0 < a.deadline_seconds:
                dev, pg, task = queue.pop(0)
                running[ex.submit(sweep.work, task)] = (dev, pg, task[4])
            if not running:
                break
            fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for f in fin:
                dev, pg, seed = running.pop(f)
                recs = f.result()
                with open(out_path(dev, pg), "a") as fh:
                    for r in recs:
                        fh.write(json.dumps({k: (round(v, 4) if isinstance(v, float) and k not in ("ep", "em_ratio", "eh") else v)
                                             for k, v in r.items()}) + "\n")
                finished += 1
                print(f"{dev} pg{pg} seed {seed} done ({finished}/{len(tasks)}, {time.time() - t0:.0f}s)", flush=True)
            if time.time() - t0 >= a.deadline_seconds:
                queue = []
    print(f"stopped after {time.time() - t0:.0f}s; {len(build(a.devices.split(',')))} runs left", flush=True)


if __name__ == "__main__":
    main()
