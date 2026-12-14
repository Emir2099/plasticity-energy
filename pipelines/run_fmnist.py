"""Fashion-MNIST robustness run: the whole pipeline in one resumable command (works on Linux, macOS and Windows).
    python3 pipelines/run_fmnist.py FOLDER_WITH_THE_FOUR_FASHION_MNIST_GZ_FILES [WORKERS]
WORKERS = number of simulation processes (default 2; each needs about 0.7 GB of memory; use the number of physical cores).
It can be stopped at any time and started again with the same command: finished runs are never repeated.
Steps, per device (HZO, CMO-HfO2, TiO2):
  1. one-seed validation screen of 22 configurations, 20,000 samples      -> results/fmnist/screen_<device>.jsonl
  2. n400_pick_early.py: shortlist = configurations picked on validation at any of the targets 55, 60, 65, 68%  -> results/fmnist/early_cfg_<device>.json
  3. five seeds (21 to 25) of the shortlist with dense early checkpoints  -> results/fmnist/early_<device>.jsonl
Afterwards: python3 pipelines/make_expected.py OUTDIR writes the reports."""
import os
import subprocess
import sys
import time

if len(sys.argv) < 2:
    sys.exit(__doc__)
DATA = os.path.abspath(sys.argv[1])
WORKERS = sys.argv[2] if len(sys.argv) > 2 else "2"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)  # every path below is relative to the repository root
for f in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
    if not os.path.exists(os.path.join(DATA, f)):
        sys.exit(f"missing {f} in {DATA}")
TARGETS = "0.55,0.6,0.65,0.68"
t0 = time.time()


def run(*args):
    print(f"[{time.time() - t0:6.0f}s] python {' '.join(args)}", flush=True)
    rc = subprocess.run([sys.executable, *args]).returncode
    if rc:
        sys.exit(f"step failed with exit code {rc}: {' '.join(args)}")


os.makedirs("results/fmnist", exist_ok=True)
run("src/make_fmnist_cfg.py")
for d in ("HZO", "CMO-HfO2", "TiO2"):
    dev = f"results/dev_{d}_sf1.05.json"
    run("src/sweep.py", DATA, f"results/fmnist/screen_{d}.jsonl", "ns2:results/fmnist/screen_cfg.json", WORKERS, f"anchor:{d}")
    run("src/n400_pick_early.py", f"results/fmnist/screen_{d}.jsonl", dev, f"results/fmnist/early_cfg_{d}.json", "--targets", TARGETS)
    run("src/sweep.py", DATA, f"results/fmnist/early_{d}.jsonl", f"nf2:results/fmnist/early_cfg_{d}.json", WORKERS, f"anchor:{d}")
print(f"[{time.time() - t0:6.0f}s] all three devices finished. Next: python3 pipelines/make_expected.py OUTDIR")
