"""Re-runs the long MNIST simulations of the paper. Every command is resumable: sweep.py skips runs that are already in its output file.
    python3 pipelines/run_mnist.py STAGE DATA_DIR OUT_DIR [--workers 2] [--dry-run]
STAGE is one of
  n400   400 neurons: one-seed validation screens, threshold check, five seeds with 50,000 samples (accuracy ceilings),
         five seeds with the dense early schedule (energy). Configuration lists are the saved ones in results/n400/*_cfg_*.json.
  vdsp   voltage-dependent plasticity and the window rule on leaky inputs, 100 and 400 neurons (results/vdsp_dense/*_cfg_*.json).
  n100   100 neurons: one-seed screen, selection of configurations on validation accuracy (src/n100_final_select.py), five seeds.
  gated  labelled three-factor arm: screens A, B and B2, selection per gate probability, five seeds, then seeds 26 to 30.
DATA_DIR holds the four MNIST .gz files. OUT_DIR gets one folder per stage; the saved results in results/ are never overwritten.
On two cores: n400 and vdsp about 11 hours together, n100 about 2 hours, gated about 20 hours (rough figures from the original runs).
Each simulation process needs about 0.7 GB of memory. --dry-run prints the commands and checks that every input file exists."""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICES = ("HZO", "CMO-HfO2", "TiO2")
GATES = ("1", "0", "0.1", "0.3", "0.03")
TARGETS = "0.7,0.75,0.8,0.85,0.88"
SHIPPED = ("results/",)  # inputs that must already exist: saved configuration lists and device files


def py(*args, out=None):
    print("+ python3 -I", *args, ("> " + out) if out else "", flush=True)
    for a in args:
        path = a.split(":", 1)[1] if ":" in a and a.split(":", 1)[0] in ("ns", "nf", "mf", "ns2", "nf2", "nf3", "e1") else a
        if path.startswith(SHIPPED) and not os.path.exists(os.path.join(ROOT, path)):
            sys.exit(f"missing input file {path}")
    if ARGS.dry_run:
        return
    cmd = [sys.executable, "-I", *args]
    if out:
        with open(os.path.join(ROOT, out), "w") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh).returncode
    else:
        rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc:
        sys.exit(f"failed with exit code {rc}: {' '.join(args)}")


def sweep(out, grid, dev):
    py("src/sweep.py", DATA, out, grid, str(ARGS.workers), f"anchor:{dev}")


def concat(dst, *srcs):
    print(f"+ cat {' '.join(srcs)} > {dst}", flush=True)
    if not ARGS.dry_run:
        with open(os.path.join(ROOT, dst), "w") as fh:
            for s in srcs:
                fh.write(open(os.path.join(ROOT, s)).read())


def stage_n400():
    for d in DEVICES:
        o = f"{OUT}/n400"
        sweep(f"{o}/screen_{d}.jsonl", "n1", d)
        sweep(f"{o}/screen_{d}.jsonl", "n1b", d)
        sweep(f"{o}/vth_{d}.jsonl", f"ns:results/n400/vth_cfg_{d}.json", d)
        sweep(f"{o}/final_{d}.jsonl", f"nf:results/n400/final_cfg_{d}.json", d)
        sweep(f"{o}/early_{d}.jsonl", f"nf2:results/n400/early_cfg_{d}.json", d)


def stage_vdsp():
    for d in DEVICES:
        o = f"{OUT}/vdsp_dense"
        sweep(f"{o}/e100_{d}.jsonl", f"e1:results/vdsp_dense/e100_cfg_{d}.json", d)
        sweep(f"{o}/scr400_{d}.jsonl", f"ns2:results/vdsp_dense/scr400_cfg_{d}.json", d)
        sweep(f"{o}/vdsp400_{d}.jsonl", f"nf2:results/vdsp_dense/scr400_cfg_{d}.json", d)
        sweep(f"{o}/vdsp400L_{d}.jsonl", f"nf:results/vdsp_dense/long400_cfg_{d}.json", d)
        sweep(f"{o}/lif400_{d}.jsonl", f"nf2:results/vdsp_dense/lif400_cfg_{d}.json", d)


def stage_n100():
    for d in DEVICES:
        sweep(f"{OUT}/n100v/screen_{d}.jsonl", "m1", d)
    for d in DEVICES:
        py("src/n100_final_select.py", f"results/dev_{d}_sf1.05.json", f"{OUT}/n100v/final_cfg_{d}.json", f"{OUT}/n100v/screen_{d}.jsonl", out=f"{OUT}/n100v/final_select_{d}.txt")
    for d in DEVICES:
        sweep(f"{OUT}/n100v/final_{d}.jsonl", f"mf:{OUT}/n100v/final_cfg_{d}.json", d)


def stage_gated():
    o = f"{OUT}/gated"
    for d in DEVICES:
        for stage in ("A", "B", "B2"):
            sweep(f"{o}/screen{stage}_{d}.jsonl", f"ns2:results/gated/cfg{stage}_{d}.json", d)
        concat(f"{o}/screen_{d}.jsonl", *(f"{o}/screen{s}_{d}.jsonl" for s in ("A", "B", "B2")))
        py("src/split_gated.py", f"{o}/screen_{d}.jsonl", f"{o}/screen_{d}")
        for pg in GATES:
            py("src/n400_pick_early.py", f"{o}/screen_{d}_pg{pg}.jsonl", f"results/dev_{d}_sf1.05.json", f"{o}/cfgC_{d}_pg{pg}.json", "--targets", TARGETS)
            sweep(f"{o}/final_{d}_pg{pg}.jsonl", f"nf2:{o}/cfgC_{d}_pg{pg}.json", d)
    for d in DEVICES:  # seeds 26 to 30 with the same configurations, then the ten-seed files
        for pg in GATES:
            sweep(f"{o}/ext_{d}_pg{pg}.jsonl", f"nf3:{o}/cfgC_{d}_pg{pg}.json", d)
            concat(f"{o}/ten_{d}_pg{pg}.jsonl", f"{o}/final_{d}_pg{pg}.jsonl", f"{o}/ext_{d}_pg{pg}.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("n400", "vdsp", "n100", "gated"))
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ARGS = ap.parse_args()
    DATA = os.path.abspath(ARGS.data_dir)
    OUT = os.path.relpath(os.path.abspath(ARGS.out_dir), ROOT) if os.path.abspath(ARGS.out_dir).startswith(ROOT) else os.path.abspath(ARGS.out_dir)
    for f in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
        if not os.path.exists(os.path.join(DATA, f)):
            sys.exit(f"missing {f} in {DATA}")
    for sub in ("n400", "vdsp_dense", "n100v", "gated"):
        if not ARGS.dry_run:
            os.makedirs(os.path.join(ARGS.out_dir, sub), exist_ok=True)
    {"n400": stage_n400, "vdsp": stage_vdsp, "n100": stage_n100, "gated": stage_gated}[ARGS.stage]()
    print("done" if not ARGS.dry_run else "dry run finished")
