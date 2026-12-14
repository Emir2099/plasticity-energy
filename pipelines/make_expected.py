"""Regenerates every text report in expected_outputs/ from the saved results in results/ (about a minute, no data download).
    python3 pipelines/make_expected.py [OUT_DIR]        default OUT_DIR = expected_outputs
Compare with the shipped files, for example:  python3 pipelines/make_expected.py reports && diff -r reports expected_outputs
Files written, per device (HZO, CMO-HfO2, TiO2):
  n400_early_<d>.txt                 400 neurons, MNIST: configuration chosen on validation accuracy, energy and accuracy on the 10,000 test images
  thermo_n400_<d>.txt                the same runs against the thermodynamic reference scale (src/thermo_ref.py)
  vdsp100_{paper,hold,lif}_<d>.txt   100 neurons, voltage-dependent plasticity and the leaky-input baselines (src/summarize_seeds.py)
  vdsp400_{paper,hold}_<d>.txt       400 neurons, voltage-dependent plasticity
  lif400_<d>.txt                     400 neurons, window rule on leaky inputs
  gated_<d>.txt, thermo_gated_<d>.txt, gated_ten_<d>.txt     labelled three-factor arm, five and ten seeds
  gated_fixed_<d>.{txt,json}         fixed-learning-rate ablation of the gated arm
  fmnist_<d>.txt, thermo_fmnist_<d>.txt, fmnist_screen_<d>.txt   Fashion-MNIST
  dataset_density.txt is written by src/dataset_density.py (it needs the data files) and is not regenerated here."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "expected_outputs")
DEVICES = ("HZO", "CMO-HfO2", "TiO2")
os.makedirs(OUT, exist_ok=True)
TMP = tempfile.TemporaryDirectory()


def run(script, *args, out=None, append=False, quiet=False):
    cmd = [sys.executable, "-I", os.path.join("src", script), *args]
    target = open(os.path.join(OUT, out), "a" if append else "w") if out else (subprocess.DEVNULL if quiet else None)
    try:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=target).returncode
    finally:
        if out:
            target.close()
    if rc:
        sys.exit(f"failed ({rc}): {' '.join(cmd)}")


for d in DEVICES:
    dev = f"results/dev_{d}_sf1.05.json"
    # 400 neurons, held-out validation split, dense schedule: selection on validation accuracy, energy on test
    run("n400_report.py", f"results/n400/early_{d}.jsonl", dev, "--targets", "0.7,0.75,0.8,0.85", out=f"n400_early_{d}.txt")
    run("thermo_ref.py", f"results/n400/early_{d}.jsonl", dev, "--targets", "0.7,0.75,0.8,0.85", out=f"thermo_n400_{d}.txt")
    # voltage-dependent plasticity and leaky-input baselines, 100 neurons: one file per scheme
    run("split_vdsp.py", f"results/vdsp_dense/e100_{d}.jsonl", f"{TMP.name}/e100_{d}", quiet=True)
    for s in ("paper", "hold", "lif"):
        run("summarize_seeds.py", f"{TMP.name}/e100_{d}_{s}.jsonl", dev, "0.6,0.7,0.75,0.78", out=f"vdsp100_{s}_{d}.txt")
    # 400 neurons
    run("split_vdsp.py", f"results/vdsp_dense/vdsp400_{d}.jsonl", f"{TMP.name}/v400_{d}", quiet=True)
    for s in ("paper", "hold"):
        run("n400_report.py", f"{TMP.name}/v400_{d}_{s}.jsonl", dev, "--targets", "0.7,0.75,0.8,0.85", out=f"vdsp400_{s}_{d}.txt")
    run("n400_report.py", f"results/vdsp_dense/lif400_{d}.jsonl", dev, "--targets", "0.7,0.75,0.8,0.85", out=f"lif400_{d}.txt")
    # labelled three-factor arm: five seeds, reference scale per gate probability, ten seeds
    run("gated_report.py", dev, f"results/gated/final_{d}", "--baseline", f"results/n400/early_{d}.jsonl", out=f"gated_{d}.txt")
    open(os.path.join(OUT, f"thermo_gated_{d}.txt"), "w").close()
    for pg in ("1", "0.3", "0.1", "0.03", "0"):
        with open(os.path.join(OUT, f"thermo_gated_{d}.txt"), "a") as fh:
            fh.write(f"=== gate probability {pg}\n")
        run("thermo_ref.py", f"results/gated/final_{d}_pg{pg}.jsonl", dev, "--targets", "0.7,0.75,0.8,0.85,0.88", out=f"thermo_gated_{d}.txt", append=True)
    # ten seeds (21 to 30): ten_<d>_pg*.jsonl is final (seeds 21 to 25) followed by ext (26 to 30); the unlabelled rules have five seeds
    run("gated_report.py", dev, f"results/gated/ten_{d}", "--baseline", f"results/n400/early_{d}.jsonl", "--min-seeds", "10", "--baseline-min-seeds", "5", out=f"gated_ten_{d}.txt")
    run("gated_fixed_report.py", dev, f"results/gated/ten_{d}", f"results/fixed/fixed_{d}", "--json", os.path.join(OUT, f"gated_fixed_{d}.json"), out=f"gated_fixed_{d}.txt")
    # Fashion-MNIST
    run("n400_report.py", f"results/fmnist/early_{d}.jsonl", dev, "--targets", "0.55,0.6,0.65,0.68", out=f"fmnist_{d}.txt")
    run("thermo_ref.py", f"results/fmnist/early_{d}.jsonl", dev, "--targets", "0.55,0.6,0.65,0.68", out=f"thermo_fmnist_{d}.txt")
    run("summarize_screen.py", f"results/fmnist/screen_{d}.jsonl", out=f"fmnist_screen_{d}.txt")
print(f"wrote {len(os.listdir(OUT))} files in {OUT}")
