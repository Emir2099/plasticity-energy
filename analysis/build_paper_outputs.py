"""Rebuilds every table and figure of the paper from the saved results (seconds, no simulation, no data download).
    python3 analysis/build_paper_outputs.py [OUT_DIR]        default OUT_DIR = paper_outputs
Writes into OUT_DIR:  tabs/*.tex (the tables as LaTeX fragments), figs/*.pdf (Figures 2 to 11; Figure 1 is the TikZ drawing in the manuscript),
and the intermediate JSON files (data.json, fmnist.json, ...) that the table and figure scripts read.
Steps, in order (each script runs with OUT_DIR as its working directory):
  parse_reports.py      expected_outputs/*.txt                      -> data.json
  parse_fixed.py        expected_outputs/gated_fixed_*.json         -> gatefixed.json
  parse_fmnist.py       expected_outputs/*fmnist*.txt               -> fmnist.json
  samples_to_target.py  results/n400/early_*.jsonl                  -> samples.json   (mean samples to each target)
  n100_table.py         results/n100v/final_*.jsonl                 -> n100v.json     (first with `check400`, which must reproduce the 400-neuron table)
  sens_read.py          results/n400, vdsp_dense                    -> sens_read.json (read-energy sweep over eight decades)
  sens_fmnist.py        results/fmnist                              -> sens_fmnist.json
  make_tables.py        the JSON files                              -> tabs/
  make_figs.py          the JSON files, results/, src/              -> figs/"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "paper_outputs")
os.makedirs(os.path.join(OUT, "tabs"), exist_ok=True)
os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
STEPS = [("parse_reports.py",), ("parse_fixed.py",), ("parse_fmnist.py",), ("samples_to_target.py",), ("n100_table.py", "check400"), ("n100_table.py", "table"),
         ("sens_read.py",), ("sens_fmnist.py",), ("make_tables.py",), ("make_figs.py",)]
t0 = time.time()
for step in STEPS:
    print(f"[{time.time() - t0:5.0f}s] {' '.join(step)}", flush=True)
    rc = subprocess.run([sys.executable, "-I", os.path.join(HERE, step[0]), *step[1:]], cwd=OUT).returncode
    if rc:
        sys.exit(f"step failed ({rc}): {' '.join(step)}")
print(f"[{time.time() - t0:5.0f}s] done: {OUT}")
