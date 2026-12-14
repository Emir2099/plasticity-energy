# Training energy of local plasticity rules on memristive synapses

Code, saved results and checks for the paper *Training energy of local plasticity rules on memristive synapses: a matched-accuracy comparison in a winner-take-all spiking network*.

A 400-neuron winner-take-all spiking network is trained on MNIST (and, as a second data set, Fashion-MNIST) with one of six local plasticity rules. Every weight change becomes a number of write pulses on a simulated memristor, and every spike that is integrated becomes a read. The energy of a run is the Joule dissipation of those pulses and reads, and rules are compared at the energy they need to reach the same test accuracy. Three memristor models (TiO2, HZO, CMO-HfO2) are built from published fitted parameters (Garg et al., Communications Materials 7, 19, 2026). No device was measured for this study. Absolute joules are therefore model values; the comparisons between rules are the result.

| Rule (name in the code) | Name in the paper | Labels used in training |
|---|---|---|
| `postwin` | window | no |
| `nearest` | nearest-spike | no |
| `all2all` | all-to-all | no |
| `oja` | Oja | no |
| `vdsp` | VDSP (voltage-dependent synaptic plasticity) | no |
| `gated` | labelled gated (three-factor) | yes |

## Quick start

```bash
pip install -r requirements.txt
python3 src/download_data.py mnist data/mnist          # about 11 MB, checks MD5 sums

bash tests/run_all_checks.sh                           # no data needed, under a minute
MNIST_DIR=data/mnist bash tests/run_all_checks.sh      # adds the simulator tests and bit-for-bit reruns of stored runs (about 13 minutes)
```

The second command ends with `ALL CHECKS OK` when every step passes. Add `FMNIST_DIR=data/fashion-mnist` (download with `python3 src/download_data.py fashion-mnist data/fashion-mnist`) to include the Fashion-MNIST steps. Each step writes a log to a folder that the script prints. The repository itself is never modified by the checks.

Tested with Python 3.13, NumPy 2.5.3, Numba 0.68.1 and Matplotlib 3.11.2 on Linux with two cores. Run the commands from the repository root.

## Reproducing the paper at three depths

| Depth | Command | Time (2 cores) | What it shows |
|---|---|---|---|
| 1. Tables and figures from the saved results | `python3 analysis/build_paper_outputs.py paper_outputs` | seconds | Every table and figure of the paper regenerates from `results/`. `tables/` and `figures/` hold the copies used in the paper. |
| 2. Text reports from the saved results | `python3 pipelines/make_expected.py reports` | about a minute | The 48 reports in `expected_outputs/` (energy to each accuracy target, per device and rule) regenerate byte for byte. `python3 -I tests/verify_expected.py` checks 461 numbers of the paper against the saved results. |
| 3. Rerun the simulations | `python3 pipelines/run_mnist.py STAGE DATA_DIR OUT_DIR` | hours | New results in `OUT_DIR`. The saved results are never overwritten. |

Depth 3 is long. From the original runs on two cores: the stages `n400`, `vdsp` and `n100` together take about 11 hours for the three devices, the `gated` stage about 5 hours, the fixed-rate ablation about 1.5 hours and the Fashion-MNIST pipeline about 4 hours. Each simulation process needs about 0.7 GB of memory. All commands can be stopped and started again: finished runs are skipped. `--dry-run` prints the commands without running them. Only dry runs and the bit-for-bit reruns of the first checkpoints (see `tests/run_all_checks.sh`) were tested from this repository.

```bash
python3 pipelines/run_mnist.py n400  data/mnist runs --workers 2     # stages: n400, vdsp, n100, gated
python3 pipelines/run_fixed_rate.py  data/mnist --workers 2          # fixed learning rate ablation of the gated arm
python3 pipelines/run_fmnist.py      data/fashion-mnist 2            # Fashion-MNIST, whole pipeline
```

`run_mnist.py` writes to the `OUT_DIR` you give. `run_fixed_rate.py` and `run_fmnist.py` write into `results/fixed` and `results/fmnist` and skip every run that is already there, so to repeat them from scratch work in a fresh clone and delete the two folders' `.jsonl` files first.

## Pricing your own device

The saved results store event counts (pulses, state changes, reads, conductance sums), and `src/energy_model.py` turns them into joules for a device you describe. To build a device file from your own measurements, with the synthetic inputs in `examples/` as a template:

```bash
python3 -I src/step1_conductance.py examples/potentiation.csv --depression examples/depression.csv --v-read 0.1 --t-read 1e-6 --out step1.json
python3 -I src/step2_pulses.py examples/pulses.csv --out step2.json
python3 -I src/step3_assemble.py step1.json step2.json examples/peripheral_example_SYNTHETIC.json --out my_device.json
python3 -I src/energy_model.py examples/ideal_device_runs.jsonl my_device.json --targets 0.5,0.6,0.7
```

Step 1 fits the conductance window and curve shape, step 2 the write-pulse energy, step 3 adds your peripheral circuit numbers (`examples/peripheral_template.json`). The tool prints a warning when the device differs from the one the counts were simulated with: pulse counts and even the ranking of rules can change with the device, so for quoted numbers rerun the simulator with your table (`src/sweep.py` takes the `step1.json` file in place of `anchor:NAME`). `examples/ideal_device_runs.jsonl` holds counts from an ideal 32-state linear device and is also a test fixture. All files in `examples/` marked SYNTHETIC or ILLUSTRATIVE are made up and carry no measured data.

## Layout

```
src/              simulator, energy model, device tools, report and check scripts (flat; each script is run directly)
pipelines/        run_mnist.py, run_fixed_rate.py, run_fmnist.py (simulations), make_expected.py (reports)
analysis/         scripts that turn results and reports into the paper's tables and figures; build_paper_outputs.py runs all of them
tests/            unit tests, regression tests against stored runs, verify_expected.py, mutation check, run_all_checks.sh
results/          saved simulation output, one JSON line per run and checkpoint (see results/README.md)
expected_outputs/ text reports produced from results/ (checked byte for byte by the tests)
examples/         synthetic inputs for the device tools
tables/           the paper's tables as LaTeX fragments
figures/          Figures 1 to 11 as PDF (vector) and PNG (600 dpi)
```

Main files in `src/`: `sim.py` (Numba simulator of the network and the six rules), `exp.py` (one run, with checkpoints and the held-out evaluation), `sweep.py` (grids of runs in parallel, resumable), `devtable.py` and `anchors.py` (device tables, including the three published-parameter devices), `energy_model.py` (counts to joules), `thermo_ref.py` (the Landauer-based reference scale), `n400_select.py`, `n400_report.py`, `n400_pick_early.py` and `gated_report.py` (selection of configurations on validation accuracy and reports on the test set).

## Protocol in brief

- Data: 5,000 images to label the output neurons, 5,000 for validation and 10,000 test images, drawn with a fixed permutation seed (20261108). Configurations are chosen on validation accuracy; energies are reported on the test set.
- Seeds 21 to 25 (ten seeds, 21 to 30, for the labelled arm and its ablation). A target counts for a rule only if every seed reaches it.
- Energy is write plus read Joule energy of the synaptic array: `v^2 g t` per write pulse with the conductance before the pulse, and `v_read^2 g t_read` for every synapse that is read (an input spike that inhibition does not suppress reads all N synapses of its input line). The labelling pass and the test pass are not counted, and the labels of the gated arm are not priced.
- The write energy is a lower bound on real switching energy for ionic and ferroelectric devices, so treat energy ratios as relative.

The paper gives the full protocol and its limits.

## What is not in this repository

- MNIST and Fashion-MNIST (download with `src/download_data.py`).
- The manuscript source and the script that checks prose values against the results.
- The earlier exploratory runs of the pilot (100-neuron one-epoch screens on an ideal device and an earlier voltage-dependent plasticity version). They are not used in the paper's tables.

## Citation and licence

See `CITATION.cff`. The code, results and figures are released under the MIT licence (`LICENSE`). MNIST and Fashion-MNIST keep their own terms.
