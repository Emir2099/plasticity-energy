# Tests and checks

Run everything with `bash tests/run_all_checks.sh` (see the main README for the data options). Each step can also be run alone from the repository root; scripts that read data use the folder in `MNIST_DIR` (default `data/mnist`).

| File | What it checks | Tests | Needs data |
|---|---|---|---|
| `test_sim.py` | the simulator: every rule, the device tables, counters, determinism, evaluation splits, the experiment grids | 66 | MNIST |
| `test_gated.py` | the labelled three-factor rule | 20 | MNIST |
| `test_energy_model.py` | counts to joules, the report logic, the device-file format | 38 | no |
| `test_device_tools.py` | the three scripts that build a device from measurements, on synthetic inputs of known ground truth | 31 | no |
| `test_thermo_ref.py` | the Landauer-based reference scale | 15 | no |
| `test_gated_report.py`, `test_gated_fixed.py` | the reports of the labelled arm and of the fixed-rate ablation | 10, 9 | no |
| `regress_tables.py` | the table-driven simulator reproduces stored runs of the ideal device bit for bit | | MNIST |
| `regress_stored.py` | reruns the first checkpoints of chosen stored runs on a named device and compares every field of every record (timing excluded) | | MNIST or Fashion-MNIST |
| `verify_expected.py` | 461 numbers of the paper (table cells, captions, sentences) against the saved results | | no |
| `mutation_check.py` | changes the code one line at a time and requires the tests to fail (below) | | MNIST |

Besides the tests, `src/check_device_results.py` verifies the invariants of every saved results file: the conductance sums stay inside the bounds the pulse and read counts allow, counters never decrease between checkpoints, steps never exceed pulses, every run has all of its checkpoints, and for the gated runs `0 <= wrong-class winners <= gate openings <= output spikes` with the two limiting cases (an always-open gate opens on every output spike, a closed gate only on a wrong-class winner).

`run_all_checks.sh` also regenerates the shortlists of the Fashion-MNIST runs from their screens, the 48 text reports in `expected_outputs/` and the tables in `tables/` from the saved results and compares them byte for byte, and runs a negative control: `regress_stored.py` with the wrong device must report a difference and exit with 1.

## Mutation check

`MNIST_DIR=data/mnist python3 -I tests/mutation_check.py [mutant numbers]` copies the repository to a temporary folder, applies one change at a time (99 mutants; number 0 changes nothing and must survive as a control) and runs the unit tests on the copy. A mutant is killed when a test fails. 95 of the 98 real mutants are killed. The mutants change the simulator's pulse and energy counters, the LIF input encoder, the device calibration, the gated rule and its report, the gate-counter invariants of `check_device_results.py` and the seed grids of `sweep.py`. The fixed-rate report script and its runner are not part of the mutation check. `mutation_check.log` is the output of the last full run.

The three survivors are changes that cannot alter any output:

- Mutant 17 changes `if per[i] > 0` to `if per[i] > 1` in the voltage-dependent branch of `sim.py`. The period of a leaky input is its rise time (at least 1 step) plus the refractory time, which defaults to 5 steps, so it is never 1.
- Mutant 18 drops `rule <= R_OJA` from the condition that decays the spike traces. For the voltage-dependent and the gated rule the traces are then decayed but never read.
- Mutant 33 changes `len(v) == n_cp` to `len(v) <= n_cp` in the completeness test of `check_device_results.py`. The second condition of the same test, `len({x["samples"] for x in v}) == n_cp`, already forces exactly `n_cp` records.
