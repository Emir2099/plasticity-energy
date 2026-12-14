# Saved results

Every file is JSON lines: one line per run and checkpoint, holding the accuracy at that checkpoint (`acc` on the test images, `acc_val` on the validation images) and the cumulative event counters (`in_spikes`, `pulses_ltp`, `pulses_ltd`, `int_events`, `read_g_sum`, `write_g_sum_ltp`, and so on) that `src/energy_model.py` turns into joules. The device is named in `dev_tag`. `*_cfg_*.json` files list the configurations a run set was made of: `[rule, learning rate, depression ratio, Oja rate]`, optionally followed by a dictionary of network parameters. Rule numbers in the configuration files: 1 `postwin`, 2 `nearest`, 3 `all2all`, 4 `oja`, 5 `vdsp`, 6 `gated` (the run records carry the rule name). The field `enc` is 0 for Poisson input spikes and 1 for leaky integrate-and-fire inputs.

Devices: `HZO`, `CMO-HfO2`, `TiO2` (scaling factor 1.05; see the paper). `dev_<device>_sf1.05.json` is the conductance table of the device that every run of that name used. Seeds are 21 to 25 unless said otherwise (21 to 30 where `ten_` or `fixed_` appear).

| Folder | Contents | Paper |
|---|---|---|
| `n400/` | 400 neurons, MNIST, four unsupervised rules. `screen_`: one-seed validation screen (50,000 samples). `vth_`: base-threshold check. `final_`: five seeds, 50,000 samples (accuracy ceilings). `early_`: five seeds, dense schedule of 14 checkpoints up to 20,000 samples (all energies of the main comparison). `report_early_`: its text report. | Sections 3.5, 4.1 to 4.3, 4.5, 4.8 |
| `n100v/` | 100 neurons with validation-based selection. `screen_`, `final_`, `final_select_` (the selection report). | Section 4.9 |
| `vdsp_dense/` | Voltage-dependent plasticity and the window rule on leaky inputs. `e100_`: 100 neurons, dense schedule. `scr400_`: 400-neuron screen. `vdsp400_`: 400 neurons, dense schedule. `vdsp400L_`: 400 neurons, 50,000 samples. `lif400_`: window rule on leaky inputs, 400 neurons. | Section 4.4 |
| `gated/` | Labelled gated rule, 400 neurons. `screenA_`, `screenB_`, `screenB2_`: the three screens; `screen_<device>.jsonl` is their concatenation and `screen_<device>_pg<p>.jsonl` the split by gate probability p. `final_`: seeds 21 to 25 per gate probability (1, 0.3, 0.1, 0.03, 0). `ext_`: seeds 26 to 30. `ten_`: `final_` followed by `ext_`. `cfgC_`: the configuration chosen per gate probability. | Sections 4.6, 4.7 |
| `fixed/` | Fixed-learning-rate ablation of the gated arm: gate probabilities 0.3, 0.1, 0.03, 0 at the rate of the ungated arm, seeds 21 to 30. | Section 4.7 |
| `fmnist/` | Fashion-MNIST, 400 neurons: `screen_` (one seed), `early_cfg_` (shortlist, regenerated from the screen by `src/n400_pick_early.py`), `early_` (five seeds). | Section 4.10 |

`screen_<device>.jsonl`, `screen_<device>_pg<p>.jsonl` and `ten_*` in `gated/` are derived copies, produced by `pipelines/run_mnist.py` from the other files. They are kept so that the report scripts run on the saved data without a rerun.

Check a file with `python3 -I src/check_device_results.py FILE anchor:DEVICE`: it verifies the counter identities, that every run has all of its checkpoints, and for the gated runs the gate counters. `tests/run_all_checks.sh` does this for every file here.
