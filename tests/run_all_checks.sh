#!/bin/bash
# Runs every check of this repository, one step at a time, and ends with "ALL CHECKS OK" or "CHECKS FAILED" plus the names of the failed steps.
#
#   bash tests/run_all_checks.sh                                   steps that need no data (under a minute)
#   MNIST_DIR=/path/to/mnist bash tests/run_all_checks.sh          adds the simulator tests and bit-for-bit reruns of stored runs (about 13 minutes on 2 cores)
#   MNIST_DIR=... FMNIST_DIR=... bash tests/run_all_checks.sh      adds the Fashion-MNIST pixel statistics and reruns
#
# MNIST_DIR and FMNIST_DIR are folders with the four .gz files of the data set (see data/README.md).
# Each step writes its output to $LOG_DIR/<step>.log (default: a new folder under /tmp, printed below). Nothing inside the repository is changed.
cd "$(dirname "$0")/.." || exit 1
LOG_DIR=${LOG_DIR:-$(mktemp -d)}
mkdir -p "$LOG_DIR"
echo "logs: $LOG_DIR"
failed=""
nsteps=0
run() {  # run NAME COMMAND...
  name=$1; shift
  nsteps=$((nsteps + 1))
  echo "== $name"
  "$@" > "$LOG_DIR/$name.log" 2>&1
  rc=$?
  tail -n 1 "$LOG_DIR/$name.log"
  if [ $rc -ne 0 ]; then failed="$failed $name"; fi
}
DEVICES="HZO CMO-HfO2 TiO2"

# 1. unit tests of the energy model, the device tools, the thermodynamic reference and the report scripts (no data needed)
run test_energy_model python3 -I tests/test_energy_model.py
run test_device_tools python3 -I tests/test_device_tools.py
run test_thermo_ref python3 -I tests/test_thermo_ref.py
run test_gated_report python3 -I tests/test_gated_report.py
run test_gated_fixed python3 -I tests/test_gated_fixed.py

# 2. every number quoted in the paper's tables comes out of the saved results
run verify_expected python3 -I tests/verify_expected.py

# 3. invariants of every saved results file: counter identities, one record per checkpoint, and for the gated runs the gate counters
for f in $(find results -name '*.jsonl' | sort); do
  d=$(echo "$f" | grep -o 'HZO\|CMO-HfO2\|TiO2' | head -1)
  run "check_$(echo "${f#results/}" | tr / _ | sed 's/\.jsonl$//')" python3 -I src/check_device_results.py "$f" "anchor:$d"
done
run check_fixed_overlap python3 -I src/check_fixed_overlap.py

# 4. the shortlists of the validation-selected runs regenerate from the screens
for d in $DEVICES; do
  run "pick_fmnist_$d" bash -c "T=\$(mktemp -d) && python3 -I src/n400_pick_early.py results/fmnist/screen_$d.jsonl results/dev_${d}_sf1.05.json \$T/cfg.json --targets 0.55,0.6,0.65,0.68 > /dev/null && cmp \$T/cfg.json results/fmnist/early_cfg_$d.json && echo 'shortlist identical'"
done

# 5. the text reports in expected_outputs/ regenerate byte for byte from the saved results (dataset_density.txt needs the data and is checked below)
run expected_reports bash -c 'T=$(mktemp -d) && python3 -I pipelines/make_expected.py "$T" > /dev/null && n=0 && for f in "$T"/*; do cmp "$f" "expected_outputs/$(basename "$f")" || exit 1; n=$((n+1)); done && echo "$n reports identical"'

# 6. the tables and figures of the paper regenerate from the saved results (tables byte for byte; the figures are written and counted)
run paper_outputs bash -c 'T=$(mktemp -d) && python3 -I analysis/build_paper_outputs.py "$T" > /dev/null && n=0 && for f in "$T"/tabs/*.tex; do cmp "$f" "tables/$(basename "$f")" || exit 1; n=$((n+1)); done && m=0 && for f in "$T"/figs/fig_*.pdf; do b=$(basename "$f" .pdf); ls figures/Figure_??_${b#fig_}.pdf > /dev/null || exit 1; m=$((m+1)); done && echo "$n tables identical, $m figures written"'

# 7. steps that need the MNIST files
if [ -n "${MNIST_DIR:-}" ]; then
  export MNIST_DIR
  run test_sim python3 -I tests/test_sim.py
  run test_gated python3 -I tests/test_gated.py
  run regress_tables python3 -I tests/regress_tables.py "$MNIST_DIR" examples/ideal_device_runs.jsonl
  # the simulator reproduces stored runs bit for bit (first checkpoints of selected runs of every family)
  run regress_n400_early_HZO python3 -I tests/regress_stored.py "$MNIST_DIR" results/n400/early_HZO.jsonl anchor:HZO 4
  run regress_n400_early_CMO python3 -I tests/regress_stored.py "$MNIST_DIR" results/n400/early_CMO-HfO2.jsonl anchor:CMO-HfO2 2
  run regress_n400_final_TiO2 python3 -I tests/regress_stored.py "$MNIST_DIR" results/n400/final_TiO2.jsonl anchor:TiO2 2
  run regress_n100v_TiO2 python3 -I tests/regress_stored.py "$MNIST_DIR" results/n100v/final_TiO2.jsonl anchor:TiO2 3
  run regress_vdsp_e100_HZO python3 -I tests/regress_stored.py "$MNIST_DIR" results/vdsp_dense/e100_HZO.jsonl anchor:HZO 4
  run regress_vdsp400_CMO python3 -I tests/regress_stored.py "$MNIST_DIR" results/vdsp_dense/vdsp400_CMO-HfO2.jsonl anchor:CMO-HfO2 3
  run regress_lif400_TiO2 python3 -I tests/regress_stored.py "$MNIST_DIR" results/vdsp_dense/lif400_TiO2.jsonl anchor:TiO2 2
  run regress_gated_HZO python3 -I tests/regress_stored.py "$MNIST_DIR" results/gated/final_HZO_pg0.1.jsonl anchor:HZO 4
  run regress_gated_CMO python3 -I tests/regress_stored.py "$MNIST_DIR" results/gated/final_CMO-HfO2_pg0.3.jsonl anchor:CMO-HfO2 2
  run regress_gated_TiO2 python3 -I tests/regress_stored.py "$MNIST_DIR" results/gated/final_TiO2_pg0.jsonl anchor:TiO2 2
  # seeds 26 to 30 of the gated runs were produced on another machine: this machine reproduces their first checkpoints
  run regress_gated_ext_HZO python3 -I tests/regress_stored.py "$MNIST_DIR" results/gated/ext_HZO_pg1.jsonl anchor:HZO 2
  run regress_gated_ext_CMO python3 -I tests/regress_stored.py "$MNIST_DIR" results/gated/ext_CMO-HfO2_pg1.jsonl anchor:CMO-HfO2 2
  run regress_gated_ext_TiO2 python3 -I tests/regress_stored.py "$MNIST_DIR" results/gated/ext_TiO2_pg0.jsonl anchor:TiO2 2
  # fixed-rate ablation: first checkpoints at the learning rate of the ungated arm
  run regress_fixed_HZO python3 -I tests/regress_stored.py "$MNIST_DIR" results/fixed/fixed_HZO_pg0.03.jsonl anchor:HZO 3
  run regress_fixed_CMO python3 -I tests/regress_stored.py "$MNIST_DIR" results/fixed/fixed_CMO-HfO2_pg0.1.jsonl anchor:CMO-HfO2 2
  run regress_fixed_TiO2 python3 -I tests/regress_stored.py "$MNIST_DIR" results/fixed/fixed_TiO2_pg0.jsonl anchor:TiO2 2
  # negative control: the wrong device must be reported as different (the step passes when the script exits with 1)
  nsteps=$((nsteps + 1))
  echo "== regress_negative_control"
  python3 -I tests/regress_stored.py "$MNIST_DIR" results/n400/early_HZO.jsonl anchor:HZO:1.1 1 > "$LOG_DIR/regress_negative_control.log" 2>&1
  rc=$?
  tail -n 1 "$LOG_DIR/regress_negative_control.log"
  if [ $rc -ne 1 ]; then failed="$failed regress_negative_control"; fi
else
  echo "skipped: simulator tests and reruns of stored runs (set MNIST_DIR)"
fi

# 8. optional: Fashion-MNIST pixel statistics and bit-for-bit reruns of stored Fashion-MNIST runs
if [ -n "${MNIST_DIR:-}" ] && [ -n "${FMNIST_DIR:-}" ]; then
  run dataset_density bash -c 'python3 -I src/dataset_density.py "$MNIST_DIR" "$FMNIST_DIR" | cmp - expected_outputs/dataset_density.txt && echo "pixel statistics identical"'
  run regress_fmnist_TiO2 python3 -I tests/regress_stored.py "$FMNIST_DIR" results/fmnist/early_TiO2.jsonl anchor:TiO2 4
  run regress_fmnist_CMO python3 -I tests/regress_stored.py "$FMNIST_DIR" results/fmnist/early_CMO-HfO2.jsonl anchor:CMO-HfO2 2
elif [ -n "${MNIST_DIR:-}" ]; then
  echo "skipped: Fashion-MNIST steps (set FMNIST_DIR)"
fi

if [ -z "$failed" ]; then echo "ALL CHECKS OK ($nsteps steps)"; else echo "CHECKS FAILED:$failed"; exit 1; fi
