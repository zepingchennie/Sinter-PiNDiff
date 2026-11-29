#!/bin/bash
# Train and test every model the manuscript uses (83 runs, written to output/). Each step skips the runs that are
# already finished, so the script can be stopped and started again.
#   1. run_table4.sh          Table 4 models: Sinter-PiNDiff, MLP, ResNet, classical; 3 materials   (12 runs)
#   2. run_ablation.sh        density ablations of Sinter-PiNDiff                                   (9 runs)
#   3. run_g0_sensitivity.sh  Sinter-PiNDiff with other assumed initial grain sizes                 (8 runs)
#   4. run_cv_folds.sh        leave-one-condition-out folds, Sinter-PiNDiff, MLP and ResNet         (54 runs)
#
# Usage (from anywhere): bash scripts/train_all.sh <gpu id> [<gpu id> ...]      e.g.  bash scripts/train_all.sh 0 1 2 3
#   Python: $PY if set, else python (activate the jax_sinter environment first).
# Then: SINTER_RUNS=output bash scripts/make_figures_and_tables.sh   (without SINTER_RUNS it reads trained_models/)
set -u
cd "$(dirname "$0")"
[ $# -gt 0 ] || { echo "usage: $0 <gpu id> [<gpu id> ...]"; exit 1; }
bash run_table4.sh "$@"
bash run_ablation.sh "$@"
bash run_g0_sensitivity.sh "$@"
for model in PiNDiff MLP ResNet; do
  bash run_cv_folds.sh $model "$@"
done
