#!/bin/bash
# Leave-one-condition-out cross-validation (Supplementary Fig. S1, Tables S7 and S8): one run per held-out training
# condition (MgO 3, ZnO 9, ThO2 6 = 18 runs per model), at the settings of Table 4: peak LR 1e-3, cosine decay to 1e-4,
# 1000 epochs, 5 initializations (seed 600), 1000-step graded time grid (t0 = 0.01 s for MgO, 10 s for ZnO and ThO2).
# Every 10 epochs all conditions of the training pickle are scored (solver/tracking.py), so the test conditions are
# never used.
# -> output/output_<Model>_cv_lr1e-3_e1000/<mat>_ho-<case>/. A run with its final checkpoint is skipped.
#
# Usage (from anywhere): bash scripts/run_cv_folds.sh <PiNDiff|MLP|ResNet> <gpu id> [<gpu id> ...]
#   One worker per listed GPU id (repeat an id to run two jobs on that GPU); the jobs are dealt out round-robin.
#   Python: $PY if set, else python.
# Analysis: analysis/cv_folds.py, analysis/training_health.py
set -u
cd "$(dirname "$0")/.."
MODEL=${1:-}; shift || true; GPUS=("$@")
case $MODEL in
  PiNDiff) MAIN=main.py ;;
  MLP)     MAIN=main_mlp.py ;;
  ResNet)  MAIN=main_resnet.py ;;
  *) echo "usage: $0 <PiNDiff|MLP|ResNet> <gpu id> [<gpu id> ...]"; exit 1 ;;
esac
[ ${#GPUS[@]} -gt 0 ] || { echo "give at least one GPU id"; exit 1; }
PY=${PY:-python}
OUT=output/output_${MODEL}_cv_lr1e-3_e1000
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # allocate GPU memory on demand, so several jobs can share a GPU
declare -A TRAIN=([Gupta]=case_train_MgO-145-155-165 [Han]=case_train_AlZnO [Laha]=case_train_inter1315160p4p)
declare -A T0=([Gupta]=0.01 [Han]=10.0 [Laha]=10.0)

run() {  # material case gpu
  local mat=$1 case=$2 gpu=$3; local name=cv_lr1e-3_e1000/${mat}_ho-${case}
  if [ -f $OUT/${mat}_ho-${case}/checkpoints/Model_epoch1000.hdf5 ]; then
    echo "$MODEL $mat $case: finished, skipped"; return
  fi
  # plot_train_epoch=100000: no training plots
  CUDA_VISIBLE_DEVICES=$gpu $PY -u $MAIN --set ExpData_name=$mat \
      --set train_model=True --set epochstart=0 --set pkl_name=${TRAIN[$mat]} \
      --set nepoch=1000 --set seed=600 --set no_of_models=5 --set lr=0.001 --set lr_alpha=0.1 \
      --set t0=${T0[$mat]} --set nsteps=1000 --set cv_holdout=$case \
      --set track_pkl_name=${TRAIN[$mat]} --set track_every=10 \
      --set plot_train_epoch=100000 --set outFile_name=$name \
    && echo "$MODEL $mat $case: done" \
    || echo "$MODEL $mat $case: failed"
}

JOBS=()   # one job per training condition of each material (the cases_train list of its training pickle)
for mat in Gupta Han Laha; do
  for case in $($PY -c "import pickle; print(' '.join(pickle.load(open('input/Exp_data_$mat/${TRAIN[$mat]}.pkl','rb'))['cases_train']))"); do
    JOBS+=($mat:$case)
  done
done
for k in "${!GPUS[@]}"; do
  (
    for (( i = k; i < ${#JOBS[@]}; i += ${#GPUS[@]} )); do
      IFS=: read mat case <<< "${JOBS[$i]}"
      run $mat $case ${GPUS[$k]}
    done
  ) &
done
wait
