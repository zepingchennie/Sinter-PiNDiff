#!/bin/bash
# Density ablations of Sinter-PiNDiff (Fig. 12, Supplementary Table S6): 2 x 2 design, the density rho removed from the
# input of the grain-growth closure k, of the densification closure D, or of both (x = composition, ZnO and ThO2 only):
#   full      D(T, rho, x), k(T, rho, x)
#   noRhoK    D(T, rho, x), k(T, x)        rho_in_k=False
#   noRhoD    D(T, x),      k(T, rho, x)   rho_in_D=False
#   noRhoDK   D(T, x),      k(T, x)        rho_in_D=False, rho_in_k=False
# Hidden widths are unchanged, so an ablated closure loses only its first-layer rho weights. Protocol of Table 4: peak
# LR 1e-3, cosine decay to 1e-4, 1000 epochs, 5 initializations (seed 600), 1000-step graded time grid (t0 = 0.01 s for
# MgO, 10 s for ZnO and ThO2). The full model of each material is the Table 4 run (output/output_PiNDiff_table4/<mat>)
# and is not retrained here.
# -> output/output_PiNDiff_ablation/<arm>_s600_<mat>/ (9 runs: 3 ablated arms x 3 materials; train, then test mode).
# A run with test output is skipped; a run with its final checkpoint but no test output only runs test mode.
#
# Usage (from anywhere): bash scripts/run_ablation.sh <gpu id> [<gpu id> ...]
#   One worker per listed GPU id (repeat an id to run two jobs on that GPU); the jobs are dealt out round-robin.
#   Python: $PY if set, else python.
# Analysis: analysis/ablation.py
set -u
cd "$(dirname "$0")/.."
GPUS=("$@")
[ ${#GPUS[@]} -gt 0 ] || { echo "usage: $0 <gpu id> [<gpu id> ...]"; exit 1; }
PY=${PY:-python}
SEED=600
ARMS="noRhoK noRhoD noRhoDK"                  # the full model is the Table 4 run
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # allocate GPU memory on demand, so several jobs can share a GPU
declare -A BASE=([Gupta]=MgO-145-155-165 [Han]=AlZnO [Laha]=inter1315160p4p)
declare -A T0=([Gupta]=0.01 [Han]=10.0 [Laha]=10.0)
declare -A FLAGS=([noRhoK]="--set rho_in_k=False" [noRhoD]="--set rho_in_D=False"
                  [noRhoDK]="--set rho_in_D=False --set rho_in_k=False")

run() {  # arm material gpu
  local arm=$1 mat=$2 gpu=$3 n=1000
  local name=ablation/${arm}_s${SEED}_${mat}
  local ck=output/output_PiNDiff_${name}/checkpoints
  [ -f $ck/Datamt_test_epoch${n}_pytree.hdf5 ] && { echo "$name: finished, skipped"; return; }
  # plot_train_epoch=100000: no training plots
  local P=(--set ExpData_name=$mat --set seed=$SEED --set no_of_models=5 --set nepoch=$n --set nsteps=1000
           --set t0=${T0[$mat]} --set plot_train_epoch=100000 --set outFile_name=$name
           --set lr=0.001 --set lr_alpha=0.1 ${FLAGS[$arm]})
  if [ ! -f $ck/Model_epoch${n}.hdf5 ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY -u main.py "${P[@]}" \
        --set train_model=True --set epochstart=0 --set pkl_name=case_train_${BASE[$mat]} \
      || { echo "$name: training failed"; return; }
  fi
  CUDA_VISIBLE_DEVICES=$gpu $PY -u main.py "${P[@]}" \
      --set train_model=False --set epochstart=$n --set pkl_name=case_comb_${BASE[$mat]} \
    || { echo "$name: test mode failed"; return; }
  echo "$name: done"
}

JOBS=()   # MgO first (the slowest)
for mat in Gupta Han Laha; do for arm in $ARMS; do JOBS+=($arm:$mat); done; done
for k in "${!GPUS[@]}"; do
  (
    for (( i = k; i < ${#JOBS[@]}; i += ${#GPUS[@]} )); do
      IFS=: read arm mat <<< "${JOBS[$i]}"
      run $arm $mat ${GPUS[$k]}
    done
  ) &
done
wait
