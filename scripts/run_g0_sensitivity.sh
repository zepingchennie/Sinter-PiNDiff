#!/bin/bash
# Sinter-PiNDiff retrained with other assumed initial grain sizes G0 (Table 5, Fig. 13, Supplementary Table S5), all other
# settings as in Table 4: peak LR 1e-3, cosine decay to 1e-4, 1000 epochs, 5 initializations (seed 600), 1000-step
# graded time grid. The reference G0 (MgO 0.2, ZnO 0.26, ThO2 2.0 um) is the Table 4 run and is not retrained here.
#   MgO   0.1, 0.4, 2.0 um        ZnO   0.13, 0.52, 0.78 um        ThO2  0.5, 1.0 um
# Below the reference, the first time step shrinks with the faster initial transient, t0 = t0_ref * (G0/G0_ref)^3;
# otherwise t0 = t0_ref (MgO 0.01 s, ZnO and ThO2 10 s). The output orders of the closures are not rescaled.
# -> output/output_PiNDiff_G0sens/<mat>_G0-<um>um/ (8 runs; train, then test mode). A run with test output is skipped;
# a run with its final checkpoint but no test output only runs test mode.
#
# Usage (from anywhere): bash scripts/run_g0_sensitivity.sh <gpu id> [<gpu id> ...]
#   One worker per listed GPU id (repeat an id to run two jobs on that GPU); the jobs are dealt out round-robin.
#   Python: $PY if set, else python.
# Analysis: analysis/g0_sensitivity_eval.py, analysis/tho2_extrapolation_eval.py
set -u
cd "$(dirname "$0")/.."
GPUS=("$@")
[ ${#GPUS[@]} -gt 0 ] || { echo "usage: $0 <gpu id> [<gpu id> ...]"; exit 1; }
PY=${PY:-python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # allocate GPU memory on demand, so several jobs can share a GPU
declare -A TRAIN=([Gupta]=case_train_MgO-145-155-165 [Han]=case_train_AlZnO [Laha]=case_train_inter1315160p4p)
declare -A COMB=([Gupta]=case_comb_MgO-145-155-165 [Han]=case_comb_AlZnO [Laha]=case_comb_inter1315160p4p)
declare -A G0REF=([Gupta]=0.2 [Han]=0.26 [Laha]=2.0)
declare -A T0REF=([Gupta]=0.01 [Han]=10.0 [Laha]=10.0)
JOBS=(Gupta:0.1 Gupta:0.4 Gupta:2.0 Han:0.13 Han:0.52 Han:0.78 Laha:0.5 Laha:1.0)

run() {  # material G0[um] gpu
  local mat=$1 g=$2 gpu=$3
  local name=G0sens/${mat}_G0-${g}um
  local ck=output/output_PiNDiff_${name}/checkpoints
  [ -f $ck/Datamt_test_epoch1000_pytree.hdf5 ] && { echo "$mat G0 $g um: finished, skipped"; return; }
  local t0=$($PY -c "r=$g/${G0REF[$mat]}; print(${T0REF[$mat]}*min(r,1.0)**3)")
  local g0=$($PY -c "print(f'{$g*1e-6:.4e}')")
  # plot_train_epoch=100000: no training plots
  local P=(--set ExpData_name=$mat --set seed=600 --set no_of_models=5 --set nepoch=1000 --set lr=0.001 --set lr_alpha=0.1
           --set nsteps=1000 --set t0=$t0 --set grain0=$g0 --set plot_train_epoch=100000)
  if [ ! -f $ck/Model_epoch1000.hdf5 ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY -u main.py "${P[@]}" --set outFile_name=$name \
        --set train_model=True --set epochstart=0 --set pkl_name=${TRAIN[$mat]} \
      || { echo "$mat G0 $g um: training failed"; return; }
  fi
  CUDA_VISIBLE_DEVICES=$gpu $PY -u main.py "${P[@]}" --set outFile_name=$name \
      --set train_model=False --set epochstart=1000 --set pkl_name=${COMB[$mat]} \
    || { echo "$mat G0 $g um: test mode failed"; return; }
  echo "$mat G0 $g um: done (t0 $t0 s)"
}

for k in "${!GPUS[@]}"; do
  (
    for (( i = k; i < ${#JOBS[@]}; i += ${#GPUS[@]} )); do
      IFS=: read mat g <<< "${JOBS[$i]}"
      run $mat $g ${GPUS[$k]}
    done
  ) &
done
wait
