#!/bin/bash
# Train and test the models of Table 4 (model comparison) on the three materials, 12 runs
# -> output/output_<Model>_table4/<mat>/:
#   PiNDiff / MLP / ResNet: peak LR 1e-3, cosine decay to 1e-4, 1000 epochs, 5 initializations (seed 600)
#   Classical:              Arrhenius-type fit (learn_Para), 5 starts (seed 600), 5000 epochs; its optimizer is fixed
#                           in solver/initializer.py (Adam, cosine decay 1e-2 -> 1e-3) and does not use lr, lr_alpha
#   All models: 1000-step graded time grid (t0 = 0.01 s for MgO, 10 s for ZnO and ThO2)
# Each run trains on the training pickle, then runs test mode on the comb pickle (training + test conditions).
# A run with test output is skipped; a run with its final checkpoint but no test output only runs test mode.
#
# Usage (from anywhere): bash scripts/run_table4.sh <gpu id> [<gpu id> ...]
#   One worker per listed GPU id (repeat an id to run two jobs on that GPU); the jobs are dealt out round-robin.
#   JOBS="<Model>:<mat> ..." runs a subset, e.g. JOBS="PiNDiff:Han". Python: $PY if set, else python.
# Analysis: analysis/plot_model_comparison.py (Table 4, Figs. 9-11) and the other scripts in analysis/.
set -u
cd "$(dirname "$0")/.."
GPUS=("$@")
[ ${#GPUS[@]} -gt 0 ] || { echo "usage: $0 <gpu id> [<gpu id> ...]"; exit 1; }
PY=${PY:-python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # allocate GPU memory on demand, so several jobs can share a GPU
declare -A BASE=([Gupta]=MgO-145-155-165 [Han]=AlZnO [Laha]=inter1315160p4p)
declare -A T0=([Gupta]=0.01 [Han]=10.0 [Laha]=10.0)
declare -A MAIN=([PiNDiff]=main.py [MLP]=main_mlp.py [ResNet]=main_resnet.py [Classical]=main.py)

run() {  # model material gpu
  local model=$1 mat=$2 gpu=$3 n P
  if [ $model = Classical ]; then
    n=5000; P=(--set learn_Para=True --set learn_ND_rho=False --set learn_Nk_g=False --set nepoch=5000 --set save_model_epoch=5000)
  else
    n=1000; P=(--set nepoch=1000 --set lr=0.001 --set lr_alpha=0.1)
  fi
  # plot_train_epoch=100000: no training plots
  P+=(--set t0=${T0[$mat]} --set nsteps=1000
      --set ExpData_name=$mat --set seed=600 --set no_of_models=5 --set plot_train_epoch=100000
      --set outFile_name=table4/$mat)
  local ck=output/output_${model}_table4/$mat/checkpoints
  [ -f $ck/Datamt_test_epoch${n}_pytree.hdf5 ] && { echo "$model $mat: finished, skipped"; return; }
  if [ ! -f $ck/Model_epoch${n}.hdf5 ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY -u ${MAIN[$model]} "${P[@]}" \
        --set train_model=True --set epochstart=0 --set pkl_name=case_train_${BASE[$mat]} \
      || { echo "$model $mat: training failed"; return; }
  fi
  CUDA_VISIBLE_DEVICES=$gpu $PY -u ${MAIN[$model]} "${P[@]}" \
      --set train_model=False --set epochstart=$n --set pkl_name=case_comb_${BASE[$mat]} \
    || { echo "$model $mat: test mode failed"; return; }
  echo "$model $mat: done"
}

# longest first (the classical fits and the ResNet are the slow ones)
JOBS=(${JOBS:-Classical:Han Classical:Laha Classical:Gupta ResNet:Han ResNet:Laha ResNet:Gupta MLP:Han MLP:Laha MLP:Gupta PiNDiff:Han PiNDiff:Laha PiNDiff:Gupta})
for k in "${!GPUS[@]}"; do
  (
    for (( i = k; i < ${#JOBS[@]}; i += ${#GPUS[@]} )); do
      IFS=: read model mat <<< "${JOBS[$i]}"
      run $model $mat ${GPUS[$k]}
    done
  ) &
done
wait
