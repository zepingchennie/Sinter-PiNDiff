#!/bin/bash
# Copy the final state of the 83 manuscript runs from output/ to trained_models/ and pack that folder into
# trained_models.zip, the file attached to the GitHub release:
# per run the final checkpoint Model_epoch<N>.hdf5 and, where they exist, the test-mode rollout
# Datamt_test_epoch<N>_pytree.hdf5, data_test.hdf5, TrainLoss_pytree.hdf5 and TrackLoss_pytree.hdf5 (N = last epoch).
# These are all the files that analysis/ reads, so `bash scripts/make_figures_and_tables.sh` works on trained_models/.
# The intermediate checkpoints, training rollouts and plots are left out. trained_models/ and the zip are rebuilt from
# scratch.
#
# Usage: bash scripts/make_trained_models.sh
#   Python (for the zip): $PY if set, else python.
set -eu
cd "$(dirname "$0")/.."
SRC=output
DST=trained_models

RUNS=($(cd $SRC && ls -d output_{PiNDiff,MLP,ResNet,Classical}_table4/* output_PiNDiff_ablation/noRho*_s600_* \
                          output_PiNDiff_G0sens/* output_{PiNDiff,MLP,ResNet}_cv_lr1e-3_e1000/*))
[ ${#RUNS[@]} -eq 83 ] || { echo "expected 83 runs in $SRC/, found ${#RUNS[@]}"; exit 1; }

rm -rf $DST.tmp
for r in "${RUNS[@]}"; do
  ck=$SRC/$r/checkpoints
  n=$(ls $ck | sed -nE 's/^Model_epoch([0-9]+)\.hdf5$/\1/p' | sort -n | tail -1)
  [ -n "$n" ] || { echo "$ck: no Model_epoch*.hdf5"; exit 1; }
  mkdir -p $DST.tmp/$r/checkpoints
  for f in Model_epoch$n.hdf5 Datamt_test_epoch${n}_pytree.hdf5 data_test.hdf5 TrainLoss_pytree.hdf5 TrackLoss_pytree.hdf5; do
    if [ -f $ck/$f ]; then cp -p $ck/$f $DST.tmp/$r/checkpoints/; fi
  done
done

cat > $DST.tmp/README.md <<'EOF'
# Trained models

The 83 trained runs behind the manuscript's figures and tables, in the layout that the training scripts write to
`output/` (`output_<Model>_<name>/checkpoints/`). For each run:

| File | Content |
|---|---|
| `Model_epoch<N>.hdf5` | trained parameters and optimizer state after the last epoch N (1000; 5000 for the classical fit) |
| `Datamt_test_epoch<N>_pytree.hdf5` | test-mode rollout of every training and test condition (not for the cross-validation folds) |
| `data_test.hdf5` | the conditions of that rollout, with the observations and the train/test split |
| `TrainLoss_pytree.hdf5` | training loss per epoch and ensemble member |
| `TrackLoss_pytree.hdf5` | cross-validation folds only: loss of every condition every 10 epochs |

All `.hdf5` files are Python pickles (not HDF5) holding JAX/NumPy arrays; load them with `pickle.load` in the
environment of `environment.yml`.

| Folder | Runs | Manuscript |
|---|---|---|
| `output_{PiNDiff,MLP,ResNet,Classical}_table4/{Gupta,Han,Laha}` | 12 | Tables 3 and 4, Figs. 4–11 |
| `output_PiNDiff_ablation/{noRhoK,noRhoD,noRhoDK}_s600_{Gupta,Han,Laha}` | 9 | Fig. 12, Supplementary Table S6 |
| `output_PiNDiff_G0sens/<mat>_G0-<G0>um` | 8 | Table 5, Fig. 13, Supplementary Table S5 |
| `output_{PiNDiff,MLP,ResNet}_cv_lr1e-3_e1000/<mat>_ho-<condition>` | 54 | Supplementary Fig. S1, Table S7 |

`Gupta` = MgO, `Han` = Al-doped ZnO, `Laha` = CaO-doped ThO2. All runs enter Supplementary Table S8.
`bash scripts/make_figures_and_tables.sh` reads this folder; `scripts/README.md` lists the run settings.
EOF

rm -rf $DST
mv $DST.tmp $DST
echo "$DST: $(find $DST -name '*.hdf5' | wc -l) files, $(du -sh $DST | cut -f1)"

rm -f $DST.zip.tmp
${PY:-python} - $DST <<'EOF'
import os, sys, zipfile
src = sys.argv[1]
with zipfile.ZipFile(src + '.zip.tmp', 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(src):
        dirs.sort()
        for f in sorted(files):
            z.write(os.path.join(root, f))
EOF
mv $DST.zip.tmp $DST.zip
echo "$DST.zip: $(du -sh $DST.zip | cut -f1)"
