# Regenerating the manuscript results

Activate the environment first (`conda env create -f environment.yml`, then `conda activate jax_sinter`). The scripts
can be started from any folder: they change to the repository root, where `main.py`, `main_mlp.py` and
`main_resnet.py` must run (paths are built from the working directory).

The digitized data are in `input/`: one training pickle (`case_train_*.pkl`) and one pickle with all conditions
(`case_comb_*.pkl`) per material in `input/Exp_data_<mat>/`. They are written by `python input/Gupta_data.py`,
`python input/han_data.py` and `python input/laha_data.py`, which also document the sources, the initial-state
assumptions and the train/test splits. The settings are in `input/case_setup.yaml` and `input/case_setup_<mat>.yaml`.

The 83 trained runs of the manuscript (final checkpoint, test-mode rollouts and loss histories of each run, in the
layout that the training scripts write to `output/`) are in `trained_models.zip`, attached to the v1.0 release of the
GitHub repository. Unpacked in the repository root (`python -m zipfile -e trained_models.zip .`, see the top-level
README), they give `trained_models/`, from which the figures and tables can be regenerated without training:

| Step | Command | Result |
|---|---|---|
| Figures and tables from the released runs | `bash scripts/make_figures_and_tables.sh` (CPU, about 30 s) | `paper_plot/` and the printed numbers |
| 1. Train all models again | `bash scripts/train_all.sh 0 1 2 3` (the GPU ids to use) | the 83 runs in `output/` |
| 2. Figures and tables from these runs | `SINTER_RUNS=output bash scripts/make_figures_and_tables.sh` | `paper_plot/` and the printed numbers |

Step 1 skips runs that are already finished, so it can be stopped and started again. The analysis scripts read the
runs folder given by `SINTER_RUNS` (default `trained_models`; `analysis/runs_root.py`) and stop with an error that names
the run if a run is missing or unfinished. With the released runs and the package versions of `environment.yml`,
`make_figures_and_tables.sh` reproduces the files in `paper_plot/` byte for byte, so `git status` shows no change
afterwards.

## Training scripts

`train_all.sh` runs these in turn; each one can also be run on its own.

| Script | Runs | Output (under `output/`) | Used for |
|---|---|---|---|
| `run_table4.sh <gpu ids>` | 12 | `output_<Model>_table4/<mat>` | Tables 3 and 4, Figs. 4–11, Supplementary Tables S5 and S8; reference runs for Fig. 12, Table 5, Fig. 13 |
| `run_ablation.sh <gpu ids>` | 9 | `output_PiNDiff_ablation/<arm>_s600_<mat>` | Fig. 12, Supplementary Tables S6 and S8 |
| `run_g0_sensitivity.sh <gpu ids>` | 8 | `output_PiNDiff_G0sens/<mat>_G0-<G0>um` | Table 5, Fig. 13, Supplementary Tables S5 and S8 |
| `run_cv_folds.sh <PiNDiff\|MLP\|ResNet> <gpu ids>` | 18 per model | `output_<Model>_cv_lr1e-3_e1000/<mat>_ho-<condition>` | Supplementary Fig. S1, Tables S7 and S8 |

`<mat>` is the material: `Gupta` = MgO, `Han` = Al-doped ZnO, `Laha` = CaO-doped ThO2. Each script starts one worker
per listed GPU id and deals its jobs out over them; list an id twice to run two jobs on that GPU at once. The settings
of each set of runs are given at the top of its script.

`make_trained_models.sh` replaces `trained_models/` with the final files of the 83 runs in `output/` (final checkpoint,
test-mode rollout and loss histories of each run) and packs it into `trained_models.zip`.

## Figure and table scripts

`make_figures_and_tables.sh` runs every script in `analysis/`; each one can also be run on its own, e.g.
`python analysis/plot_model_comparison.py`.

| Script | Makes |
|---|---|
| `data_table.py` | Table 1 (`data_table.tex`, `data_table.png`), Fig. 3 |
| `Gupta_plot_grid.py`, `Han_plot_grid.py`, `Laha_plot_grid.py` | Figs. 4–8 |
| `calculate_coverage.py` | Table 3 |
| `plot_model_comparison.py` | Table 4 (`.tex`, `.png`), Figs. 9–11 |
| `ablation.py` | Fig. 12, Supplementary Table S6 |
| `g0_sensitivity_eval.py` | Table 5, Fig. 13 |
| `tho2_extrapolation_eval.py` | Supplementary Table S5 |
| `cv_folds.py` | Supplementary Fig. S1, Table S7 |
| `training_health.py` | Supplementary Table S8 |
