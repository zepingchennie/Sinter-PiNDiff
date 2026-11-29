#!/bin/bash
# Regenerate the manuscript figures and tables from trained runs and print the numbers quoted in the text. CPU only.
# Runs: trained_models/ (the trained runs of the manuscript, unpacked from trained_models.zip of the GitHub
# release), or the folder in $SINTER_RUNS, e.g. SINTER_RUNS=output for runs retrained with scripts/train_all.sh.
#   paper_plot/  Table 1 (.tex, .png), Fig. 3, Figs. 4-8, Table 3 (.png), Table 4 (.tex, .png), Figs. 9-11, Fig. 12,
#                Fig. 13, Supplementary Fig. S1
#   printed      Tables 3-5, Supplementary Tables S5-S8 and the other numbers quoted in the text
#
# Usage (from anywhere): bash scripts/make_figures_and_tables.sh
#                         SINTER_RUNS=output bash scripts/make_figures_and_tables.sh
#   Python: $PY if set, else python (activate the jax_sinter environment first).
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
RUNS=${SINTER_RUNS:-trained_models}
[ -d "$RUNS" ] || { echo "runs folder $RUNS not found: unpack trained_models.zip of the GitHub release (see README.md), or set SINTER_RUNS to the folder that holds the runs"; exit 1; }
echo "runs: $RUNS"

step() {  # title, analysis script
  echo
  echo "==================== $1   (analysis/$2)"
  $PY analysis/$2
}

step "Table 1, Fig. 3"                            data_table.py
step "Fig. 4 (MgO)"                               Gupta_plot_grid.py
step "Figs. 5-6 (Al-doped ZnO)"                   Han_plot_grid.py
step "Figs. 7-8 (CaO-doped ThO2)"                 Laha_plot_grid.py
step "Table 3"                                    calculate_coverage.py
step "Table 4, Figs. 9-11"                        plot_model_comparison.py
step "Fig. 12, Supplementary Table S6"            ablation.py
step "Table 5, Fig. 13"                           g0_sensitivity_eval.py
step "Supplementary Table S5"                     tho2_extrapolation_eval.py
step "Supplementary Fig. S1, Table S7"            cv_folds.py
step "Supplementary Table S8"                     training_health.py
echo
echo "Done: figures and tables in paper_plot/"
