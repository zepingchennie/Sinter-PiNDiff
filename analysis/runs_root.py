"""Folder of trained runs that the analysis scripts read.

Default: trained_models/, the trained runs of the manuscript (trained_models.zip of the GitHub release, unpacked in the
repository root). To analyze runs trained with scripts/train_all.sh (written to output/, in the same layout), set
SINTER_RUNS:

    SINTER_RUNS=output bash scripts/make_figures_and_tables.sh

A relative SINTER_RUNS is taken from the repository root.
"""
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RUNS_ROOT = os.path.join(REPO, os.environ.get('SINTER_RUNS', 'trained_models'))
